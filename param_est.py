"""
Phase 1 -- calibration & parameter estimation (pure numpy).

Two unknowns are identified:

1. Range-beacon noise standard deviation sigma_d  (Section 3.4.1 b)
   * Estimator S1: sample standard deviation (MLE, efficient)
   * Estimator S2: MAD-based robust estimator (less efficient, outlier-proof)
   Both compared against the CRLB   var(sigma_hat) >= sigma^2 / (2N).

2. Payload mass m  (Section 3.5)
   Longitudinal rigid-body model with no-slip rolling:

        sum_i tau_i / r_w  =  (M_known + m) * a  +  c * v  +  f0
        ------ F ------        ---- M_eff ----

   Rearranged into a *linear-in-parameters* regression on the IMU
   acceleration  a_k = theta1 * F_k + theta2 * v_k + theta3 * s(v_k) + w_k,
   with theta1 = 1/M_eff, theta2 = -c/M_eff, theta3 = -f0/M_eff,
   s(v) = tanh(v/v_eps) a smooth sign (Coulomb friction) and
   w ~ N(0, sigma_a^2).   Then   m_hat = 1/theta1 - M_known.

   * Estimator M1  OLS / MLE on IMU acceleration  (batch, efficient)
   * Estimator M2  RLS on IMU acceleration        (recursive, online)
   * Estimator M3  GLS on wheel-encoder velocity increments
                   (v_{k+1}-v_k)/dt = theta^T phi_k  (independent channel,
                   correlated finite-difference noise handled by GLS)

   CRLB for m (delta-method on theta1):
        CRLB_m = [ (H^T H / sigma_a^2)^-1 ]_11  /  theta1^4
"""
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

from .models import known_effective_mass, SIGMA_ACC

V_EPS = 0.05   # smooth-sign width for the Coulomb regressor [m/s]


def coulomb_regressor(v):
    return np.tanh(np.asarray(v, float) / V_EPS)


# ---------------------------------------------------------------------------
# 1. Range noise
# ---------------------------------------------------------------------------
@dataclass
class RangeNoiseResult:
    sigma_mle: float
    var_sigma_mle: float      # sample variance of the estimator (approx)
    sigma_mad: float
    var_sigma_mad: float
    crlb_sigma: float         # sigma^2 / (2N)   (evaluated at sigma_mle)
    n_samples: int
    per_beacon_sigma: list = field(default_factory=list)


def estimate_range_sigma(samples_per_beacon) -> RangeNoiseResult:
    """
    samples_per_beacon : list of 1-D arrays, range readings of each beacon
    collected while the robot is *stationary* (so the true range is constant
    and the residuals r - mean(r) are pure noise).
    """
    resid, per_b = [], []
    for s in samples_per_beacon:
        s = np.asarray(s, dtype=float)
        if s.size < 2:
            continue
        resid.append(s - s.mean())
        per_b.append(float(s.std(ddof=1)))
    if not resid:
        return RangeNoiseResult(0.05, np.inf, 0.05, np.inf, np.inf, 0, [])
    r = np.concatenate(resid)
    n = r.size
    k = len(resid)
    # MLE / unbiased pooled std (k means were subtracted -> n-k dof)
    sigma_mle = float(np.sqrt(np.sum(r ** 2) / max(n - k, 1)))
    # Robust: sigma = 1.4826 * MAD
    sigma_mad = float(1.4826 * np.median(np.abs(r - np.median(r))))
    crlb = sigma_mle ** 2 / (2.0 * n)
    # Asymptotic variances: MLE ~ sigma^2/(2n); MAD ~ 1.361 * sigma^2 /(n) ... use
    # the known relative efficiency of the MAD estimator (~37 %) for Gaussian data.
    var_mle = crlb
    var_mad = crlb / 0.367
    return RangeNoiseResult(sigma_mle, var_mle, sigma_mad, var_mad, crlb, n, per_b)


# ---------------------------------------------------------------------------
# 1b. Sensor biases (robot at rest during the static window)
# ---------------------------------------------------------------------------
G_ACC = 9.81


def gravity_in_body(qx, qy, qz, qw, g: float = G_ACC):
    """Specific force an accelerometer at rest reads for attitude q (body frame)."""
    R = np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])
    return R.T @ np.array([0.0, 0.0, g])


@dataclass
class ImuBiasResult:
    gyro_z: float          # [rad/s]
    gyro_z_std: float      # standard error of the mean
    acc_x: float           # [m/s^2] after removing the gravity component
    acc_x_std: float
    n_samples: int


def estimate_imu_bias(gyro_z, acc_x, quats=None) -> ImuBiasResult:
    """
    Robot at rest: the gyro must read 0 and the accelerometer only gravity.
    Bias = sample mean of (reading - expected); its standard error is
    s/sqrt(N), which is also the CRLB for a Gaussian mean.
    quats: optional (N, 4) array of IMU orientations [x, y, z, w], used to
    remove the gravity leak (g sin(pitch)) from acc_x.
    """
    gz = np.asarray(gyro_z, float)
    ax = np.asarray(acc_x, float)
    if quats is not None and len(quats) == len(ax):
        ax = ax - np.array([gravity_in_body(*q)[0] for q in np.asarray(quats, float)])
    if min(gz.size, ax.size) < 2:
        return ImuBiasResult(0.0, np.inf, 0.0, np.inf, int(min(gz.size, ax.size)))
    return ImuBiasResult(float(gz.mean()), float(gz.std(ddof=1) / np.sqrt(gz.size)),
                         float(ax.mean()), float(ax.std(ddof=1) / np.sqrt(ax.size)),
                         int(min(gz.size, ax.size)))


@dataclass
class RangeBiasResult:
    bias: float            # common additive range bias b [m]
    bias_std: float        # sqrt of [(H^T W H)^-1]_bb
    x: float
    y: float
    significant: bool      # |b| > 3 std  -> worth correcting in the EKF


def estimate_range_bias(mean_ranges, n_per_beacon, sigma_d, beacons=None,
                        z_base: float = 0.0, x0=None, iters: int = 10) -> RangeBiasResult:
    """
    With the robot at rest, average each beacon's readings and fit
        rbar_i = || p - p_bi || + b ,   i = 1..4
    for p = (x, y) and a common additive bias b (4 equations, 3 unknowns) by
    weighted Gauss-Newton, var(rbar_i) = sigma_d^2 / n_i.
    """
    from .models import BEACONS
    B = BEACONS if beacons is None else np.asarray(beacons, float)
    r = np.asarray(mean_ranges, float)
    n = np.asarray(n_per_beacon, float)
    ok = np.isfinite(r) & (n > 0)
    if ok.sum() < 4 or not np.isfinite(sigma_d) or sigma_d <= 0:
        return RangeBiasResult(0.0, np.inf, np.nan, np.nan, False)
    B, r, n = B[ok], r[ok], n[ok]
    th = np.zeros(3) if x0 is None else np.array([x0[0], x0[1], 0.0], float)
    W = np.diag(n / sigma_d ** 2)
    H = None
    for _ in range(iters):
        d = th[:2] - B[:, :2]
        h = np.sqrt(np.sum(d ** 2, axis=1) + (z_base - B[:, 2]) ** 2)
        H = np.column_stack([d[:, 0] / h, d[:, 1] / h, np.ones_like(h)])
        step = np.linalg.solve(H.T @ W @ H, H.T @ W @ (r - (h + th[2])))
        th = th + step
        if np.linalg.norm(step) < 1e-9:
            break
    std_b = float(np.sqrt(np.linalg.inv(H.T @ W @ H)[2, 2]))
    return RangeBiasResult(float(th[2]), std_b, float(th[0]), float(th[1]),
                           bool(abs(th[2]) > 3.0 * std_b))


# ---------------------------------------------------------------------------
# 2. Payload mass
# ---------------------------------------------------------------------------
@dataclass
class MassResult:
    m_hat: float
    var_m: float            # estimator variance (from regression covariance)
    crlb_m: float           # Cramer-Rao lower bound on var(m_hat)
    M_eff: float
    theta: np.ndarray       # [1/M_eff, -c/M_eff, -f0/M_eff]
    c_visc: float
    f0: float
    sigma_resid: float
    n_samples: int


def _regress(Phi, y, sigma_noise, M_known):
    """Weighted OLS theta = (Phi^T Phi)^-1 Phi^T y and delta-method mass."""
    Phi = np.asarray(Phi, float)
    y = np.asarray(y, float)
    n, p = Phi.shape
    G = Phi.T @ Phi
    try:
        Ginv = np.linalg.inv(G)
    except np.linalg.LinAlgError:
        Ginv = np.linalg.pinv(G)
    theta = Ginv @ Phi.T @ y
    resid = y - Phi @ theta
    s2 = float(resid @ resid / max(n - p, 1))
    cov_theta = s2 * Ginv                 # estimator covariance (empirical)
    fisher_inv = (sigma_noise ** 2) * Ginv  # CRLB in theta-space (known sigma)
    th1 = theta[0]
    if abs(th1) < 1e-9:
        th1 = 1e-9
    M_eff = 1.0 / th1
    jac = 1.0 / th1 ** 2                  # |d m / d theta1|
    var_m = cov_theta[0, 0] * jac ** 2
    crlb_m = fisher_inv[0, 0] * jac ** 2
    c_visc = -theta[1] * M_eff
    f0 = -theta[2] * M_eff
    return MassResult(M_eff - M_known, var_m, crlb_m, M_eff, theta,
                      c_visc, f0, np.sqrt(s2), n)


def estimate_mass_ols_imu(F, a_imu, v, sigma_a: float = SIGMA_ACC,
                          M_known: Optional[float] = None) -> MassResult:
    """
    Estimator M1.  F : net wheel force [N] (from commanded torques),
    a_imu : body-x acceleration from the IMU, v : forward speed (from the EKF
    or encoders).  All arrays sampled at the same instants.
    """
    M_known = known_effective_mass() if M_known is None else M_known
    F, v = np.asarray(F, float), np.asarray(v, float)
    Phi = np.column_stack([F, v, coulomb_regressor(v)])
    return _regress(Phi, a_imu, sigma_a, M_known)


def estimate_mass_gls_encoder(F, v_enc, dt, sigma_v: float = 0.02,
                              M_known: Optional[float] = None, valid=None) -> MassResult:
    """
    Estimator M3.  Uses wheel-encoder forward speed only:
        (v_{k+1} - v_k)/dt = theta1 F_k + theta2 v_k + theta3 s(v_k) + e_k
    The finite-difference noise e_k is *correlated* (MA(1)):
        C = (sigma_v^2/dt^2) * tridiag(-1, 2, -1)
    so generalised least squares  theta = (H'C^-1 H)^-1 H'C^-1 y  is used, and
    the CRLB is (H'C^-1 H)^-1 (exact for Gaussian noise with known C).

    valid : optional boolean mask of usable samples (no wheel slip, no IMU
    jolt). Only differences between two *consecutive* valid samples are used,
    so a dropped stretch does not create a spurious jump (differencing the
    compacted array across a slip gap read -28 kg).
    """
    M_known = known_effective_mass() if M_known is None else M_known
    v_enc = np.asarray(v_enc, float)
    F = np.asarray(F, float)
    ok = np.isfinite(v_enc) & np.isfinite(F)
    if valid is not None:
        ok &= np.asarray(valid, bool)
    k = np.flatnonzero(ok[:-1] & ok[1:])          # pairs (k, k+1) both valid
    if k.size < 10:
        return MassResult(np.nan, np.inf, np.inf, np.nan, np.full(3, np.nan),
                          np.nan, np.nan, np.nan, int(k.size))
    y = (v_enc[k + 1] - v_enc[k]) / dt
    n = y.size
    Phi = np.column_stack([F[k], v_enc[k], coulomb_regressor(v_enc[k])])
    # C^-1 via solving with the tridiagonal matrix T (scaled)
    T = (np.diag(2.0 * np.ones(n)) - np.diag(np.ones(n - 1), 1)
         - np.diag(np.ones(n - 1), -1))
    scale = sigma_v ** 2 / dt ** 2
    Tinv_Phi = np.linalg.solve(T, Phi)
    Tinv_y = np.linalg.solve(T, y)
    G = Phi.T @ Tinv_Phi                         # H' T^-1 H
    Ginv = np.linalg.inv(G)
    theta = Ginv @ (Phi.T @ Tinv_y)
    resid = y - Phi @ theta
    s2 = float(resid @ np.linalg.solve(T, resid) / max(n - 3, 1))  # est. of scale
    cov_theta = s2 * Ginv
    fisher_inv = scale * Ginv
    th1 = theta[0] if abs(theta[0]) > 1e-9 else 1e-9
    M_eff = 1.0 / th1
    jac = 1.0 / th1 ** 2
    return MassResult(M_eff - M_known, cov_theta[0, 0] * jac ** 2,
                      fisher_inv[0, 0] * jac ** 2, M_eff, theta,
                      -theta[1] * M_eff, -theta[2] * M_eff, np.sqrt(s2), n)


def align_force_to_samples(t, t_src, F_src, guard: float = 0.05,
                           jump: float = 2.0):
    """
    Time-align a force signal to the IMU sample instants and flag samples
    that are too close to a force step to be trusted.

    t      : IMU sample stamps [s]
    t_src  : stamps of the force source (e.g. /joint_states) [s]
    F_src  : net wheel force at those stamps [N]
    guard  : half-width of the window dropped around each step [s]
    jump   : change between consecutive force samples counted as a step [N]

    Returns (F_at_t, keep).  F_at_t is zero-order hold by *stamp* (the effort
    reported at stamp k is the one applied until stamp k+1).  keep is False
    for samples within `guard` of a step.  The effort source runs slower than
    the IMU (50 Hz vs 100 Hz), so near a step a few ms of misalignment pairs
    the wrong force with the measured acceleration.  On Gazebo data this was
    the main error left in m_hat once the reported effort was used.
    """
    t = np.asarray(t, float)
    t_src = np.asarray(t_src, float)
    F_src = np.asarray(F_src, float)
    if t_src.size == 0:
        return np.zeros_like(t), np.zeros(t.size, bool)
    order = np.argsort(t_src, kind="stable")
    t_src, F_src = t_src[order], F_src[order]
    idx = np.clip(np.searchsorted(t_src, t, side="right") - 1, 0, t_src.size - 1)
    F = F_src[idx]
    keep = t >= t_src[0]
    t_steps = t_src[1:][np.abs(np.diff(F_src)) > jump]
    for ts in t_steps:
        keep &= np.abs(t - ts) > guard
    return F, keep


# backwards-compatible alias
estimate_mass_ols_encoder = estimate_mass_gls_encoder


class RecursiveMassEstimator:
    """
    Estimator M2 -- recursive least squares (equivalently a Kalman filter on
    a constant parameter vector) on the IMU-acceleration regression.
    Call update(F, v, a) at every IMU sample; read .m_hat, .var_m anytime.
    """

    def __init__(self, M_known: Optional[float] = None, m_prior: float = 5.0,
                 P0: float = 1e6, forgetting: float = 1.0,
                 sigma_a: float = SIGMA_ACC):
        self.M_known = known_effective_mass() if M_known is None else M_known
        self.theta = np.array([1.0 / (self.M_known + m_prior), 0.0, 0.0])
        # P is normalised by the noise variance (standard RLS); a large P0
        # makes the prior non-informative so RLS -> OLS as n grows.
        self.P = np.eye(3) * P0
        self.lam = forgetting
        self.sigma_a = sigma_a
        self.n = 0
        self.fisher = np.zeros((3, 3))

    def update(self, F: float, v: float, a: float):
        phi = np.array([F, v, float(coulomb_regressor(v))])
        Pphi = self.P @ phi
        denom = self.lam + phi @ Pphi
        K = Pphi / denom
        err = a - phi @ self.theta
        self.theta = self.theta + K * err
        self.P = (self.P - np.outer(K, Pphi)) / self.lam
        self.fisher += np.outer(phi, phi) / self.sigma_a ** 2
        self.n += 1
        return self.m_hat

    @property
    def M_eff(self) -> float:
        th1 = self.theta[0] if abs(self.theta[0]) > 1e-9 else 1e-9
        return 1.0 / th1

    @property
    def m_hat(self) -> float:
        return self.M_eff - self.M_known

    @property
    def var_m(self) -> float:
        # P is the covariance of theta up to the (unknown) noise variance;
        # scale by sigma_a^2 for an absolute number.
        jac = self.M_eff ** 2
        return float(self.P[0, 0] * self.sigma_a ** 2 * jac ** 2)

    @property
    def crlb_m(self) -> float:
        if self.n < 3:
            return np.inf
        if np.linalg.cond(self.fisher) > 1e12:
            return np.inf          # not yet identifiable (collinear regressors)
        Finv = np.linalg.inv(self.fisher)
        val = float(Finv[0, 0] * self.M_eff ** 4)
        return val if val > 0 else np.inf

    def as_result(self) -> MassResult:
        M = self.M_eff
        return MassResult(self.m_hat, self.var_m, self.crlb_m, M, self.theta,
                          -self.theta[1] * M, -self.theta[2] * M, np.nan, self.n)


# ---------------------------------------------------------------------------
# 3. Bayesian estimates with the known prior m ~ U(m_min, m_max)
# ---------------------------------------------------------------------------
M_PRIOR = (2.0, 8.0)        # problem statement: m ~ U(2 kg, 8 kg)


@dataclass
class BayesMassResult:
    m_map: float            # maximum a posteriori
    m_mmse: float           # posterior mean (minimum mean-square error)
    std_post: float         # posterior standard deviation
    ci95: tuple             # central 95 % credible interval
    p_heavy: float          # P(m > threshold | data)
    m_ml: float             # the unconstrained maximum-likelihood estimate it starts from
    prior: tuple


def bayes_mass_uniform(ml: MassResult, M_known: float, prior=M_PRIOR,
                       threshold: float = 5.0, n_grid: int = 4001) -> BayesMassResult:
    """
    Posterior of the payload mass under the uniform prior, from a regression
    result `ml` (OLS / RLS on  a = theta1 F + theta2 v + theta3 s(v) + w).

    Likelihood. The regression gives theta_hat ~ N(theta, Sigma); profiling
    out the friction terms theta2, theta3 leaves theta1_hat ~ N(theta1, s1^2)
    with s1^2 = var(m_hat) / M_eff^4 (delta method inverted). As a function
    of m, with theta1 = 1/(M_known + m):

        L(m) = exp( -(1/(M_known + m) - theta1_hat)^2 / (2 s1^2) )

    (a likelihood is not a density in m, so no Jacobian). Posterior:
        p(m | data) ∝ L(m) on [m_min, m_max], 0 outside.

    L is unimodal in m (theta1 is monotone in m), so
        MAP  = clip(m_ML, m_min, m_max)       -- exact
        MMSE = E[m | data]                    -- numerically, on a grid
    The prior only matters when the likelihood reaches the bounds.
    """
    lo, hi = prior
    th1 = float(ml.theta[0])
    M_eff = 1.0 / th1 if abs(th1) > 1e-12 else np.inf
    s1 = np.sqrt(max(ml.var_m, 1e-12)) / M_eff ** 2 if np.isfinite(M_eff) else np.inf
    m_ml = float(ml.m_hat)
    m = np.linspace(lo, hi, n_grid)
    if not np.isfinite(s1) or s1 <= 0:
        logL = np.zeros_like(m)                    # no information: posterior = prior
    else:
        logL = -0.5 * ((1.0 / (M_known + m) - th1) / s1) ** 2
    w = np.exp(logL - logL.max())
    w /= np.trapz(w, m)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(m))])
    cdf /= cdf[-1]
    mmse = float(np.trapz(m * w, m))
    std = float(np.sqrt(max(np.trapz((m - mmse) ** 2 * w, m), 0.0)))
    q = lambda p: float(np.interp(p, cdf, m))  # noqa: E731
    p_heavy = float(1.0 - np.interp(threshold, m, cdf))
    m_map = float(np.clip(m_ml, lo, hi)) if np.isfinite(m_ml) else float(m[np.argmax(w)])
    return BayesMassResult(m_map, mmse, std, (q(0.025), q(0.975)), p_heavy, m_ml, tuple(prior))


def decide_zone(m_hat: float, threshold: float = 5.0):
    """Returns ('red', (x,y)) for heavy, ('green', (x,y)) for light."""
    from .models import RED_ZONE, GREEN_ZONE
    if m_hat > threshold:
        return "red", RED_ZONE.copy()
    return "green", GREEN_ZONE.copy()
