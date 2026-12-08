"""
Bonus task -- empirical forward-kinematics identification.

Ideal differential drive:   [v, w]^T = J_ideal [w_L, w_R]^T,
    J_ideal = r_w/2 * [[1, 1], [-2/L, 2/L]]

Skid-steer 4-wheel robots deviate from this (effective track L_eff > L,
effective radius r_eff < r_w due to slip), so we fit the *empirical* matrix J
from sensor data only.

Why increments over windows (and not instantaneous velocities)? The beacon
fixes are noisy (sigma_d ~ 0.1 m at 10 Hz): finite-differencing them gives a
velocity noise of ~1.4 m/s per sample, and taking its norm biases the speed
upwards (the first version of this node learnt r_eff ~ 4 m instead of
0.165 m). Integrating over a window T instead:

    Delta p_k     = p(t1) - p(t0)       (beacon fixes averaged around t0, t1)
    Delta theta_k = integral of the gyro rate over [t0, t1]
    Delta phi_k   = wheel-angle increments from /joint_states positions

    Delta s_k = arc length travelled, from the chord |Delta p_k| :
        straight window (|Delta theta| small):  Delta s = sign * |Delta p|
            (the sign is that of the wheel rotation; over a window the chord
            is ~0.5-1 m, so the norm's noise bias sigma^2/(2 d) is < 1 %)
        turning window:  Delta s = (Delta p . heading) * (Delta theta/2) / sin(Delta theta/2)
            (projection on the mean heading removes lateral skid; the
            factor converts the chord of a circular arc to its length)

    [Delta s_k, Delta theta_k]^T = J [Delta phi_L,k, Delta phi_R,k]^T

The heading used for the turning windows is the IMU yaw plus a constant
offset delta: the simulation's IMU reports its orientation relative to the
spawn pose, not the world. delta is learnt from the straight windows (the
direction of travel is the heading there): delta = course - mean IMU yaw,
averaged. Turning windows seen before delta is known are skipped.

The regressor (wheel angles) is nearly noise-free and the outputs are
unbiased, so least squares over many windows is consistent.
Ground truth is never used.
"""
import numpy as np
from .models import R_W, L_TRACK


def ideal_jacobian():
    return R_W / 2.0 * np.array([[1.0, 1.0], [-2.0 / L_TRACK, 2.0 / L_TRACK]])


def effective_parameters(J):
    """Back out r_eff and L_eff from a fitted J."""
    J = np.asarray(J, float)
    r_eff = J[0, 0] + J[0, 1]            # v = r/2 (wL + wR)
    dw = J[1, 1] - J[1, 0]               # w = r/L (wR - wL) -> 2r/L
    L_eff = 2.0 * r_eff / dw if abs(dw) > 1e-9 else np.inf
    return float(r_eff), float(L_eff)


class WindowKinematicsIdentifier:
    """
    Feed time-stamped sensor samples (all in the same clock domain, i.e. the
    message stamps), call process() regularly, then fit().
    """

    def __init__(self, window: float = 1.5, step: float = 0.25,
                 fix_avg: float = 0.15, min_wheel_angle: float = 0.5,
                 straight_turn: float = 0.1, min_straight_dist: float = 0.3):
        self.W, self.step, self.fix_avg = window, step, fix_avg
        self.min_angle = min_wheel_angle
        self.straight_turn = straight_turn          # [rad] |dtheta| of a "straight" window
        self.min_straight_dist = min_straight_dist  # [m] chord needed to learn delta
        self.delta_samples = []                     # exp(1j (course - psi)) per straight window
        self.n_skipped = 0                          # turning windows before delta was known
        self.fix_t, self.fix_xy = [], []
        self.wh_t, self.wh_phi = [], []          # [phi_L, phi_R] (unwrapped)
        self.gy_t, self.gy_th = [], []           # integrated gyro angle
        self.yaw_t, self.yaw = [], []
        self.U, self.Y = [], []                  # [dphi_L, dphi_R], [ds, dtheta]
        self.next_t = None

    # ---------------------------------------------------------------- input
    def add_fix(self, t, x, y):
        self.fix_t.append(t)
        self.fix_xy.append((x, y))

    def add_wheels(self, t, phi_l, phi_r):
        self.wh_t.append(t)
        self.wh_phi.append((phi_l, phi_r))

    def add_gyro(self, t, wz):
        if self.gy_t and t <= self.gy_t[-1]:
            return                               # duplicate / out-of-order sample
        th = self.gy_th[-1] + wz * (t - self.gy_t[-1]) if self.gy_t else 0.0
        self.gy_t.append(t)
        self.gy_th.append(th)

    def add_yaw(self, t, yaw):
        self.yaw_t.append(t)
        self.yaw.append(yaw)

    # ------------------------------------------------------------ windowing
    def process(self):
        """Turn all complete windows into regression samples. Returns #new."""
        if len(self.fix_t) < 4 or len(self.wh_t) < 2 or len(self.gy_t) < 2:
            return 0
        ft = np.asarray(self.fix_t)
        fxy = np.asarray(self.fix_xy)
        wt = np.asarray(self.wh_t)
        wp = np.asarray(self.wh_phi)
        gt, gth = np.asarray(self.gy_t), np.asarray(self.gy_th)
        yt, yv = np.asarray(self.yaw_t), np.asarray(self.yaw)
        t_start = max(ft[0], wt[0], gt[0]) + self.W + self.fix_avg
        t_end = min(ft[-1], wt[-1], gt[-1]) - self.fix_avg
        if self.next_t is None:
            self.next_t = t_start
        n_new = 0
        while self.next_t <= t_end:
            t1 = self.next_t
            t0 = t1 - self.W
            self.next_t += self.step
            m0 = np.abs(ft - t0) <= self.fix_avg
            m1 = np.abs(ft - t1) <= self.fix_avg
            if m0.sum() < 2 or m1.sum() < 2:
                continue
            dphi_l = np.interp(t1, wt, wp[:, 0]) - np.interp(t0, wt, wp[:, 0])
            dphi_r = np.interp(t1, wt, wp[:, 1]) - np.interp(t0, wt, wp[:, 1])
            if abs(dphi_l) + abs(dphi_r) < self.min_angle:
                continue                          # (almost) standing still
            my = (yt >= t0) & (yt <= t1)
            if my.sum() < 2:
                continue
            psi = np.angle(np.mean(np.exp(1j * yv[my])))     # mean IMU (relative) yaw
            dp = fxy[m1].mean(axis=0) - fxy[m0].mean(axis=0)
            chord = float(np.hypot(dp[0], dp[1]))
            dth = np.interp(t1, gt, gth) - np.interp(t0, gt, gth)
            arc_factor = (0.5 * dth) / np.sin(0.5 * dth) if abs(dth) > 1e-3 else 1.0
            sgn = 1.0 if dphi_l + dphi_r >= 0.0 else -1.0
            if abs(dth) < self.straight_turn:
                ds = sgn * chord * arc_factor
                if chord >= self.min_straight_dist:
                    course = np.arctan2(dp[1], dp[0]) + (0.0 if sgn > 0 else np.pi)
                    self.delta_samples.append(np.exp(1j * (course - psi)))
            else:
                delta = self.yaw_offset
                if delta is None:
                    self.n_skipped += 1
                    continue
                heading = psi + delta
                ds = (dp[0] * np.cos(heading) + dp[1] * np.sin(heading)) * arc_factor
            self.U.append([dphi_l, dphi_r])
            self.Y.append([ds, dth])
            n_new += 1
        return n_new

    @property
    def yaw_offset(self):
        """delta = world heading - IMU yaw (circular mean), None until known."""
        if len(self.delta_samples) < 3:
            return None
        return float(np.angle(np.mean(self.delta_samples)))

    # ------------------------------------------------------------------ fit
    def fit(self, min_samples: int = 20):
        """Least squares J (2x2) and the residual covariance, or (ideal, None)."""
        if len(self.U) < min_samples:
            return ideal_jacobian(), None
        U = np.asarray(self.U)
        Y = np.asarray(self.Y)
        JT, *_ = np.linalg.lstsq(U, Y, rcond=None)
        resid = Y - U @ JT
        return JT.T, np.cov(resid.T)


# Backwards-compatible name
KinematicsIdentifier = WindowKinematicsIdentifier
