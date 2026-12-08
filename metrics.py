"""Benchmark statistics (Section 2, item 4b)."""
import numpy as np
from .models import wrap_angle


def error_stats(est, truth, angular=False):
    est, truth = np.asarray(est, float), np.asarray(truth, float)
    e = wrap_angle(est - truth) if angular else est - truth
    e = e[np.isfinite(e)]
    if e.size == 0:
        return {k: float("nan") for k in
                ("mean", "var", "std", "rmse", "max_abs", "n")}
    return {
        "mean": float(e.mean()),
        "var": float(e.var(ddof=1)) if e.size > 1 else 0.0,
        "std": float(e.std(ddof=1)) if e.size > 1 else 0.0,
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "max_abs": float(np.max(np.abs(e))),
        "n": int(e.size),
    }


def error_covariance(est, truth):
    """
    Empirical covariance of the state error e = x_est - x_true (columns
    x, y, yaw, v, omega; yaw wrapped) and its norms: Frobenius norm, trace,
    and the same for the 2x2 position block.
    """
    est, truth = np.asarray(est, float), np.asarray(truth, float)
    e = est - truth
    e[:, 2] = wrap_angle(e[:, 2])
    e = e[np.all(np.isfinite(e), axis=1)]
    if e.shape[0] < 3:
        return {"matrix": None, "frobenius": float("nan"), "trace": float("nan"),
                "pos_frobenius": float("nan")}
    C = np.cov(e.T)
    return {"matrix": C.tolist(), "frobenius": float(np.linalg.norm(C)),
            "trace": float(np.trace(C)),
            "pos_frobenius": float(np.linalg.norm(C[:2, :2]))}


def covariance_norms(P_list):
    """Frobenius norm and trace of the filter covariance over time."""
    P = np.asarray(P_list, float)
    if P.ndim != 3:
        return {"frob_mean": float("nan"), "trace_mean": float("nan")}
    fro = np.linalg.norm(P, axis=(1, 2))
    tr = np.trace(P, axis1=1, axis2=2)
    return {"frob_mean": float(fro.mean()), "frob_final": float(fro[-1]),
            "trace_mean": float(tr.mean()), "trace_final": float(tr[-1])}


def nees(err_list, P_list):
    """Normalised estimation error squared (filter consistency check)."""
    out = []
    for e, P in zip(err_list, P_list):
        e = np.asarray(e, float)
        try:
            out.append(float(e @ np.linalg.solve(P, e)))
        except np.linalg.LinAlgError:
            out.append(np.nan)
    return np.array(out)
