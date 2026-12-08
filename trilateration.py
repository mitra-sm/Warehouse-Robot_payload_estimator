"""
Closed-form / least-squares position fix from the four corner beacons.
Used to initialise the EKF and as a sensor-only velocity reference for the
bonus kinematic identification.
"""
import numpy as np
from .models import BEACONS


def trilaterate(ranges, beacons=BEACONS, z_base: float = 0.0):
    """
    ranges : iterable of 4 range readings (NaN allowed -> beacon skipped).
    Linearised least squares: subtracting the first beacon's equation from
    the others removes the quadratic terms.

        2(x1-xi) x + 2(y1-yi) y = ri^2 - r1^2 - (xi^2+yi^2) + (x1^2+y1^2)

    Returns (x, y) or None if fewer than 3 valid ranges.
    """
    r = np.asarray(ranges, float)
    ok = np.isfinite(r)
    if ok.sum() < 3:
        return None
    b = beacons[ok]
    r = r[ok]
    dz2 = (z_base - b[:, 2]) ** 2
    rho2 = r ** 2 - dz2                      # planar squared distance
    x1, y1 = b[0, 0], b[0, 1]
    A = 2.0 * np.column_stack([x1 - b[1:, 0], y1 - b[1:, 1]])
    y = rho2[1:] - rho2[0] - (b[1:, 0] ** 2 + b[1:, 1] ** 2) + (x1 ** 2 + y1 ** 2)
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(sol[0]), float(sol[1])


def trilaterate_gn(ranges, x0, beacons=BEACONS, z_base=0.0, iters=5):
    """Gauss-Newton refinement of the linear fix (nonlinear LS)."""
    r = np.asarray(ranges, float)
    ok = np.isfinite(r)
    p = np.array(x0, float)
    for _ in range(iters):
        d = beacons[ok, :2] - p
        h = np.sqrt(np.sum(d ** 2, axis=1) + (z_base - beacons[ok, 2]) ** 2)
        H = -d / h[:, None]
        step, *_ = np.linalg.lstsq(H, r[ok] - h, rcond=None)
        p = p + step
        if np.linalg.norm(step) < 1e-6:
            break
    return float(p[0]), float(p[1])
