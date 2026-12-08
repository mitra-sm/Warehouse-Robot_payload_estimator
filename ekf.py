"""
Phase 2 -- Extended Kalman filter for the planar robot.

State   x = [x, y, theta, v, omega, delta]^T       (eq. 9, first form, + delta)
Input   u = a_x  (IMU body-x acceleration, 100 Hz)

delta is the offset of the IMU yaw: the Gazebo IMU reports its orientation
relative to the pose it had when the simulation started (the spawn pose), so
its yaw psi is the world heading minus the spawn yaw:

        psi = theta - delta,   delta = spawn yaw (constant, unknown)

Without delta the filter takes psi for the world heading and is wrong by the
spawn yaw for the whole mission (positions then drift when the robot moves).
delta is estimated jointly with the state: it is observable because theta is
observable through the motion (the beacon ranges see where the robot goes).

Process model (Euler, step dt):
    x'     = x + v cos(theta) dt
    y'     = y + v sin(theta) dt
    theta' = theta + omega dt
    v'     = v + a_x dt              + w_v     (IMU accel noise + model noise)
    omega' = omega                   + w_w     (random walk)
    delta' = delta                   + w_d     (constant; tiny random walk)

Measurements:
    gyro      z = omega                          R = sigma_gyro^2
    beacon i  z = sqrt((x-xbi)^2+(y-ybi)^2+zb^2) R = sigma_d^2  (from Phase 1)
    encoders  z = [v, omega] = J [w_L, w_R]      R = diag(sig_v^2, sig_w^2)
              (J = analytic kinematics or the learned matrix of the bonus task)
    IMU yaw   z = theta - delta (from the IMU quaternion)  R = sigma_yaw^2
    course    z = theta, the direction of the displacement between two beacon
              fixes while the robot drives straight (course over ground). It is
              what makes theta -- and so delta -- observable quickly after the
              start; afterwards the ranges keep it observable.

Ground-truth topics are never used here.
"""
import numpy as np
from .models import BEACONS, SIGMA_GYRO, SIGMA_ACC, wrap_angle

IDX_X, IDX_Y, IDX_TH, IDX_V, IDX_W, IDX_D = range(6)
NX = 6
# large angular variance = "unknown" (the first heading measurement then sets it)
UNKNOWN_ANGLE_VAR = 10.0


class PlanarEKF:
    def __init__(self, x0=None, P0=None,
                 sigma_acc=SIGMA_ACC, sigma_gyro=SIGMA_GYRO,
                 sigma_range=0.05, q_v=0.05, q_w=0.05, q_pos=1e-4, q_th=1e-5,
                 q_delta=1e-7, z_base=0.0, beacons=BEACONS, gate_sigma=5.0):
        self.x = np.zeros(NX)
        if x0 is not None:
            x0 = np.asarray(x0, float)
            self.x[:x0.size] = x0
        if P0 is None:
            self.P = np.diag([4.0, 4.0, 1.0, 0.5, 0.5, UNKNOWN_ANGLE_VAR])
        else:
            P0 = np.asarray(P0, float)
            self.P = np.diag([4.0, 4.0, 1.0, 0.5, 0.5, UNKNOWN_ANGLE_VAR])
            n = P0.shape[0]
            self.P[:n, :n] = P0
        self.sigma_acc = sigma_acc
        self.sigma_gyro = sigma_gyro
        self.sigma_range = sigma_range
        self.q_v, self.q_w, self.q_pos, self.q_th = q_v, q_w, q_pos, q_th
        self.q_delta = q_delta
        self.z_base = z_base
        self.beacons = beacons
        self.gate = gate_sigma
        # While the heading is unknown (spawn yaw not yet found) the motion
        # must not be integrated along the wrong heading: the position is then
        # a random walk of step v dt held by the ranges, and theta is left to
        # the course-over-ground update. Otherwise the linearised coupling
        # collapses P_theta onto a wrong heading within a second and the
        # course update is gated out afterwards (seen in Gazebo: 2.1 rad
        # instead of -0.85, the mission then failed).
        self.heading_known = True
        self.last_innov = {}
        self.n_rejected = 0
        self.consec_rej = {}
        self.max_consec_rej = 20   # after this many rejections in a row -> inflate P
        self.max_consec_rej_enc = 100   # encoders: 2 s at 50 Hz (wheel slip lasts < 1 s)

    # ---------------------------------------------------------------- predict
    def predict(self, dt: float, a_x: float):
        if dt <= 0.0:
            return
        x, y, th, v, w, d = self.x
        c, s = np.cos(th), np.sin(th)
        F = np.eye(NX)
        F[IDX_TH, IDX_W] = dt
        q_xy = self.q_pos * dt
        if self.heading_known:
            self.x = np.array([x + v * c * dt,
                               y + v * s * dt,
                               wrap_angle(th + w * dt),
                               v + a_x * dt,
                               w,
                               d])
            F[IDX_X, IDX_TH] = -v * s * dt
            F[IDX_X, IDX_V] = c * dt
            F[IDX_Y, IDX_TH] = v * c * dt
            F[IDX_Y, IDX_V] = s * dt
        else:
            # direction of travel unknown: position random walk of step v dt
            self.x = np.array([x, y, wrap_angle(th + w * dt), v + a_x * dt, w, d])
            q_xy += (v * dt) ** 2
        Q = np.diag([q_xy, q_xy, self.q_th * dt,
                     (self.sigma_acc * dt) ** 2 + self.q_v * dt,
                     self.q_w * dt,
                     self.q_delta * dt])
        self.P = F @ self.P @ F.T + Q

    # ----------------------------------------------------------------- update
    def _update(self, z, h, H, R, key, angular=False, max_rej=None):
        """max_rej: after this many rejections in a row the variances of the
        states this sensor observes are inflated by 1 and the measurement is
        accepted (recovers a diverged filter). Beacons: 20 (2 s). Encoders:
        100 (2 s at 50 Hz) -- they are legitimately wrong for up to ~1 s when
        the wheels lock up or spin at the brake torque, and must stay rejected
        that long; the IMU carries v meanwhile."""
        if max_rej is None:
            max_rej = self.max_consec_rej
        y = z - h
        if angular:
            y = wrap_angle(y)
        S = H @ self.P @ H.T + R
        # chi-square style gating on normalised innovation
        nis = float(y @ np.linalg.solve(S, y))
        self.last_innov[key] = (y, nis)
        # gate only once the filter has converged (large P -> accept everything)
        converged = (self.P[IDX_X, IDX_X] + self.P[IDX_Y, IDX_Y]) < 1.0
        if self.gate is not None and converged and nis > self.gate ** 2 * y.size:
            self.n_rejected += 1
            self.consec_rej[key] = self.consec_rej.get(key, 0) + 1
            if self.consec_rej[key] <= max_rej:
                return False
            # persistent rejection -> the filter has diverged; re-open the
            # variances of the observed states and accept
            for j in np.flatnonzero(np.any(H != 0.0, axis=0)):
                self.P[j, j] += 1.0
            S = H @ self.P @ H.T + R
        self.consec_rej[key] = 0
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[IDX_TH] = wrap_angle(self.x[IDX_TH])
        self.x[IDX_D] = wrap_angle(self.x[IDX_D])
        I_KH = np.eye(NX) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T   # Joseph form
        return True

    def update_gyro(self, omega_meas: float):
        H = np.zeros((1, NX)); H[0, IDX_W] = 1.0
        return self._update(np.array([omega_meas]), self.x[[IDX_W]], H,
                            np.array([[self.sigma_gyro ** 2]]), "gyro")

    def range_prediction(self, i: int):
        bx, by, bz = self.beacons[i]
        dx, dy = self.x[IDX_X] - bx, self.x[IDX_Y] - by
        dz = self.z_base - bz
        h = np.sqrt(dx * dx + dy * dy + dz * dz)
        return h, dx, dy

    def update_range(self, i: int, r_meas: float, sigma=None):
        h, dx, dy = self.range_prediction(i)
        H = np.zeros((1, NX))
        H[0, IDX_X] = dx / h
        H[0, IDX_Y] = dy / h
        sig = self.sigma_range if sigma is None else sigma
        return self._update(np.array([r_meas]), np.array([h]), H,
                            np.array([[sig ** 2]]), f"beacon{i+1}")

    def update_encoders(self, v_enc: float, w_enc: float,
                        sigma_v=0.05, sigma_w=0.05):
        """Wheel odometry. Wheels lock up / spin when the brake torque is
        applied (encoder speed 0.9 -> 0.15 m/s in 30 ms while the body still
        moves at 1.2 m/s): rejected by the gate for up to max_consec_rej_enc
        updates before the filter trusts them again."""
        H = np.zeros((2, NX)); H[0, IDX_V] = 1.0; H[1, IDX_W] = 1.0
        return self._update(np.array([v_enc, w_enc]), self.x[[IDX_V, IDX_W]],
                            H, np.diag([sigma_v ** 2, sigma_w ** 2]), "enc",
                            max_rej=self.max_consec_rej_enc)

    def update_yaw(self, yaw_meas: float, sigma_yaw=0.05):
        """IMU yaw: psi = theta - delta (relative to the IMU's start pose)."""
        H = np.zeros((1, NX)); H[0, IDX_TH] = 1.0; H[0, IDX_D] = -1.0
        h = np.array([wrap_angle(self.x[IDX_TH] - self.x[IDX_D])])
        return self._update(np.array([yaw_meas]), h, H,
                            np.array([[sigma_yaw ** 2]]), "yaw", angular=True)

    def update_course(self, course_meas: float, sigma_course: float):
        """
        Course over ground = heading (robot driving straight, no slip):
        direction of the displacement between two beacon fixes.  Makes theta
        observable without the ranges' motion coupling, i.e. right away.
        """
        H = np.zeros((1, NX)); H[0, IDX_TH] = 1.0
        ok = self._update(np.array([course_meas]), self.x[[IDX_TH]], H,
                          np.array([[sigma_course ** 2]]), "course", angular=True)
        if ok:
            self.heading_known = True
        return ok

    # --------------------------------------------------------------- helpers
    @property
    def world_velocity(self):
        v, th = self.x[IDX_V], self.x[IDX_TH]
        return v * np.cos(th), v * np.sin(th)

    @property
    def yaw_offset(self) -> float:
        return float(self.x[IDX_D])

    @property
    def state5(self):
        """[x, y, theta, v, omega] (without the IMU yaw offset)."""
        return self.x[:5]

    @property
    def P5(self):
        return self.P[:5, :5]

    def set_pose(self, x, y, theta=None, pos_var=0.25, th_var=1.0):
        self.x[IDX_X], self.x[IDX_Y] = x, y
        self.P[IDX_X, IDX_X] = self.P[IDX_Y, IDX_Y] = pos_var
        if theta is not None:
            self.x[IDX_TH] = wrap_angle(theta)
            self.P[IDX_TH, IDX_TH] = th_var
            self.heading_known = th_var < 1.0     # a real prior, not "unknown"

    def set_yaw_offset(self, delta: float, var: float = UNKNOWN_ANGLE_VAR):
        """delta = world heading - IMU yaw.  var=UNKNOWN_ANGLE_VAR: unknown."""
        self.x[IDX_D] = wrap_angle(delta)
        self.P[IDX_D, :] = 0.0
        self.P[:, IDX_D] = 0.0
        self.P[IDX_D, IDX_D] = var
