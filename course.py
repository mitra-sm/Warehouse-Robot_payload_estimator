"""
Course over ground from beacon fixes (pure numpy, no ROS).

While the robot drives straight the direction of its displacement is its
heading. The displacement between two groups of trilateration fixes
`period` seconds apart (each averaged over `window` seconds) is therefore a
measurement of the world heading theta, with variance

    var = sigma_fix^2 (1/n_a + 1/n_b) / d^2 + sigma_extra^2

(sigma_fix ~ the error of one fix, d the displacement, sigma_extra for
lateral skid and the chord/arc difference). It is what makes the heading --
and the offset of the IMU yaw, which the simulation reports relative to the
spawn pose -- observable right after the start. The sign of the forward
speed tells whether the robot moves towards or away from the course.
"""
from collections import deque
import numpy as np
from .models import wrap_angle


class CourseOverGround:
    def __init__(self, period: float = 1.0, window: float = 0.3,
                 min_dist: float = 0.25, max_turn: float = 0.15,
                 min_speed: float = 0.1, sigma_extra: float = 0.03):
        self.period, self.window = period, window
        self.min_dist, self.max_turn = min_dist, max_turn
        self.min_speed, self.sigma_extra = min_speed, sigma_extra
        self.fixes = deque(maxlen=200)       # (t, x, y)
        self.yaw = deque(maxlen=1000)        # (t, psi) IMU yaw, relative is fine
        self.last_t = None

    def add_fix(self, t, x, y):
        self.fixes.append((float(t), float(x), float(y)))

    def add_yaw(self, t, psi):
        self.yaw.append((float(t), float(psi)))

    def _yaw_at(self, t, yt, yv):
        return float(np.angle(np.interp(t, yt, np.cos(yv)) + 1j * np.interp(t, yt, np.sin(yv))))

    def measurement(self, t, v, sigma_fix):
        """
        Course measurement at time t, or None.  v: current forward speed
        estimate (sign and standstill check), sigma_fix: 1-sigma error of a
        single fix.  Returns (course_at_t, sigma_course, dist, turn).
        """
        if self.last_t is not None and t - self.last_t < self.period:
            return None
        if len(self.yaw) < 2 or abs(v) < self.min_speed:
            return None
        t0 = t - self.period
        A = [(x, y) for (tf, x, y) in self.fixes if t - self.window <= tf <= t]
        B = [(x, y) for (tf, x, y) in self.fixes if t0 - self.window <= tf <= t0]
        if len(A) < 2 or len(B) < 2:
            return None
        pa, pb = np.mean(A, axis=0), np.mean(B, axis=0)
        d = pa - pb
        dist = float(np.hypot(d[0], d[1]))
        if dist < self.min_dist:
            return None
        # straight only: the IMU yaw must not have changed much over the span
        yt = np.array([h[0] for h in self.yaw])
        yv = np.array([h[1] for h in self.yaw])
        t_mid_b, t_mid_a = t0 - 0.5 * self.window, t - 0.5 * self.window
        if yt[0] > t_mid_b or yt[-1] < t_mid_a:
            return None
        turn = wrap_angle(self._yaw_at(t_mid_a, yt, yv) - self._yaw_at(t_mid_b, yt, yv))
        if abs(turn) > self.max_turn:
            return None
        course = float(np.arctan2(d[1], d[0]))
        if v < 0.0:                       # reversing: the course is behind
            course += np.pi
        # the displacement gives the mean heading over the span; the state is at t
        course_now = wrap_angle(course + 0.5 * turn)
        var = sigma_fix ** 2 * (1.0 / len(A) + 1.0 / len(B)) / dist ** 2 + self.sigma_extra ** 2
        self.last_t = t
        return float(course_now), float(np.sqrt(var)), dist, float(turn)
