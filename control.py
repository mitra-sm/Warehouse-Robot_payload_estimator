"""
Phase 3 -- control laws (pure numpy, no ROS).

Cascade:
    estimated pose  --> go-to-goal law --> (v_des, w_des)
    (v_des, w_des)  --> PI + mass feed-forward --> wheel torques (4 x effort)

Only *estimated* quantities (EKF state, m_hat) are fed back.
"""
from dataclasses import dataclass
import numpy as np
from .models import (R_W, L_TRACK, TAU_MAX, wrap_angle)


@dataclass
class GoToGoalGains:
    k_v: float = 0.6         # [1/s]   speed  vs distance
    k_th: float = 2.0        # [1/s]   yaw-rate vs heading error
    v_max: float = 0.8       # [m/s]
    w_max: float = 1.2       # [rad/s]
    d_slow: float = 1.5      # [m] start braking radius
    d_stop: float = 0.15     # [m] goal tolerance
    v_stop: float = 0.03     # [m/s] "complete stop" threshold


def go_to_goal(x, y, th, goal, g: GoToGoalGains):
    """Returns (v_des, w_des, distance, done)."""
    dx, dy = goal[0] - x, goal[1] - y
    d = float(np.hypot(dx, dy))
    if d < g.d_stop:
        return 0.0, 0.0, d, True
    e_th = wrap_angle(np.arctan2(dy, dx) - th)
    w_des = float(np.clip(g.k_th * e_th, -g.w_max, g.w_max))
    # speed scales with distance and is suppressed while badly misaligned
    v_des = min(g.v_max, g.k_v * d) * max(0.0, np.cos(e_th)) ** 2
    if abs(e_th) > np.pi / 2:
        v_des = 0.0
    return float(v_des), w_des, d, False


class WheelTorqueController:
    """
    Inner velocity loop.  Longitudinal:  F = M_eff * a_ff + c v + PI(v_des - v)
    Each wheel gets tau = F r_w / 4.  Yaw: a torque difference between the
    left and right sides, tau_R = tau_lin + tau_yaw, tau_L = tau_lin - tau_yaw.
    """

    def __init__(self, M_eff=60.0, c_visc=0.0, f0=0.0,
                 kp_v=60.0, ki_v=20.0, kp_w=8.0, ki_w=3.0,
                 a_max=0.8, tau_max=TAU_MAX):
        self.M_eff, self.c, self.f0 = M_eff, c_visc, f0
        self.kp_v, self.ki_v, self.kp_w, self.ki_w = kp_v, ki_v, kp_w, ki_w
        self.a_max, self.tau_max = a_max, tau_max
        self.int_v = 0.0
        self.int_w = 0.0
        self.v_ref = 0.0

    def reset(self):
        self.int_v = self.int_w = 0.0
        self.v_ref = 0.0

    def set_mass(self, M_eff, c_visc=None, f0=None):
        self.M_eff = M_eff
        if c_visc is not None:
            self.c = c_visc
        if f0 is not None:
            self.f0 = f0

    def compute(self, v_des, w_des, v_hat, w_hat, dt):
        # slew-limited reference -> feed-forward acceleration
        dv = np.clip(v_des - self.v_ref, -self.a_max * dt, self.a_max * dt)
        a_ff = dv / dt if dt > 0 else 0.0
        self.v_ref += dv

        e_v = self.v_ref - v_hat
        e_w = w_des - w_hat
        self.int_v = np.clip(self.int_v + e_v * dt, -2.0, 2.0)
        self.int_w = np.clip(self.int_w + e_w * dt, -2.0, 2.0)

        F = (self.M_eff * a_ff + self.c * v_hat + self.f0 * np.sign(self.v_ref)
             + self.kp_v * e_v + self.ki_v * self.int_v)
        tau_lin = F * R_W / 4.0
        tau_yaw = self.kp_w * e_w + self.ki_w * self.int_w

        tau_L = np.clip(tau_lin - tau_yaw, -self.tau_max, self.tau_max)
        tau_R = np.clip(tau_lin + tau_yaw, -self.tau_max, self.tau_max)
        return tau_L, tau_R


def excitation_profile(t, amp=2.0, t_static=3.0, t_ramp=2.0, t_hold=2.0,
                       t_brake=1.2):
    """
    Open-loop torque sequence (identical on all 4 wheels) used during the
    calibration phase.  Returns (tau_per_wheel, phase_name).

        0 .. t_static     : 0                (stationary -> range-noise samples)
        .. + t_ramp       : 0 -> +amp ramp   (varying F breaks collinearity
                                              between F and the friction terms)
        .. + t_hold       : +0.6 amp         (persistent excitation)
        .. + t_brake      : -amp             (decelerate back to ~rest)
        afterwards        : 0
    Keep amp small (2-4 N m) so the robot travels only ~1-2 m.
    """
    if t < t_static:
        return 0.0, "static"
    t -= t_static
    if t < t_ramp:
        return amp * t / t_ramp, "dynamic"
    t -= t_ramp
    if t < t_hold:
        return 0.6 * amp, "dynamic"
    t -= t_hold
    if t < t_brake:
        return -amp, "dynamic"
    return 0.0, "done"


def excitation_duration(t_static=3.0, t_ramp=2.0, t_hold=2.0, t_brake=1.2):
    return t_static + t_ramp + t_hold + t_brake
