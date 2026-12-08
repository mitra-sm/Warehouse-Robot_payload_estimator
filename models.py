"""
Physical constants and models for Scenario 3 (ELL7102 group project).

Everything here is pure numpy so that the estimators can be unit-tested
and simulated without ROS.
"""
import numpy as np

# ---------------------------------------------------------------------------
# A-priori ground truth (Section 3.3 of the problem statement)
# ---------------------------------------------------------------------------
R_W = 0.1651          # wheel radius [m]
W_W = 0.1143          # wheel width  [m]
M_W = 2.637           # wheel mass   [kg]
L_C, W_C, H_C = 0.9874, 0.5709, 0.27
M_ROBOT = 46.034      # chassis tare mass [kg]
A_HALF = 0.256        # half wheelbase [m]
B_HALF = 0.2854       # half track     [m]
L_TRACK = 2.0 * B_HALF  # effective track separation [m]
TAU_MAX = 100.0       # wheel torque limit [N m]
G = 9.81

Z_B = 2.0             # beacon height [m]
# Height of the robot base frame that the beacons range to. The problem
# statement approximates z_base ~ 0; in the robot description the base frame
# sits at the wheel-axle height: wheel radius - wheel-joint z offset.
WHEEL_JOINT_Z = 0.03282
Z_BASE = R_W - WHEEL_JOINT_Z   # = 0.1323 m
BEACONS = np.array([
    [ 9.95,  7.45, Z_B],   # 1 NE
    [-9.95,  7.45, Z_B],   # 2 NW
    [-9.95, -7.45, Z_B],   # 3 SW
    [ 9.95, -7.45, Z_B],   # 4 SE
])

RED_ZONE = np.array([7.5, 4.5])      # heavy  (> 5 kg)
GREEN_ZONE = np.array([7.5, -4.5])   # light  (<= 5 kg)
MASS_THRESHOLD = 5.0

# Rough sensor noise (Section 3.4) -- used only to initialise covariances
SIGMA_GYRO = 0.005    # rad/s
SIGMA_ACC = 0.02      # m/s^2

# Wheel rotational inertia (solid cylinder about its axle)
I_W = 0.5 * M_W * R_W ** 2


def known_effective_mass(tare_includes_wheels: bool = False) -> float:
    """
    Effective translational mass of the *unloaded* robot, i.e. everything
    except the payload.  With no-slip rolling every wheel contributes its own
    mass plus I_w / r_w^2 (rotational inertia reflected to translation).

        M_known = M_robot [+ 4 m_w] + 4 I_w / r_w^2

    `tare_includes_wheels` controls whether the 46.034 kg tare mass already
    contains the four wheels.  Verify with the test launch (known mass) and
    flip the flag if the mass estimate is offset by ~10.5 kg.
    """
    m = M_ROBOT + 4.0 * I_W / R_W ** 2
    if not tare_includes_wheels:
        m += 4.0 * M_W
    return m


def wrap_angle(a):
    """Wrap angle(s) to (-pi, pi]."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def yaw_from_quaternion(qx, qy, qz, qw) -> float:
    """Yaw (Z) from a quaternion (x, y, z, w)."""
    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    return float(np.arctan2(siny, cosy))


def wheel_force_from_torques(tau, r_w: float = R_W) -> float:
    """Net longitudinal ground force from the 4 wheel torques (no slip)."""
    return float(np.sum(tau)) / r_w


def diff_drive_forward_kinematics(omega_left, omega_right,
                                  r_w: float = R_W, track: float = L_TRACK):
    """Ideal analytic forward kinematics: wheel rates -> (v, omega)."""
    v = r_w * (omega_left + omega_right) / 2.0
    w = r_w * (omega_right - omega_left) / track
    return v, w
