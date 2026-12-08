"""Small helpers shared by the ROS 2 nodes."""
import time

import numpy as np
import rclpy
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

# Gazebo sensor plugins usually publish best-effort; a best-effort subscriber
# is compatible with both reliable and best-effort publishers.
SENSOR_QOS = QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT,
                        history=HistoryPolicy.KEEP_LAST)
RELIABLE_QOS = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                          history=HistoryPolicy.KEEP_LAST)

TOPIC_IMU = "/imu/data"
TOPIC_JOINTS = "/joint_states"
TOPIC_RANGES = ["/beacon1/range", "/beacon2/range", "/beacon3/range", "/beacon4/range"]
TOPIC_EFFORT_CMD = "/wheel_effort_controller/commands"
TOPIC_TRUTH = "/true_pos_and_vel"

TOPIC_STATE = "/estimation/state"               # nav_msgs/Odometry
TOPIC_STATE_VEC = "/estimation/state_vector"    # Float64MultiArray [x,y,th,v,w]
TOPIC_MASS = "/estimation/payload_mass"         # Float64 (final, batch)
TOPIC_MASS_RLS = "/estimation/payload_mass_rls"  # Float64 (streaming)
TOPIC_CALIB = "/estimation/calibration"         # String (JSON)
TOPIC_KIN = "/estimation/kinematics"            # Float64MultiArray [J11 J12 J21 J22]
TOPIC_PHASE = "/mission/phase"                  # String
TOPIC_GOAL = "/mission/goal"                    # PointStamped

DEFAULT_WHEEL_ORDER = ["front_left_wheel_joint", "front_right_wheel_joint",
                       "rear_left_wheel_joint", "rear_right_wheel_joint"]

# The simulation bridges the beacons as std_msgs/Float64
# (ignition.msgs.Double), see its parameter_bridge arguments.
DEFAULT_RANGE_TYPE = "std_msgs/Float64"


def ensure_clock(node, timeout: float = 5.0):
    """
    Make the node's timers run with or without a simulation clock.

    The parameter files set use_sim_time:=true; a simulation that does not
    bridge /clock (like the course's original one) would stall the nodes. With use_sim_time and no
    /clock, ROS time stays at 0 and no timer ever fires (the robot never
    moves). If no /clock publisher appears within `timeout` s, fall back to
    the system clock. All sensor timing uses the message stamps (simulation
    time) anyway, so only the controller loop / phase timing and the
    benchmark bookkeeping run on the node clock.
    """
    if not node.get_parameter("use_sim_time").value:
        return False
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        if node.count_publishers("/clock") > 0:
            node.get_logger().info("simulation clock found on /clock")
            return True
        rclpy.spin_once(node, timeout_sec=0.1)
    node.get_logger().warn(
        f"use_sim_time is set but nothing publishes /clock after {timeout:.0f} s "
        "-> using the system clock (sensor timing still uses message stamps)")
    node.set_parameters([Parameter("use_sim_time", Parameter.Type.BOOL, False)])
    return False


def stamp_to_sec(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def range_msg_class(type_name: str):
    """Allow the beacon topic type to be configured (sensor_msgs/Range or Float64)."""
    if type_name in ("sensor_msgs/Range", "sensor_msgs/msg/Range", "Range"):
        from sensor_msgs.msg import Range
        return Range, (lambda m: float(m.range)), True
    if type_name in ("std_msgs/Float32", "std_msgs/msg/Float32", "Float32"):
        from std_msgs.msg import Float32
        return Float32, (lambda m: float(m.data)), False
    from std_msgs.msg import Float64
    return Float64, (lambda m: float(m.data)), False


def classify_wheels(names):
    """
    Map joint names -> indices of (left wheels, right wheels) by substring.
    Returns (left_idx, right_idx).  Falls back to [0,2],[1,3] if ambiguous.
    """
    left, right = [], []
    for i, n in enumerate(names):
        ln = n.lower()
        if "wheel" not in ln and "joint" not in ln:
            continue
        if "left" in ln or ln.endswith("_l") or "_l_" in ln:
            left.append(i)
        elif "right" in ln or ln.endswith("_r") or "_r_" in ln:
            right.append(i)
    if not left or not right:
        n = len(names)
        left = [i for i in range(n) if i % 2 == 0]
        right = [i for i in range(n) if i % 2 == 1]
    return left, right


def quat_to_yaw(q) -> float:
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return float(np.arctan2(siny, cosy))


def yaw_to_quat(yaw):
    from geometry_msgs.msg import Quaternion
    q = Quaternion()
    q.z = float(np.sin(yaw / 2.0))
    q.w = float(np.cos(yaw / 2.0))
    return q
