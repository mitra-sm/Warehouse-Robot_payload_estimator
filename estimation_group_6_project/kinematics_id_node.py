#!/usr/bin/env python3
"""
Bonus node -- empirical forward-kinematics identification.

Fits  [v, omega]^T = J [w_L, w_R]^T  from sensor data only, through the
increment form over sliding windows (see core/kinematics_id.py):
    Delta phi_L/R <- /joint_states wheel positions (stamped)
    Delta theta   <- integrated gyro rate (/imu/data, stamped)
    Delta s       <- beacon trilateration fixes averaged around the window
                     ends: chord length (straight windows) or projection on
                     the IMU heading + learnt spawn-yaw offset (turning ones)
Range messages carry no stamp, so each fix is tagged with the latest IMU
stamp (both are simulation time). Ground truth is never used.

Publishes /estimation/kinematics (Float64MultiArray [J11 J12 J21 J22]) every
`fit_period` s; the EKF uses it when `use_learned_kinematics:=true`. Also
writes <output_file> (JSON) with J, r_eff, L_eff and the residual covariance.
"""
import signal
import json
import os

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray

from .core.kinematics_id import (WindowKinematicsIdentifier, effective_parameters,
                                 ideal_jacobian)
from .core.trilateration import trilaterate, trilaterate_gn
from .core.models import Z_BASE
from . import ros_utils as U


class KinematicsIdNode(Node):
    def __init__(self):
        super().__init__("kinematics_id")
        self.declare_parameter("range_msg_type", U.DEFAULT_RANGE_TYPE)
        self.declare_parameter("fit_period", 3.0)
        self.declare_parameter("window", 1.5)            # [s] increment window
        self.declare_parameter("window_step", 0.25)      # [s] between windows
        self.declare_parameter("fix_average", 0.15)      # [s] fixes averaged at each end
        self.declare_parameter("min_wheel_angle", 0.5)   # [rad] skip near-standstill windows
        self.declare_parameter("z_base", Z_BASE)
        self.declare_parameter("output_file",
                               os.path.expanduser("~/estimation_results/kinematics.json"))
        g = lambda k: self.get_parameter(k).value  # noqa: E731
        self.ident = WindowKinematicsIdentifier(window=g("window"), step=g("window_step"),
                                                fix_avg=g("fix_average"),
                                                min_wheel_angle=g("min_wheel_angle"))
        RangeMsg, self.range_get, _ = U.range_msg_class(g("range_msg_type"))
        self.ranges = [np.nan] * 4
        self.range_tag = [None] * 4
        self.last_imu_t = None
        self.left_idx = self.right_idx = None
        self.pub = self.create_publisher(Float64MultiArray, U.TOPIC_KIN, 10)
        for i, topic in enumerate(U.TOPIC_RANGES):
            self.create_subscription(RangeMsg, topic, lambda m, i=i: self.cb_range(i, m),
                                     U.SENSOR_QOS)
        self.create_subscription(Imu, U.TOPIC_IMU, self.cb_imu, U.SENSOR_QOS)
        self.create_subscription(JointState, U.TOPIC_JOINTS, self.cb_joints, U.SENSOR_QOS)
        self.create_timer(g("fit_period"), self.fit)
        self.get_logger().info("kinematics identification running (window regression)")

    def cb_imu(self, msg):
        t = U.stamp_to_sec(msg.header.stamp)
        self.last_imu_t = t
        self.ident.add_gyro(t, float(msg.angular_velocity.z))
        self.ident.add_yaw(t, U.quat_to_yaw(msg.orientation))

    def cb_range(self, i, msg):
        if self.last_imu_t is None:
            return
        self.ranges[i] = self.range_get(msg)
        self.range_tag[i] = self.last_imu_t
        tags = [t for t in self.range_tag if t is not None]
        # one fix per complete, fresh set of four ranges (they arrive together at 10 Hz)
        if len(tags) < 4 or max(tags) - min(tags) > 0.05 or not np.all(np.isfinite(self.ranges)):
            return
        zb = self.get_parameter("z_base").value
        fix = trilaterate(self.ranges, z_base=zb)
        if fix is None:
            return
        x, y = trilaterate_gn(self.ranges, fix, z_base=zb)
        self.ident.add_fix(float(np.mean(tags)), x, y)
        self.range_tag = [None] * 4

    def cb_joints(self, msg):
        if self.left_idx is None:
            self.left_idx, self.right_idx = U.classify_wheels(list(msg.name))
        if len(msg.position) != len(msg.name) or not msg.position:
            return
        pos = np.asarray(msg.position)
        self.ident.add_wheels(U.stamp_to_sec(msg.header.stamp),
                              float(pos[self.left_idx].mean()),
                              float(pos[self.right_idx].mean()))

    def fit(self):
        self.ident.process()
        J, cov = self.ident.fit()
        if cov is None:
            return
        r_eff, L_eff = effective_parameters(J)
        Ji = ideal_jacobian()
        r_i, L_i = effective_parameters(Ji)
        d = self.ident.yaw_offset
        self.get_logger().info(
            f"n={len(self.ident.U)}  J={np.round(J, 4).tolist()}  r_eff={r_eff:.4f} m "
            f"(ideal {r_i:.4f})  L_eff={L_eff:.4f} m (ideal {L_i:.4f})  "
            f"IMU yaw offset={'unknown' if d is None else f'{d:+.3f} rad'}")
        self.pub.publish(Float64MultiArray(data=J.flatten().tolist()))
        try:
            path = self.get_parameter("output_file").value
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                json.dump({"J": J.tolist(), "J_ideal": Ji.tolist(), "r_eff": r_eff,
                           "L_eff": L_eff, "r_ideal": r_i, "L_ideal": L_i,
                           "n_windows": len(self.ident.U), "resid_cov": cov.tolist(),
                           "window_s": self.ident.W,
                           "imu_yaw_offset": self.ident.yaw_offset,
                           "n_turning_windows_skipped": self.ident.n_skipped}, f, indent=2)
        except OSError:
            pass


def main(args=None):
    rclpy.init(args=args)
    node = KinematicsIdNode()
    U.ensure_clock(node)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError as e:
        # rclpy (Humble) raises "Unable to convert call argument to Python
        # object" from the executor when SIGINT arrives mid-spin: shutdown race
        if "Unable to convert" not in str(e):
            raise
    finally:
        # a second Ctrl-C / SIGINT must not abort the cleanup (final save)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
