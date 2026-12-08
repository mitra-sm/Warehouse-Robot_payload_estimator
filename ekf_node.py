#!/usr/bin/env python3
"""
Phase 2 node -- EKF fusing the 4 UWB ranges with the IMU (and optionally the
wheel encoders and the IMU quaternion yaw).

The IMU of the simulation reports its orientation relative to the pose it had
when the simulation started: its yaw is psi = theta - delta with delta the
spawn yaw. delta is a state of the filter (see core/ekf.py). It becomes
observable through the "course over ground" update: each second, while the
robot drives straight, the direction of the displacement between two beacon
fixes (trilateration, averaged over 0.3 s at both ends) is a measurement of
the world heading theta. The IMU yaw then only has to supply the drift-free
*relative* heading.

Publishes /estimation/state (nav_msgs/Odometry, pose = x,y,yaw; twist = v,
omega in the body frame; covariance filled) and /estimation/state_vector
([x y theta v omega] + the flattened 5x5 covariance of those states).
Ground truth is never subscribed to here.
"""
import signal
import json

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64MultiArray, String
from nav_msgs.msg import Odometry

from .core.ekf import PlanarEKF, IDX_V, UNKNOWN_ANGLE_VAR
from .core.course import CourseOverGround
from .core.trilateration import trilaterate, trilaterate_gn
from .core.kinematics_id import ideal_jacobian
from .core.models import SIGMA_ACC, SIGMA_GYRO, Z_BASE
from . import ros_utils as U


class EKFNode(Node):
    def __init__(self):
        super().__init__("ekf_node")
        p = self.declare_parameters("", [
            ("range_msg_type", U.DEFAULT_RANGE_TYPE),
            ("sigma_acc", SIGMA_ACC), ("sigma_gyro", SIGMA_GYRO),
            ("sigma_range_init", 0.10),
            ("q_v", 0.005), ("q_w", 0.05), ("q_pos", 1e-3), ("q_th", 1e-5),
            ("q_delta", 1e-7),
            ("use_encoders", True), ("sigma_enc_v", 0.02), ("sigma_enc_w", 0.08),
            ("use_imu_yaw", True), ("sigma_yaw", 0.05),
            ("use_learned_kinematics", False),
            ("gate_sigma", 6.0), ("z_base", Z_BASE),
            ("publish_rate", 50.0),
            # course-over-ground heading update (see module docstring)
            ("use_course", True),
            ("course_period", 1.0),        # [s] between two fixes compared
            ("course_window", 0.3),        # [s] fixes averaged at each end
            ("course_min_dist", 0.25),     # [m] minimum displacement
            ("course_max_turn", 0.15),     # [rad] IMU yaw change allowed ("straight")
            ("course_min_speed", 0.1),     # [m/s] |v| needed (gives the sign)
            ("course_sigma_extra", 0.03),  # [rad] lateral slip / arc error
            # IMU samples with |a_x| above this [m/s^2] are contact jolts (the
            # wheels locking up at the brake step gave ~-80 m/s^2 for 50 ms,
            # which integrated to v = -2.9 m/s), not motion: max drive
            # acceleration of the robot is ~0.8 m/s^2. They are dropped.
            ("acc_max", 4.0),
        ])
        g = lambda k: self.get_parameter(k).value  # noqa: E731
        self.ekf = PlanarEKF(sigma_acc=g("sigma_acc"), sigma_gyro=g("sigma_gyro"),
                             sigma_range=g("sigma_range_init"), q_v=g("q_v"),
                             q_w=g("q_w"), q_pos=g("q_pos"), q_th=g("q_th"),
                             q_delta=g("q_delta"),
                             z_base=g("z_base"), gate_sigma=g("gate_sigma"))
        self.use_enc, self.use_yaw = g("use_encoders"), g("use_imu_yaw")
        self.sig_enc_v, self.sig_enc_w, self.sig_yaw = g("sigma_enc_v"), g("sigma_enc_w"), g("sigma_yaw")
        self.use_course = g("use_course")
        self.course = CourseOverGround(period=g("course_period"), window=g("course_window"),
                                       min_dist=g("course_min_dist"), max_turn=g("course_max_turn"),
                                       min_speed=g("course_min_speed"),
                                       sigma_extra=g("course_sigma_extra"))
        self.J = ideal_jacobian()
        self.use_learned = g("use_learned_kinematics")
        self.initialised = False
        self.last_imu_t = None
        self.last_yaw = None
        self.left_idx = self.right_idx = None
        self.n_imu = 0
        self.n_acc_spikes = 0
        self.acc_max = g("acc_max")
        self.filter_stamp = None
        # beacon fixes from every complete set of 4 ranges (course-over-ground)
        self.ranges = [np.nan] * 4
        self.range_tag = [None] * 4
        self.n_course = 0
        # Phase-1 sensor biases (from /estimation/calibration), subtracted from
        # the raw measurements once known
        self.gyro_bias = 0.0
        self.acc_bias = 0.0
        self.range_bias = 0.0

        self.pub_state = self.create_publisher(Odometry, U.TOPIC_STATE, 10)
        self.pub_vec = self.create_publisher(Float64MultiArray, U.TOPIC_STATE_VEC, 10)

        RangeMsg, self.range_get, _ = U.range_msg_class(g("range_msg_type"))
        for i, topic in enumerate(U.TOPIC_RANGES):
            self.create_subscription(RangeMsg, topic,
                                     lambda m, i=i: self.cb_range(i, m), U.SENSOR_QOS)
        self.create_subscription(Imu, U.TOPIC_IMU, self.cb_imu, U.SENSOR_QOS)
        self.create_subscription(JointState, U.TOPIC_JOINTS, self.cb_joints, U.SENSOR_QOS)
        self.create_subscription(String, U.TOPIC_CALIB, self.cb_calib, U.RELIABLE_QOS)
        self.create_subscription(Float64MultiArray, U.TOPIC_KIN, self.cb_kin, 10)
        self.create_timer(1.0 / g("publish_rate"), self.publish)
        self.get_logger().info("EKF node ready, waiting for beacon ranges to initialise")

    # ------------------------------------------------------------ callbacks
    def cb_calib(self, msg):
        try:
            d = json.loads(msg.data)
            sig = float(d["sigma_d"]["mle"])
            first = abs(sig - self.ekf.sigma_range) > 1e-9
            if np.isfinite(sig) and sig > 1e-4:
                self.ekf.sigma_range = sig
            ib = d.get("imu_bias", {})
            if np.isfinite(ib.get("gyro_z_std", np.inf)):
                self.gyro_bias = float(ib["gyro_z"])
            if np.isfinite(ib.get("acc_x_std", np.inf)) and \
                    abs(ib["acc_x"]) > 3.0 * ib["acc_x_std"]:
                self.acc_bias = float(ib["acc_x"])
            rb = d.get("range_bias", {})
            self.range_bias = float(rb["b"]) if rb.get("significant") else 0.0
            if first:   # the calibration only re-published every 0.5 s
                self.get_logger().info(
                    f"calibration applied: sigma_d={sig:.4f} m, gyro bias={self.gyro_bias:+.2e}, "
                    f"acc bias={self.acc_bias:+.2e}, range bias={self.range_bias:+.4f}")
        except Exception as e:  
            self.get_logger().warn(f"bad calibration message: {e}")

    def cb_kin(self, msg):
        if len(msg.data) == 4:
            self.J = np.asarray(msg.data).reshape(2, 2)
            if self.use_learned:
                self.get_logger().info(f"using learned kinematics J={self.J.tolist()}")

    def cb_range(self, i, msg):
        r = self.range_get(msg) - self.range_bias
        if not np.isfinite(r):
            return
        if self.initialised:
            self.ekf.update_range(i, r)
        # ranges carry no stamp: tag them with the latest IMU stamp (both are
        # simulation time); the four beacons publish together at 10 Hz
        self.ranges[i] = r
        self.range_tag[i] = self.last_imu_t
        self.try_fix()

    def try_fix(self):
        tags = self.range_tag
        if any(t is None for t in tags) or max(tags) - min(tags) > 0.05 \
                or not np.all(np.isfinite(self.ranges)):
            return
        t = float(np.mean(tags))
        self.range_tag = [None] * 4
        fix = trilaterate(self.ranges, z_base=self.ekf.z_base)
        if fix is None:
            return
        x, y = trilaterate_gn(self.ranges, fix, z_base=self.ekf.z_base)
        if not self.initialised:
            # Heading: the IMU yaw is relative to the spawn pose, so the world
            # heading and the offset delta are both unknown (theta - delta is
            # known). The first course-over-ground update sets them.
            psi = self.last_yaw if self.last_yaw is not None else 0.0
            self.ekf.set_pose(x, y, psi, pos_var=0.5, th_var=UNKNOWN_ANGLE_VAR)
            self.ekf.set_yaw_offset(0.0, UNKNOWN_ANGLE_VAR)
            self.initialised = True
            self.get_logger().info(f"EKF initialised at x={x:.2f} y={y:.2f}; heading unknown "
                                   f"until the robot moves (IMU yaw {psi:+.3f} rad is relative "
                                   "to the spawn pose)")
        self.course.add_fix(t, x, y)
        if self.use_course:
            self.course_update(t)

    def course_update(self, t):
        """Heading from the direction of travel between two averaged fixes."""
        # sigma of one fix ~ sigma_d (4 beacons, GDOP ~ 1 inside the arena)
        m = self.course.measurement(t, self.ekf.x[IDX_V], self.ekf.sigma_range)
        if m is None:
            return
        course_now, sigma, dist, _ = m
        if self.ekf.update_course(course_now, sigma):
            self.n_course += 1
            if self.n_course in (1, 3, 10, 30):
                th = self.ekf.x[2]
                self.get_logger().info(
                    f"course update #{self.n_course}: course={course_now:+.3f} rad over "
                    f"{dist:.2f} m -> heading={th:+.3f} +- {np.sqrt(self.ekf.P[2, 2]):.3f} rad, "
                    f"IMU yaw offset delta={self.ekf.yaw_offset:+.3f} "
                    f"+- {np.sqrt(self.ekf.P[5, 5]):.3f} rad")

    def cb_imu(self, msg):
        t = U.stamp_to_sec(msg.header.stamp)
        self.filter_stamp = msg.header.stamp     # time the state estimate refers to
        if self.use_yaw:
            self.last_yaw = U.quat_to_yaw(msg.orientation)
            self.course.add_yaw(t, self.last_yaw)
        if not self.initialised:
            self.last_imu_t = t
            return
        dt = 0.01 if self.last_imu_t is None else float(np.clip(t - self.last_imu_t, 1e-4, 0.05))
        self.last_imu_t = t
        a_x = float(msg.linear_acceleration.x) - self.acc_bias
        if abs(a_x) > self.acc_max:
            self.n_acc_spikes += 1
            if self.n_acc_spikes in (1, 10, 100):
                self.get_logger().warn(f"IMU acceleration spike {a_x:+.1f} m/s^2 ignored "
                                       f"(#{self.n_acc_spikes}; wheel lock-up / contact jolt)")
            a_x = 0.0
        self.ekf.predict(dt, a_x)
        self.ekf.update_gyro(float(msg.angular_velocity.z) - self.gyro_bias)
        self.n_imu += 1
        if self.use_yaw and self.last_yaw is not None and self.n_imu % 10 == 0:
            self.ekf.update_yaw(self.last_yaw, self.sig_yaw)

    def cb_joints(self, msg):
        if not (self.use_enc and self.initialised):
            return
        if self.left_idx is None:
            self.left_idx, self.right_idx = U.classify_wheels(list(msg.name))
        if len(msg.velocity) != len(msg.name) or not msg.velocity:
            return
        vel = np.asarray(msg.velocity)
        wl, wr = vel[self.left_idx].mean(), vel[self.right_idx].mean()
        J = self.J if self.use_learned else ideal_jacobian()
        v_enc, w_enc = J @ np.array([wl, wr])
        self.ekf.update_encoders(float(v_enc), float(w_enc), self.sig_enc_v, self.sig_enc_w)

    # -------------------------------------------------------------- publish
    def publish(self):
        if not self.initialised:
            return
        x, y, th, v, w = self.ekf.state5
        P = self.ekf.P5
        od = Odometry()
        # stamp = time of the last IMU sample processed (simulation time), i.e. the
        # time the estimate is valid for -- not the publish time, which lags it
        # by 10-30 ms and would bias any comparison with ground truth
        od.header.stamp = (self.filter_stamp if self.filter_stamp is not None
                           else self.get_clock().now().to_msg())
        od.header.frame_id = "world"
        od.child_frame_id = "base_link"
        od.pose.pose.position.x, od.pose.pose.position.y = float(x), float(y)
        od.pose.pose.orientation = U.yaw_to_quat(th)
        cov = np.zeros((6, 6))
        cov[0, 0], cov[0, 1], cov[1, 0], cov[1, 1] = P[0, 0], P[0, 1], P[1, 0], P[1, 1]
        cov[5, 5] = P[2, 2]; cov[0, 5] = cov[5, 0] = P[0, 2]; cov[1, 5] = cov[5, 1] = P[1, 2]
        od.pose.covariance = cov.flatten().tolist()
        od.twist.twist.linear.x = float(v)
        od.twist.twist.angular.z = float(w)
        tc = np.zeros((6, 6)); tc[0, 0] = P[3, 3]; tc[5, 5] = P[4, 4]; tc[0, 5] = tc[5, 0] = P[3, 4]
        od.twist.covariance = tc.flatten().tolist()
        self.pub_state.publish(od)
        self.pub_vec.publish(Float64MultiArray(data=[float(x), float(y), float(th), float(v), float(w)]
                                               + P.flatten().tolist()))


def main(args=None):
    rclpy.init(args=args)
    node = EKFNode()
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
