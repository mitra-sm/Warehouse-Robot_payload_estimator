#!/usr/bin/env python3
"""
Benchmark node -- compares the estimates with the ground-truth topic
(/true_pos_and_vel, validation only) and writes CSV + metrics + figures.

Run it alongside the pipeline; results are flushed every `save_period` s and
on Ctrl-C to <output_dir>/ (default ~/estimation_results).

For the test launch pass the known mass:  --ros-args -p true_mass:=6.2
"""
import signal
import bisect
import csv
import subprocess
import sys
import json
import os
import time
from collections import deque
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from std_msgs.msg import Float64, Float64MultiArray, String
from nav_msgs.msg import Odometry

from rcl_interfaces.msg import ParameterDescriptor

from .core.metrics import error_stats, covariance_norms, error_covariance
from .core.models import BEACONS, RED_ZONE, GREEN_ZONE
from . import ros_utils as U


class BenchmarkNode(Node):
    def __init__(self):
        super().__init__("benchmark")
        # dynamic typing: accept true_mass:=6, 6.2, nan or .nan from launch / CLI
        self.declare_parameter("true_mass", float("nan"),
                               ParameterDescriptor(dynamic_typing=True))
        self.declare_parameter("output_dir", os.path.expanduser("~/estimation_results"))
        self.declare_parameter("save_period", 10.0)
        self.out = self.get_parameter("output_dir").value
        os.makedirs(self.out, exist_ok=True)
        try:
            self.true_mass = float(self.get_parameter("true_mass").value)
        except (TypeError, ValueError):
            self.true_mass = float("nan")

        self.truth = None          # latest truth (t, x, y, yaw, v_body, w)
        self.rows = []             # aligned rows at estimate rate
        self.mass_rows = []        # (t, m_rls)
        self.m_final, self.calib, self.phase = None, None, "?"
        self.P = []
        self.row_P = []
        self.n_saves = 0
        # ground truth history by stamp (500 Hz -> ~6 s), for time alignment
        self.truth_t = deque(maxlen=3000)
        self.truth_v = deque(maxlen=3000)
        self.t0 = None

        # deep queue: the 500 Hz truth must survive any pause of this node
        truth_qos = QoSProfile(depth=1000, reliability=ReliabilityPolicy.BEST_EFFORT,
                               history=HistoryPolicy.KEEP_LAST)
        self.create_subscription(Odometry, U.TOPIC_TRUTH, self.cb_truth, truth_qos)
        self.create_subscription(Odometry, U.TOPIC_STATE, self.cb_est, 10)
        self.create_subscription(Float64MultiArray, U.TOPIC_STATE_VEC, self.cb_vec, 10)
        self.create_subscription(Float64, U.TOPIC_MASS_RLS, self.cb_mrls, 10)
        self.create_subscription(Float64, U.TOPIC_MASS, self.cb_mass, U.RELIABLE_QOS)
        self.create_subscription(String, U.TOPIC_CALIB, self.cb_calib, U.RELIABLE_QOS)
        self.create_subscription(String, U.TOPIC_PHASE, self.cb_phase, U.RELIABLE_QOS)
        self.create_timer(self.get_parameter("save_period").value, self.save)
        self.get_logger().info(f"benchmark logging to {self.out}")

    def now(self):
        t = self.get_clock().now().nanoseconds * 1e-9
        if self.t0 is None:
            self.t0 = t
        return t - self.t0

    def cb_truth(self, msg):
        q = msg.pose.pose.orientation
        self.truth = (self.now(), msg.pose.pose.position.x, msg.pose.pose.position.y,
                      U.quat_to_yaw(q), msg.twist.twist.linear.x, msg.twist.twist.angular.z)
        ts = U.stamp_to_sec(msg.header.stamp)
        if not self.truth_t or ts > self.truth_t[-1]:
            self.truth_t.append(ts)
            self.truth_v.append(self.truth[1:])

    def truth_at(self, ts):
        """Ground truth interpolated at stamp ts (simulation time), or None."""
        tt = self.truth_t
        if len(tt) < 2 or ts < tt[0] or ts > tt[-1] + 0.05:
            return None
        k = bisect.bisect_left(tt, ts)
        if k >= len(tt):
            return self.truth_v[-1]
        if k == 0:
            return self.truth_v[0]
        a, b = self.truth_v[k - 1], self.truth_v[k]
        w = (ts - tt[k - 1]) / (tt[k] - tt[k - 1])
        dyaw = (b[2] - a[2] + np.pi) % (2 * np.pi) - np.pi
        yaw = (a[2] + w * dyaw + np.pi) % (2 * np.pi) - np.pi
        return (a[0] + w * (b[0] - a[0]), a[1] + w * (b[1] - a[1]), yaw,
                a[3] + w * (b[3] - a[3]), a[4] + w * (b[4] - a[4]))

    def cb_est(self, msg):
        if self.truth is None:
            return
        q = msg.pose.pose.orientation
        # compare at the estimate's own time: truth interpolated at its stamp
        # (both simulation time, with or without /clock)
        te = U.stamp_to_sec(msg.header.stamp)
        tr = self.truth_at(te)
        if tr is not None:
            t = te
            tx, ty, tyaw, tv, tw = tr
        elif self.truth_t and abs(te - self.truth_t[-1]) < 5.0:
            return            # comparable stamps but no truth around te: skip
        else:                 # stamps not comparable: latest truth (arrival time)
            t = self.now()
            tt, tx, ty, tyaw, tv, tw = self.truth
            if t - tt > 0.1:  # stale truth
                return
        self.rows.append([t, msg.pose.pose.position.x, msg.pose.pose.position.y,
                          U.quat_to_yaw(q), msg.twist.twist.linear.x, msg.twist.twist.angular.z,
                          tx, ty, tyaw, tv, tw, self.phase])
        # filter covariance at that time (latest /estimation/state_vector), for
        # +-3 sigma bounds and NEES in the post-processing
        self.row_P.append(self.P[-1].flatten() if self.P else np.full(25, np.nan))

    def cb_vec(self, msg):
        if len(msg.data) == 30:
            self.P.append(np.asarray(msg.data[5:]).reshape(5, 5))

    def cb_mrls(self, msg):
        self.mass_rows.append((self.now(), msg.data))

    def cb_mass(self, msg):
        if self.m_final is not None and msg.data == self.m_final:
            return  # the estimator re-publishes the final value periodically
        self.m_final = msg.data
        if np.isfinite(self.true_mass):
            self.get_logger().info(
                f"payload mass: estimate {self.m_final:.3f} kg, true {self.true_mass:.3f} kg "
                f"(error {self.m_final - self.true_mass:+.3f} kg)")
        else:
            self.get_logger().info(f"payload mass: estimate {self.m_final:.3f} kg "
                                   "(true mass unknown to the benchmark)")

    def cb_calib(self, msg):
        try:
            self.calib = json.loads(msg.data)
        except Exception:  # noqa: BLE001
            pass

    def cb_phase(self, msg):
        self.phase = msg.data

    # ----------------------------------------------------------------- save
    def save(self, plots=False):
        """Write CSV + metrics (cheap). Every third save and at shutdown the
        figures are drawn by a separate process (plot_results), so this node is
        never blocked long enough to drop data."""
        if len(self.rows) < 10:
            return
        A = np.array([r[:11] for r in self.rows], float)
        phases = [r[11] for r in self.rows]
        hdr = ["t", "x_est", "y_est", "yaw_est", "v_est", "w_est",
               "x_true", "y_true", "yaw_true", "v_true", "w_true", "phase"]
        hdr += [f"P{i}{j}" for i in range(5) for j in range(5)]
        with open(os.path.join(self.out, "trajectory.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(hdr)
            for r, p, P in zip(A, phases, self.row_P):
                w.writerow(list(r) + [p] + [float(v) for v in P])
        with open(os.path.join(self.out, "mass_rls.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["t", "m_rls"]); w.writerows(self.mass_rows)

        ph = np.array(phases)
        metrics = {"all": {}, "navigate_only": {}}
        sets = [("all", np.ones(len(A), bool)), ("navigate_only", ph == "navigate")]
        sets += [(f"phase_{p}", ph == p) for p in ("static", "dynamic", "navigate", "done")]
        for name, sel in sets:
            if sel.sum() < 5:
                continue
            B = A[sel]
            metrics[name] = {
                "x": error_stats(B[:, 1], B[:, 6]), "y": error_stats(B[:, 2], B[:, 7]),
                "yaw": error_stats(B[:, 3], B[:, 8], angular=True),
                "v": error_stats(B[:, 4], B[:, 9]), "omega": error_stats(B[:, 5], B[:, 10]),
                "pos_rmse": float(np.sqrt(np.mean((B[:, 1] - B[:, 6]) ** 2 + (B[:, 2] - B[:, 7]) ** 2))),
                # empirical covariance of the error vector e = x_est - x_true
                "error_covariance": error_covariance(B[:, 1:6], B[:, 6:11]),
            }
        if self.P:
            metrics["covariance"] = covariance_norms(self.P)
        metrics["mass"] = {"true": self.true_mass, "final_estimate": self.m_final,
                           "calibration": self.calib}
        if self.m_final is not None and np.isfinite(self.true_mass):
            metrics["mass"]["error"] = self.m_final - self.true_mass
        # final position vs zone
        tx, ty = A[-1, 6], A[-1, 7]
        metrics["final_true_pos"] = [float(tx), float(ty)]
        metrics["dist_to_red"] = float(np.hypot(tx - RED_ZONE[0], ty - RED_ZONE[1]))
        metrics["dist_to_green"] = float(np.hypot(tx - GREEN_ZONE[0], ty - GREEN_ZONE[1]))
        with open(os.path.join(self.out, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2, default=float)
        self.n_saves += 1
        if plots or self.n_saves % 3 == 0:
            self.spawn_plots()
        self.get_logger().info(f"saved {len(A)} samples -> {self.out}  "
                               f"pos RMSE={metrics['all'].get('pos_rmse', float('nan')):.4f} m")
    def spawn_plots(self):
        """Draw the figures from the saved files in a separate process, so the
        node is never blocked (and the drawing survives the node's shutdown)."""
        try:
            subprocess.Popen([sys.executable, "-m", "estimation_group_6_project.plot_results", self.out],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
        except OSError as e:
            self.get_logger().warn(f"could not start plot_results: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = BenchmarkNode()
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
        node.save(plots=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
