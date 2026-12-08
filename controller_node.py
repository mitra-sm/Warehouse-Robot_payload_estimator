#!/usr/bin/env python3
"""
Phase 3 node -- mission state machine + effort controller.

    WAIT_STATE -> STATIC -> DYNAMIC -> DECIDE -> NAVIGATE -> DONE

* STATIC / DYNAMIC : open-loop torque excitation (calibration), the phase is
  broadcast on /mission/phase so the parameter estimator knows what to record
* DECIDE           : wait for /estimation/payload_mass, pick the zone
* NAVIGATE         : go-to-goal law on the *estimated* pose, PI + mass
                     feed-forward inner loop on the *estimated* v, omega
* DONE             : zero torque, hold

Feedback uses only /estimation/* topics -- never /true_pos_and_vel.
"""
import signal
import json
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from std_msgs.msg import Float64, Float64MultiArray, String
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PointStamped

from .core.control import (GoToGoalGains, go_to_goal, WheelTorqueController,
                           excitation_profile)
from .core.param_est import decide_zone
from .core.models import known_effective_mass, TAU_MAX
from . import ros_utils as U


class ControllerNode(Node):
    def __init__(self):
        super().__init__("mission_controller")
        self.declare_parameters("", [
            ("wheel_joint_order", U.DEFAULT_WHEEL_ORDER),
            ("control_rate", 100.0),
            ("excitation_amp", 2.0), ("t_static", 3.0), ("t_ramp", 2.0),
            ("t_hold", 2.0), ("t_brake", 1.2),
            ("mass_timeout", 5.0),
            ("k_v", 0.6), ("k_th", 2.0), ("v_max", 0.8), ("w_max", 1.2),
            ("d_stop", 0.15), ("v_stop", 0.03),
            ("kp_v", 60.0), ("ki_v", 20.0), ("kp_w", 8.0), ("ki_w", 3.0),
            ("a_max", 0.8), ("tau_max", TAU_MAX),
            ("mass_threshold", 5.0), ("tare_includes_wheels", False),
            ("goal_override_x", float("nan")), ("goal_override_y", float("nan")),
        ])
        g = lambda k: self.get_parameter(k).value  # noqa: E731
        self.order = list(g("wheel_joint_order"))
        self.dt = 1.0 / g("control_rate")
        self.exc = dict(amp=g("excitation_amp"), t_static=g("t_static"), t_ramp=g("t_ramp"),
                        t_hold=g("t_hold"), t_brake=g("t_brake"))
        self.gains = GoToGoalGains(k_v=g("k_v"), k_th=g("k_th"), v_max=g("v_max"),
                                   w_max=g("w_max"), d_stop=g("d_stop"), v_stop=g("v_stop"))
        self.M_known = known_effective_mass(g("tare_includes_wheels"))
        self.ctrl = WheelTorqueController(M_eff=self.M_known + 5.0, kp_v=g("kp_v"), ki_v=g("ki_v"),
                                          kp_w=g("kp_w"), ki_w=g("ki_w"), a_max=g("a_max"),
                                          tau_max=g("tau_max"))
        self.mass_threshold = g("mass_threshold")
        self.goal_override = (g("goal_override_x"), g("goal_override_y"))

        self.state_vec = None
        self.m_hat = None
        self.calib = None
        self.phase = "wait_state"
        self.t_phase = None
        self.goal, self.zone = None, None
        self.t_done = None

        self.pub_cmd = self.create_publisher(Float64MultiArray, U.TOPIC_EFFORT_CMD, 10)
        self.pub_phase = self.create_publisher(String, U.TOPIC_PHASE, U.RELIABLE_QOS)
        self.pub_goal = self.create_publisher(PointStamped, U.TOPIC_GOAL, U.RELIABLE_QOS)
        self.create_subscription(Odometry, U.TOPIC_STATE, self.cb_state, 10)
        self.create_subscription(Float64, U.TOPIC_MASS, self.cb_mass, U.RELIABLE_QOS)
        self.create_subscription(String, U.TOPIC_CALIB, self.cb_calib, U.RELIABLE_QOS)
        self.timer = self.create_timer(self.dt, self.step)
        self.create_timer(0.5, lambda: self.pub_phase.publish(String(data=self.phase)))
        self.get_logger().info(f"controller ready; wheel order {self.order}")

    # ------------------------------------------------------------ callbacks
    def cb_state(self, msg):
        q = msg.pose.pose.orientation
        self.state_vec = np.array([msg.pose.pose.position.x, msg.pose.pose.position.y,
                                   U.quat_to_yaw(q), msg.twist.twist.linear.x,
                                   msg.twist.twist.angular.z])

    def cb_mass(self, msg):
        self.m_hat = float(msg.data)

    def cb_calib(self, msg):
        try:
            self.calib = json.loads(msg.data)
        except Exception:  # noqa: BLE001
            pass

    # ---------------------------------------------------------------- utils
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def set_phase(self, p):
        self.get_logger().info(f"phase -> {p}")
        self.phase = p
        self.t_phase = self.now()
        self.pub_phase.publish(String(data=p))

    def send(self, tau_left, tau_right):
        tau = []
        for name in self.order:
            n = name.lower()
            tau.append(float(tau_right if "right" in n else tau_left))
        self.pub_cmd.publish(Float64MultiArray(data=tau))

    # ----------------------------------------------------------------- loop
    def step(self):
        t = self.now()
        if self.phase == "wait_state":
            self.send(0.0, 0.0)
            if self.state_vec is not None:
                self.t_cal = t
                self.set_phase("static")
            return

        if self.phase in ("static", "dynamic"):
            tau, sub = excitation_profile(t - self.t_cal, **self.exc)
            if sub == "done":
                self.send(0.0, 0.0)
                self.set_phase("decide")
                return
            if sub != self.phase:
                self.set_phase(sub)
            self.send(tau, tau)
            return

        if self.phase == "decide":
            self.send(0.0, 0.0)
            waited = t - self.t_phase
            if self.m_hat is not None or waited > self.get_parameter("mass_timeout").value:
                m = self.m_hat if self.m_hat is not None else 5.1
                if self.m_hat is None:
                    self.get_logger().warn("no mass estimate received -> defaulting to RED")
                self.zone, self.goal = decide_zone(m, self.mass_threshold)
                if all(np.isfinite(self.goal_override)):
                    self.goal = np.array(self.goal_override)
                    self.zone = "override"
                M_eff, c, f0 = self.M_known + max(m, 0.0), 0.0, 0.0
                if self.calib and self.calib.get("selected") in self.calib:
                    sel = self.calib[self.calib["selected"]]
                    M_eff, c, f0 = sel["M_eff"], sel["c_visc"], sel["f0"]
                self.ctrl.set_mass(M_eff, c, f0)
                self.ctrl.reset()
                gm = PointStamped(); gm.header.frame_id = "world"
                gm.point.x, gm.point.y = float(self.goal[0]), float(self.goal[1])
                self.pub_goal.publish(gm)
                self.get_logger().info(f"m_hat={m:.3f} kg -> {self.zone.upper()} zone "
                                       f"{self.goal}, M_eff={M_eff:.2f} c={c:.2f} f0={f0:.2f}")
                self.set_phase("navigate")
            return

        if self.phase == "navigate":
            x, y, th, v, w = self.state_vec
            v_des, w_des, d, reached = go_to_goal(x, y, th, self.goal, self.gains)
            tL, tR = self.ctrl.compute(v_des, w_des, v, w, self.dt)
            self.send(tL, tR)
            if reached and abs(v) < self.gains.v_stop:
                self.get_logger().info(f"reached {self.zone} zone (d={d:.3f} m) -- stopping")
                self.t_done = t
                self.set_phase("done")
            return

        # done
        self.send(0.0, 0.0)


def main(args=None):
    rclpy.init(args=args)
    node = ControllerNode()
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
        try:
            node.send(0.0, 0.0)
        except Exception:  # noqa: BLE001
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
