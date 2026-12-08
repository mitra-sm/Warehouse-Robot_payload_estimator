#!/usr/bin/env python3
"""
Phase 1 node -- calibration & payload-mass identification.

Listens to the mission phase published by the controller:
    "static"   : robot at rest  -> collect beacon ranges and IMU samples
                 -> sigma_d (MLE + MAD), common range bias, gyro/accel bias
    "dynamic"  : open-loop torque excitation -> collect (F, a_imu, v_hat)
                 and run the recursive (RLS) estimator online
    "decide"   : run the batch estimators, publish m_hat + a JSON summary

Publishes
    /estimation/payload_mass_rls   Float64  (streaming, during "dynamic")
    /estimation/payload_mass       Float64  (final, once)
    /estimation/calibration        String   (JSON with all estimates,
                                             variances and CRLBs)
Never touches the ground-truth topic.
"""
import signal
import json
import os
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float64, Float64MultiArray, String
from nav_msgs.msg import Odometry

from .core.models import known_effective_mass, wheel_force_from_torques, SIGMA_ACC
from .core.param_est import (estimate_range_sigma, estimate_mass_ols_imu,
                             estimate_mass_gls_encoder, RecursiveMassEstimator,
                             align_force_to_samples, estimate_imu_bias,
                             estimate_range_bias, bayes_mass_uniform)
from .core.trilateration import trilaterate
from .core.models import R_W, Z_BASE
from . import ros_utils as U


class ParameterEstimatorNode(Node):
    def __init__(self):
        super().__init__("parameter_estimator")
        self.declare_parameter("tare_includes_wheels", False)
        self.declare_parameter("known_mass_offset", 0.0)   # extra calibration offset [kg]
        self.declare_parameter("range_msg_type", U.DEFAULT_RANGE_TYPE)
        # "joint_states": effort reported by ign_ros2_control (what the sim applies);
        # "command": our own torque command (in Gazebo biased m_hat by ~ +1 kg)
        self.declare_parameter("force_source", "joint_states")
        self.declare_parameter("sigma_acc", SIGMA_ACC)
        self.declare_parameter("sigma_enc_rad_s", 0.02)
        self.declare_parameter("imu_dt", 0.01)
        # which estimate drives the zone decision:
        #   ols_imu | rls_imu | gls_enc     (likelihood only)
        #   map_imu | mmse_imu              (Bayes with the prior m ~ U(bayes_prior), OLS likelihood)
        self.declare_parameter("batch_estimator", "ols_imu")
        self.declare_parameter("bayes_prior", [2.0, 8.0])    # problem statement: U(2, 8) kg
        # Batch fit: drop IMU samples within step_guard [s] of a force step larger
        # than step_jump [N] (the force source is slower than the IMU, so samples
        # next to a step pair the wrong force with the acceleration).
        self.declare_parameter("step_guard", 0.05)
        self.declare_parameter("z_base", Z_BASE)       # base-frame height for the range model
        self.declare_parameter("step_jump", 2.0)
        # Fit diagnostics: the regression residual should be ~ the IMU noise. A
        # much larger residual means the force/acceleration model did not hold
        # (robot obstructed or pushing a wall, wheel slip, a second pipeline
        # fighting over the torques) and the mass is not to be trusted.
        self.declare_parameter("resid_ratio_warn", 3.0)
        self.declare_parameter("mass_prior_min", 0.0)     # [kg] plausible range
        self.declare_parameter("mass_prior_max", 12.0)
        # raw calibration data (t, F, a, v, v_enc, static ranges) saved at the end
        self.declare_parameter("data_file", "/tmp/calibration_data.npz")
        # Wheel slip: when the brake torque comes on the wheels lock up for
        # ~0.3 s (encoder speed 0.9 -> 0.15 m/s while the body still moves at
        # 1.2 m/s). There the ground force is not tau/r and the encoder speed
        # is not the body speed, so samples with |v_enc - v_hat| above this
        # [m/s] are left out of all three mass fits.
        self.declare_parameter("slip_threshold", 0.15)
        # IMU samples with |a| above this [m/s^2] are contact jolts (wheel
        # lock-up), not the rigid-body response to F: dropped from the fits
        self.declare_parameter("acc_max", 4.0)

        self.M_known = (known_effective_mass(self.get_parameter("tare_includes_wheels").value)
                        + self.get_parameter("known_mass_offset").value)
        self.sigma_acc = self.get_parameter("sigma_acc").value
        self.force_source = self.get_parameter("force_source").value
        self.get_logger().info(f"M_known (robot without payload) = {self.M_known:.3f} kg")

        self.phase = "idle"
        self.static_ranges = [[] for _ in range(4)]
        self.static_imu = {"gz": [], "ax": [], "q": []}
        self.imu_bias = None            # set when the static window ends
        self.acc_bias = 0.0
        self.last_imu_stamp = None
        self.F_cmd = 0.0
        self.F_js = 0.0
        self.v_hat = 0.0
        self.v_enc = 0.0
        self.v_enc_valid = False
        self.data = {"t": [], "F": [], "a": [], "v": [], "v_enc": []}
        # timestamped force samples (by source stamp) for the batch alignment
        self.force_log = {"t": [], "F": []}
        self.rls_idx = 0          # next self.data sample to feed to the RLS
        self.rls = RecursiveMassEstimator(M_known=self.M_known, sigma_a=self.sigma_acc)
        self.done = False
        self.left_idx = self.right_idx = None

        # publishers
        self.pub_mass = self.create_publisher(Float64, U.TOPIC_MASS, U.RELIABLE_QOS)
        self.pub_mass_rls = self.create_publisher(Float64, U.TOPIC_MASS_RLS, 10)
        self.pub_calib = self.create_publisher(String, U.TOPIC_CALIB, U.RELIABLE_QOS)

        # subscriptions
        RangeMsg, self.range_get, _ = U.range_msg_class(self.get_parameter("range_msg_type").value)
        for i, topic in enumerate(U.TOPIC_RANGES):
            self.create_subscription(RangeMsg, topic,
                                     lambda m, i=i: self.cb_range(i, m), U.SENSOR_QOS)
        self.create_subscription(Imu, U.TOPIC_IMU, self.cb_imu, U.SENSOR_QOS)
        self.create_subscription(JointState, U.TOPIC_JOINTS, self.cb_joints, U.SENSOR_QOS)
        self.create_subscription(Float64MultiArray, U.TOPIC_EFFORT_CMD, self.cb_cmd, 10)
        self.create_subscription(Odometry, U.TOPIC_STATE, self.cb_state, 10)
        self.create_subscription(String, U.TOPIC_PHASE, self.cb_phase, U.RELIABLE_QOS)

    # ------------------------------------------------------------ callbacks
    def cb_phase(self, msg):
        new = msg.data
        if new != self.phase:
            self.get_logger().info(f"phase: {self.phase} -> {new}")
            if new == "dynamic" and self.imu_bias is None:
                self.finish_static()
            if new == "decide" and not self.done:
                self.finish()
        self.phase = new

    def cb_range(self, i, msg):
        r = self.range_get(msg)
        if self.phase == "static" and np.isfinite(r):
            self.static_ranges[i].append(r)

    def cb_cmd(self, msg):
        self.F_cmd = wheel_force_from_torques(np.asarray(msg.data, float))
        if (self.force_source != "joint_states" and self.recording()
                and self.last_imu_stamp is not None):
            # commands carry no stamp: tag them with the latest IMU stamp so the
            # alignment stays in the simulation-time domain of the IMU data
            self.force_log["t"].append(self.last_imu_stamp)
            self.force_log["F"].append(self.F_cmd)

    def recording(self):
        return self.phase in ("static", "dynamic") and not self.done

    def cb_joints(self, msg):
        if self.left_idx is None:
            self.left_idx, self.right_idx = U.classify_wheels(list(msg.name))
            self.get_logger().info(f"joint_states names={list(msg.name)} "
                                   f"left={self.left_idx} right={self.right_idx}")
        if len(msg.effort) == len(msg.name) and len(msg.effort) > 0:
            self.F_js = float(np.sum(msg.effort)) / R_W
            if self.force_source == "joint_states" and self.recording():
                self.force_log["t"].append(U.stamp_to_sec(msg.header.stamp))
                self.force_log["F"].append(self.F_js)
                if self.phase == "dynamic":
                    self.flush_rls()
        if len(msg.velocity) == len(msg.name) and len(msg.velocity) > 0:
            vel = np.asarray(msg.velocity)
            wl = vel[self.left_idx].mean()
            wr = vel[self.right_idx].mean()
            self.v_enc = R_W * (wl + wr) / 2.0
            self.v_enc_valid = True

    def cb_state(self, msg):
        self.v_hat = float(msg.twist.twist.linear.x)

    def cb_imu(self, msg):
        self.last_imu_stamp = U.stamp_to_sec(msg.header.stamp)
        if self.phase == "static" and not self.done:
            q = msg.orientation
            self.static_imu["gz"].append(float(msg.angular_velocity.z))
            self.static_imu["ax"].append(float(msg.linear_acceleration.x))
            self.static_imu["q"].append([q.x, q.y, q.z, q.w])
            return
        if self.phase != "dynamic" or self.done:
            return
        a = float(msg.linear_acceleration.x) - self.acc_bias
        F = self.F_js if self.force_source == "joint_states" else self.F_cmd
        v = self.v_hat
        t = U.stamp_to_sec(msg.header.stamp)
        self.data["t"].append(t); self.data["F"].append(F); self.data["a"].append(a)
        self.data["v"].append(v)
        self.data["v_enc"].append(self.v_enc if self.v_enc_valid else np.nan)
        self.flush_rls()

    def flush_rls(self, final=False):
        """
        Recursive estimator, fed with the same aligned and step-masked data as
        the batch fit. A sample is processed once the force log extends
        `step_guard` past it (~50 ms delay), so its force can be taken by stamp
        and samples next to a force step can be skipped. RLS and OLS then
        use the same information and converge to the same estimate.
        """
        if not self.force_log["t"]:
            return
        guard = self.get_parameter("step_guard").value
        jump = self.get_parameter("step_jump").value
        t_force = self.force_log["t"][-1]
        while self.rls_idx < len(self.data["t"]):
            i = self.rls_idx
            t = self.data["t"][i]
            if not final and t > t_force - guard:
                break
            # only the recent part of the log matters for one sample
            k0 = max(0, len(self.force_log["t"]) - 200)
            F, keep = align_force_to_samples([t], self.force_log["t"][k0:],
                                             self.force_log["F"][k0:], guard, jump)
            self.rls_idx += 1
            ve_i = self.data["v_enc"][i]
            slipping = ((np.isfinite(ve_i) and abs(ve_i - self.data["v"][i])
                         > self.get_parameter("slip_threshold").value)
                        or abs(self.data["a"][i]) > self.get_parameter("acc_max").value)
            if keep[0] and not slipping:
                self.rls.update(float(F[0]), self.data["v"][i], self.data["a"][i])
                if self.rls.n % 10 == 0:
                    self.pub_mass_rls.publish(Float64(data=float(self.rls.m_hat)))

    # --------------------------------------------------------------- finish
    def finish_static(self):
        """End of the static window: IMU biases (used from now on)."""
        b = estimate_imu_bias(self.static_imu["gz"], self.static_imu["ax"],
                              self.static_imu["q"])
        self.imu_bias = b
        # only correct what is distinguishable from noise (> 3 standard errors)
        self.acc_bias = b.acc_x if abs(b.acc_x) > 3.0 * b.acc_x_std else 0.0
        self.get_logger().info(
            f"IMU bias (n={b.n_samples}): gyro_z = {b.gyro_z:+.2e} +- {b.gyro_z_std:.1e} rad/s, "
            f"acc_x = {b.acc_x:+.2e} +- {b.acc_x_std:.1e} m/s^2")

    def finish(self):
        self.flush_rls(final=True)
        self.done = True
        if self.imu_bias is None:
            self.finish_static()
        rn = estimate_range_sigma(self.static_ranges)
        means = [np.mean(r) if len(r) else np.nan for r in self.static_ranges]
        counts = [len(r) for r in self.static_ranges]
        zb = self.get_parameter("z_base").value
        x0 = trilaterate(means, z_base=zb) if np.all(np.isfinite(means)) else None
        rb = estimate_range_bias(means, counts, rn.sigma_mle, z_base=zb, x0=x0)
        self.get_logger().info(
            f"range bias b = {rb.bias:+.4f} +- {rb.bias_std:.4f} m "
            f"({'significant' if rb.significant else 'not significant'}) at "
            f"({rb.x:.2f}, {rb.y:.2f})")
        F = np.asarray(self.data["F"]); a = np.asarray(self.data["a"])
        v = np.asarray(self.data["v"]); ve = np.asarray(self.data["v_enc"])
        t_imu = np.asarray(self.data["t"])
        keep = np.ones(F.size, bool)
        slip = np.isfinite(ve) & (np.abs(ve - v) > self.get_parameter("slip_threshold").value)
        slip |= np.abs(a) > self.get_parameter("acc_max").value
        if slip.any():
            self.get_logger().info(f"{int(slip.sum())}/{slip.size} samples with wheel slip "
                                   f"(|v_enc - v_hat| > {self.get_parameter('slip_threshold').value} m/s) "
                                   f"or IMU jolts (|a| > {self.get_parameter('acc_max').value} m/s^2) excluded")
        good = np.isfinite(ve) & ~slip          # usable for the encoder estimator
        if len(self.force_log["t"]) > 10 and F.size > 0:
            F, keep = align_force_to_samples(
                t_imu, self.force_log["t"], self.force_log["F"],
                guard=self.get_parameter("step_guard").value,
                jump=self.get_parameter("step_jump").value)
            self.get_logger().info(
                f"force aligned by stamp ({self.force_source}); "
                f"{int((~keep).sum())}/{keep.size} samples near force steps excluded")
        keep &= ~slip
        out = {"sigma_d": {"mle": rn.sigma_mle, "mad": rn.sigma_mad,
                           "var_mle": rn.var_sigma_mle, "var_mad": rn.var_sigma_mad,
                           "crlb_var": rn.crlb_sigma, "n": rn.n_samples,
                           "per_beacon": rn.per_beacon_sigma},
               "M_known": self.M_known, "n_dynamic": int(F.size),
               "n_slip": int(slip.sum()), "n_near_step": int((~keep & ~slip).sum()),
               "force_source": self.force_source,
               "imu_bias": {"gyro_z": self.imu_bias.gyro_z,
                            "gyro_z_std": self.imu_bias.gyro_z_std,
                            "acc_x": self.imu_bias.acc_x,
                            "acc_x_std": self.imu_bias.acc_x_std,
                            "n": self.imu_bias.n_samples},
               "range_bias": {"b": rb.bias, "std": rb.bias_std,
                              "significant": rb.significant,
                              "x_static": rb.x, "y_static": rb.y}}
        res = {}
        if F.size > 30:
            r1 = estimate_mass_ols_imu(F[keep], a[keep], v[keep], self.sigma_acc,
                                       self.M_known)
            r2 = self.rls.as_result()
            res["ols_imu"], res["rls_imu"] = r1, r2
            if good.sum() > 30:
                dt = float(np.median(np.diff(t_imu))) or self.get_parameter("imu_dt").value
                sig_v = R_W * self.get_parameter("sigma_enc_rad_s").value / np.sqrt(2)
                r3 = estimate_mass_gls_encoder(F, ve, dt, sig_v, self.M_known, valid=good)
                if np.isfinite(r3.m_hat):
                    res["gls_enc"] = r3
            for k, r in res.items():
                out[k] = {"m_hat": r.m_hat, "var": r.var_m, "std": float(np.sqrt(r.var_m)),
                          "crlb_var": r.crlb_m, "crlb_std": float(np.sqrt(r.crlb_m)),
                          "M_eff": r.M_eff, "c_visc": r.c_visc, "f0": r.f0,
                          "sigma_resid": float(r.sigma_resid), "n": r.n_samples}
                self.get_logger().info(
                    f"{k:8s}: m = {r.m_hat:6.3f} kg  std = {np.sqrt(r.var_m):.3f}  "
                    f"CRLB std = {np.sqrt(r.crlb_m):.3f}  (c={r.c_visc:.2f}, f0={r.f0:.2f})")
            # Bayesian estimates with the known prior, from the OLS likelihood
            prior = tuple(float(v) for v in self.get_parameter("bayes_prior").value)
            b = bayes_mass_uniform(r1, self.M_known, prior=prior)
            out["bayes"] = {"prior": list(prior), "m_ml": b.m_ml, "m_map": b.m_map,
                            "m_mmse": b.m_mmse, "std_post": b.std_post,
                            "ci95": list(b.ci95), "p_heavy": b.p_heavy}
            for k, mb in (("map_imu", b.m_map), ("mmse_imu", b.m_mmse)):
                out[k] = {**out["ols_imu"], "m_hat": mb, "var": b.std_post ** 2,
                          "std": b.std_post, "M_eff": self.M_known + mb,
                          "crlb_var": None, "crlb_std": None}
            self.get_logger().info(
                f"bayes   : prior U({prior[0]:g},{prior[1]:g})  MAP = {b.m_map:6.3f} kg  "
                f"MMSE = {b.m_mmse:6.3f} kg  post. std = {b.std_post:.3f}  "
                f"95% CI [{b.ci95[0]:.2f}, {b.ci95[1]:.2f}]  P(m>5) = {b.p_heavy:.3f}")
            choice = self.get_parameter("batch_estimator").value
            if choice in ("map_imu", "mmse_imu"):
                best = r1                          # the likelihood behind the Bayes estimate
                m_sel = out[choice]["m_hat"]
            else:
                choice = choice if choice in res else "ols_imu"
                best = res[choice]
                m_sel = best.m_hat
            out["selected"] = choice
            out["m_hat"] = m_sel
            out["zone"] = "red" if m_sel > 5.0 else "green"
            # fit diagnostics (see the parameter declarations)
            warn = []
            ratio = float(best.sigma_resid / self.sigma_acc) if np.isfinite(best.sigma_resid) \
                else float(r1.sigma_resid / self.sigma_acc)
            if ratio > self.get_parameter("resid_ratio_warn").value:
                warn.append(f"regression residual {ratio:.1f}x the IMU noise: the "
                            "force/acceleration model did not fit (robot obstructed or "
                            "pushing a wall? wheel slip? a second pipeline running?)")
            lo, hi = (self.get_parameter("mass_prior_min").value,
                      self.get_parameter("mass_prior_max").value)
            if not lo <= m_sel <= hi:
                warn.append(f"m_hat = {m_sel:.1f} kg is outside the plausible range "
                            f"[{lo:g}, {hi:g}] kg")
            out["fit_ok"] = not warn
            out["fit_warning"] = "; ".join(warn)
            for w in warn:
                self.get_logger().warn("mass estimate NOT trustworthy: " + w)
        else:
            self.get_logger().error("Too few dynamic samples -- check /imu/data and "
                                    "/wheel_effort_controller/commands are arriving")
            out["m_hat"] = float(self.rls.m_hat) if self.rls.n > 0 else 5.0
            out["selected"] = "rls_fallback"
            out["zone"] = "red" if out["m_hat"] > 5.0 else "green"
        self.get_logger().info(
            f"sigma_d: MLE={rn.sigma_mle:.4f}  MAD={rn.sigma_mad:.4f}  "
            f"CRLB std={np.sqrt(rn.crlb_sigma):.5f}  (n={rn.n_samples})")
        self.get_logger().info(f"==> payload m_hat = {out['m_hat']:.3f} kg  -> {out['zone'].upper()} zone")
        self.pub_calib.publish(String(data=json.dumps(out)))
        self.pub_mass.publish(Float64(data=float(out["m_hat"])))
        # re-publish a few times so late subscribers get it even without transient-local
        self.create_timer(0.5, lambda: (self.pub_mass.publish(Float64(data=float(out["m_hat"]))),
                                        self.pub_calib.publish(String(data=json.dumps(out)))))
        path = os.path.expanduser(self.get_parameter("data_file").value)
        try:
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            np.savez(path, **{k: np.asarray(v) for k, v in self.data.items()},
                     force_t=np.asarray(self.force_log["t"]), force_F=np.asarray(self.force_log["F"]),
                     static_ranges=np.array(self.static_ranges, dtype=object))
            self.get_logger().info(f"calibration data saved to {path}")
        except OSError as e:
            self.get_logger().warn(f"could not save the calibration data: {e}")


def main(args=None):
    rclpy.init(args=args)
    node = ParameterEstimatorNode()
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
