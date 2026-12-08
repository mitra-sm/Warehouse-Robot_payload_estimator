#!/usr/bin/env python3
"""
Payload indicator: shows the payload-mass estimation progress in the simulation.

Publishes /payload/status (std_msgs/String, JSON) at 5 Hz. The bridge forwards
it to Gazebo, where two things read it:
  * HeadlightIndicator (system plugin on the robot) sets the headlight colour
    from "light" / "blink";
  * PayloadPanel (GUI panel) shows mass, zone, phase and the headlight legend.

Headlight colour by stage:
  waiting for mission     white
  static   (beacon noise) blue
  dynamic  (excitation)   blinking; depends on `live_mode`:
             "progress"   (default) fades blue -> yellow as the excitation
                          completes (`excitation_time` s)
             "estimate"   colour of the live recursive estimate,
                          green (light) -> yellow (= threshold) -> red (heavy),
                          after `settle_time` s. NOTE: during ramp + hold the
                          mass is barely separable from friction, so this live
                          value can sit on the wrong side of the threshold
                          (3.5 kg payload read ~7.6 kg) until the brake phase.
  decide   (batch fit)    yellow, blinking
  final estimate          solid green (m <= threshold) or red (m > threshold)

Safeguards:
  * A final mass is only accepted once the current mission has reached the
    `dynamic` phase, so a mass republished by an old, still-running pipeline
    cannot colour the lights before the mission starts.
  * Every 2 s the node counts publishers on /mission/phase,
    /wheel_effort_controller/commands and /estimation/payload_mass. More than
    one means two pipelines are running on this ROS domain. Then the robot
    barely moves and the estimator ends in rls_fallback. This is logged as
    an error and shown as a warning in the GUI panel.

Inputs (from the estimation nodes):
  /estimation/payload_mass      Float64  final batch estimate
  /estimation/payload_mass_rls  Float64  live recursive estimate
  /estimation/calibration       String   JSON with std / selected estimator
  /mission/phase                String
"""
import json
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from std_msgs.msg import Float64, String

RELIABLE = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                      history=HistoryPolicy.KEEP_LAST)

WHITE = (0.9, 0.9, 0.9)
BLUE = (0.1, 0.4, 1.0)
GREEN = (0.1, 0.85, 0.1)
YELLOW = (1.0, 0.8, 0.0)
RED = (0.95, 0.1, 0.1)


def lerp(a, b, s):
    return tuple(x + (y - x) * s for x, y in zip(a, b))


def mass_colour(m, threshold, band):
    """green below threshold-band, yellow at the threshold, red above threshold+band."""
    s = min(max((m - (threshold - band)) / (2.0 * band), 0.0), 1.0)
    return lerp(GREEN, YELLOW, 2 * s) if s < 0.5 else lerp(YELLOW, RED, 2 * s - 1)


class PayloadIndicator(Node):
    def __init__(self):
        super().__init__('payload_indicator')
        self.declare_parameter('mass_threshold', 5.0)
        self.declare_parameter('colour_band', 1.5)   # kg either side of the threshold
        self.declare_parameter('status_topic', '/payload/status')
        self.declare_parameter('rate', 5.0)
        # The recursive estimate swings wildly (e.g. -36 .. +11 kg) for the
        # first ~2 s of excitation; ignore it until then.
        self.declare_parameter('settle_time', 2.0)
        self.declare_parameter('live_mode', 'progress')     # progress | estimate
        # t_ramp + t_hold + t_brake of the controller's excitation profile
        self.declare_parameter('excitation_time', 5.2)
        self.declare_parameter('plausible_max', 20.0)

        self.threshold = float(self.get_parameter('mass_threshold').value)
        self.band = float(self.get_parameter('colour_band').value)
        self.settle = float(self.get_parameter('settle_time').value)
        self.m_max = float(self.get_parameter('plausible_max').value)
        self.t_dynamic = None
        self.live_mode = self.get_parameter('live_mode').value
        self.t_exc = float(self.get_parameter('excitation_time').value)

        self.phase = '-'
        self.rls = None
        self.mass = None
        self.calib = {}
        self.last_text = None
        self.seen_dynamic = False
        self.warning = ''

        self.pub = self.create_publisher(String, self.get_parameter('status_topic').value, 10)
        self.create_subscription(Float64, '/estimation/payload_mass', self.cb_mass, RELIABLE)
        self.create_subscription(Float64, '/estimation/payload_mass_rls', self.cb_rls, 10)
        self.create_subscription(String, '/estimation/calibration', self.cb_calib, RELIABLE)
        self.create_subscription(String, '/mission/phase', self.cb_phase, RELIABLE)
        # Wall-clock timer, so the status keeps flowing even if /clock pauses.
        self.timer = self.create_timer(1.0 / float(self.get_parameter('rate').value),
                                       self.publish_status,
                                       clock=rclpy.clock.Clock())
        self.create_timer(2.0, self.check_duplicates, clock=rclpy.clock.Clock())
        self.get_logger().info(f'payload indicator ready (threshold {self.threshold} kg)')

    # ------------------------------------------------------------ callbacks
    def cb_mass(self, msg):
        # ignore masses that do not belong to the current mission
        if self.seen_dynamic and math.isfinite(msg.data):
            self.mass = float(msg.data)

    def cb_rls(self, msg):
        if math.isfinite(msg.data):
            self.rls = float(msg.data)

    def cb_calib(self, msg):
        try:
            self.calib = json.loads(msg.data)
        except ValueError:
            pass

    def cb_phase(self, msg):
        new = msg.data
        if new == 'static' and self.phase not in ('static', '-'):
            # a new mission: forget the previous result
            self.mass, self.rls, self.seen_dynamic, self.t_dynamic = None, None, False, None
        if new == 'dynamic' and self.phase != 'dynamic':
            self.t_dynamic = self.get_clock().now()
            self.seen_dynamic = True
        self.phase = new

    def check_duplicates(self):
        dup = []
        for topic in ('/mission/phase', '/wheel_effort_controller/commands',
                      '/estimation/payload_mass', '/imu/data', '/clock'):
            n = self.count_publishers(topic)
            if n > 1:
                dup.append(f'{topic} x{n}')
        if dup:
            self.warning = ('Two estimation pipelines or two simulations are running on this '
                            'ROS domain (' + ', '.join(dup) + '). Stop the stale one.')
            self.get_logger().error(self.warning + ' The robot will barely move and the '
                                    'estimate will be wrong. List leftovers with '
                                    '`pgrep -af estimation_group_6_project`.',
                                    throttle_duration_sec=10.0)
        else:
            self.warning = ''

    # -------------------------------------------------------------- output
    def headlight(self):
        """Returns (rgb, blink, legend text) for the current estimation stage."""
        if self.mass is not None:
            zone = 'red' if self.mass > self.threshold else 'green'
            return (RED if zone == 'red' else GREEN), False, f'final: {zone.upper()} zone'
        if self.phase == 'static':
            return BLUE, False, 'measuring beacon noise'
        if self.phase == 'dynamic':
            t = 0.0 if self.t_dynamic is None else \
                (self.get_clock().now() - self.t_dynamic).nanoseconds * 1e-9
            live = '' if self.rls is None else f' (live {self.rls:.2f} kg)'
            if self.live_mode != 'estimate':
                frac = min(max(t / self.t_exc, 0.0), 1.0)
                return lerp(BLUE, YELLOW, frac), True, f'estimating {100 * frac:3.0f} %{live}'
            if self.rls is None or t < self.settle or not 0.0 <= self.rls <= self.m_max:
                return YELLOW, True, 'estimating: settling...'
            return (mass_colour(self.rls, self.threshold, self.band), True,
                    f'estimating: live {self.rls:.2f} kg')
        if self.phase == 'decide':
            return YELLOW, True, 'computing final estimate'
        return WHITE, False, 'waiting for mission'

    def publish_status(self):
        rgb, blink, text = self.headlight()
        st = {'phase': self.phase, 'final': self.mass is not None,
              'threshold': self.threshold, 'rls': self.rls,
              'light': [round(c, 3) for c in rgb], 'blink': blink, 'light_text': text,
              'warning': self.warning}
        if self.mass is not None:
            sel = self.calib.get('selected', '')
            entry = self.calib.get(sel)
            st.update(mass=self.mass,
                      zone='red' if self.mass > self.threshold else 'green',
                      estimator=sel,
                      std=entry.get('std') if isinstance(entry, dict) else None)
        self.pub.publish(String(data=json.dumps(st)))
        if text.split()[0] != (self.last_text or '-').split()[0]:
            self.get_logger().info(f'headlights: {text}')
        self.last_text = text


def main(args=None):
    rclpy.init(args=args)
    node = PayloadIndicator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except RuntimeError as e:
        if "Unable to convert" not in str(e):   # rclpy shutdown race on SIGINT
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
