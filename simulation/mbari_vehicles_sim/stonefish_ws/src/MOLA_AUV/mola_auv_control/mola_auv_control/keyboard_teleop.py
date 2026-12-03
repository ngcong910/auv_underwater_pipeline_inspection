#!/usr/bin/env python3
"""Terminal W/A/S/D keyboard teleop node for MOLA AUV on ROS 2 (Linux).

Controls:
  W/S: surge forward/back    A/D: yaw left/right     Q/E: sway left/right
  R/F: heave up/down         L: toggle spotlights    I/K: tilt light servos
  +/-: throttle 0.1..1.0     G: toggle depth hold    M: toggle MANUAL <-> AUTO
  X: emergency stop (0)      H: print help           Ctrl+C: safe exit (sends 0)
"""

from __future__ import annotations

import math
import select
import sys
import termios
import time
import tty

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float64, Float64MultiArray, String
from std_srvs.srv import SetBool

from mola_auv_control.thruster_allocation import ThrusterAllocator

HELP_TEXT = """
================ MOLA AUV KEYBOARD TELEOP (ROS 2) ================
  W / S : Surge forward / backward    A / D : Yaw left / right
  Q / E : Sway left / right           R / F : Ascend / Dive (NED)
  L     : Toggle spotlights ON/OFF    I / K : Tilt spotlights up/down
  + / - : Increase / decrease throttle (10% .. 100%)
  G     : Toggle Depth Hold           M     : Toggle MANUAL <-> AUTO
  X     : Emergency stop (all 0)      H     : Print this help
  Ctrl+C: Safe exit (zeros all 8 thrusters)
==================================================================
"""


def quat_to_euler_zyx(qx: float, qy: float, qz: float, qw: float) -> tuple[float, float, float]:
    """Convert quaternion to (roll, pitch, yaw) radians."""
    sinr = 2.0 * (qw * qx + qy * qz)
    cosr = 1.0 - 2.0 * (qx * qx + qy * qy)
    roll = math.atan2(sinr, cosr)
    sinp = max(-1.0, min(1.0, 2.0 * (qw * qy - qz * qx)))
    pitch = math.asin(sinp)
    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    yaw = math.atan2(siny, cosy)
    return roll, pitch, yaw


class MolaKeyboardTeleop(Node):
    """20 Hz raw-keyboard teleop with 0.3 s axis watchdog, depth hold, and light control."""

    def __init__(self) -> None:
        super().__init__("mola_auv_keyboard_teleop")
        self.allocator = ThrusterAllocator()

        self.thr_pub = self.create_publisher(Float64MultiArray, "/mola_auv/controller/thruster_setpoints_sim", 10)
        self.mode_pub = self.create_publisher(String, "/mola_auv/mode", 10)
        self.servo_l_pub = self.create_publisher(Float64, "/mola_auv/servo/lightL", 10)
        self.servo_r_pub = self.create_publisher(Float64, "/mola_auv/servo/lightR", 10)
        self.light_l_cli = self.create_client(SetBool, "/mola_auv/lights/left")
        self.light_r_cli = self.create_client(SetBool, "/mola_auv/lights/right")

        self.create_subscription(Odometry, "/mola_auv/navigator/odometry", self._on_odom, 10)
        self.create_subscription(Float64, "/mola_auv/navigator/altitude", self._on_alt, 10)

        self.throttle = 0.55
        self.depth_hold = True
        self.lights_on = True
        self.light_tilt = 0.0
        self.mode = "MANUAL"
        self.stopped = False

        self.depth = 0.0
        self.vz = 0.0
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw_deg = 0.0
        self.altitude = 0.0
        self.hold_depth: float | None = None

        self.axis_val = {"surge": 0.0, "sway": 0.0, "heave": 0.0, "yaw": 0.0}
        self.axis_ts = {k: 0.0 for k in self.axis_val}
        self.watchdog_s = 0.30

        self.create_timer(0.05, self._on_tick)  # 20 Hz
        print(HELP_TEXT, flush=True)

    def _on_odom(self, msg: Odometry) -> None:
        self.depth = float(msg.pose.pose.position.z)
        self.vz = float(msg.twist.twist.linear.z)
        q = msg.pose.pose.orientation
        r, p, y = quat_to_euler_zyx(q.x, q.y, q.z, q.w)
        self.roll, self.pitch, self.yaw_deg = r, p, math.degrees(y)
        if self.hold_depth is None:
            self.hold_depth = self.depth

    def _on_alt(self, msg: Float64) -> None:
        self.altitude = float(msg.data)

    def _set_lights(self, on: bool) -> None:
        self.lights_on = on
        req = SetBool.Request()
        req.data = on
        if self.light_l_cli.service_is_ready():
            self.light_l_cli.call_async(req)
        if self.light_r_cli.service_is_ready():
            self.light_r_cli.call_async(req)

    def _publish_zero(self) -> None:
        msg = Float64MultiArray()
        msg.data = [0.0] * 8
        self.thr_pub.publish(msg)

    def handle_key(self, ch: str) -> None:
        """Process a single raw key press."""
        now = time.monotonic()
        k = ch.lower()
        if k == "w":
            self.axis_val["surge"], self.axis_ts["surge"], self.stopped = 1.0, now, False
        elif k == "s":
            self.axis_val["surge"], self.axis_ts["surge"], self.stopped = -1.0, now, False
        elif k == "d":
            self.axis_val["yaw"], self.axis_ts["yaw"], self.stopped = 1.0, now, False
        elif k == "a":
            self.axis_val["yaw"], self.axis_ts["yaw"], self.stopped = -1.0, now, False
        elif k == "e":
            self.axis_val["sway"], self.axis_ts["sway"], self.stopped = 1.0, now, False
        elif k == "q":
            self.axis_val["sway"], self.axis_ts["sway"], self.stopped = -1.0, now, False
        elif k == "f":
            self.axis_val["heave"], self.axis_ts["heave"], self.stopped = 1.0, now, False
        elif k == "r":
            self.axis_val["heave"], self.axis_ts["heave"], self.stopped = -1.0, now, False
        elif k == "l":
            self._set_lights(not self.lights_on)
        elif k in ("i", "k"):
            self.light_tilt = max(0.0, min(math.pi * 0.5, self.light_tilt + (0.08 if k == "i" else -0.08)))
            self.servo_l_pub.publish(Float64(data=self.light_tilt))
            self.servo_r_pub.publish(Float64(data=-self.light_tilt))
        elif ch in ("+", "="):
            self.throttle = min(1.0, round(self.throttle + 0.1, 2))
        elif ch in ("-", "_"):
            self.throttle = max(0.1, round(self.throttle - 0.1, 2))
        elif k == "g":
            self.depth_hold = not self.depth_hold
            self.hold_depth = self.depth
        elif k == "m":
            self.mode = "AUTO" if self.mode == "MANUAL" else "MANUAL"
            self.mode_pub.publish(String(data=self.mode))
            if self.mode == "AUTO":
                self._set_lights(True)
        elif k == "x":
            self.stopped = not self.stopped
            if self.stopped:
                self._publish_zero()
        elif k == "h":
            print("\r" + HELP_TEXT, flush=True)

    def _on_tick(self) -> None:
        now = time.monotonic()
        for ax in self.axis_val:
            if now - self.axis_ts[ax] > self.watchdog_s:
                self.axis_val[ax] = 0.0

        self.mode_pub.publish(String(data=self.mode))
        status = (
            f"\r[{self.mode:6s}] Thr={int(self.throttle * 100):3d}% | Depth={self.depth:5.2f}m | "
            f"Alt={self.altitude:4.2f}m | Hdg={self.yaw_deg:+6.1f}deg | "
            f"Lights={'ON ' if self.lights_on else 'OFF'} | Hold={'ON ' if self.depth_hold else 'OFF'}"
            f"{' | E-STOP' if self.stopped else '         '}"
        )
        sys.stdout.write(status)
        sys.stdout.flush()

        if self.mode != "MANUAL":
            return
        if self.stopped:
            self._publish_zero()
            return

        heave = self.axis_val["heave"] * self.throttle
        if self.depth_hold and self.hold_depth is not None:
            if abs(self.axis_val["heave"]) > 0.01:
                self.hold_depth = self.depth
            else:
                heave = float(np.clip(1.6 * (self.hold_depth - self.depth) - 1.0 * self.vz, -0.7, 0.7))

        roll_cmd = float(np.clip(-2.0 * self.roll, -0.8, 0.8))
        pitch_cmd = float(np.clip(-2.0 * self.pitch, -0.8, 0.8))
        cmd6 = np.array([
            self.axis_val["surge"] * self.throttle,
            self.axis_val["sway"] * self.throttle,
            heave,
            roll_cmd,
            pitch_cmd,
            self.axis_val["yaw"] * self.throttle,
        ])
        u = self.allocator.solve(cmd6)
        self.thr_pub.publish(Float64MultiArray(data=u.tolist()))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MolaKeyboardTeleop()
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            rlist, _, _ = select.select([sys.stdin], [], [], 0.01)
            if rlist:
                ch = sys.stdin.read(1)
                if ch == "\x03":  # Ctrl+C
                    break
                node.handle_key(ch)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        node._publish_zero()
        print("\nSafe exit: all 8 thrusters zeroed.", flush=True)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
