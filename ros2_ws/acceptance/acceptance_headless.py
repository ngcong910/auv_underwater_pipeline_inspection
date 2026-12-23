#!/usr/bin/env python3
"""End-to-end acceptance test of the simulator and the ROS 2 packages, without a GPU.

It starts the console simulator (`stonefish_simulator_nogpu`, sensor profile `physics_only`)
through the normal launch file and checks behaviour from the outside, only through ROS 2:

  T1 topics        names, types and single command input
  T2 rates         received message rates of every sensor
  T3 powered_off   no control node: rotors stay still, the vehicle rights itself and drifts up
  T4 pulses        each thruster alone, both directions: acceleration follows the B matrix
  T5 watchdog      the command stream stops: all rotors go to zero without a new command
  T6 axes          six body axes through control_node in TEST mode
  T7 estop         emergency stop forces zero output until it is reset
  T8 node_killed   control_node is killed while thrusting: rotors stop
  T9 current       a water current moves the powered-off vehicle
  T10 alive        the simulator still runs at the end
  T11 shutdown     Ctrl+C ends the simulator without a crash

Ground truth is read here because this is an evaluation tool.
Usage: python3 acceptance_headless.py --out results.json [--only T4,T5]
"""

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Vector3, WrenchStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import FluidPressure, Imu, Range
from std_msgs.msg import Bool, Float64MultiArray, String
from std_srvs.srv import Trigger
from stonefish_ros2.msg import DVL, ThrusterState
import yaml

SETPOINTS = '/auv/thrusters/setpoints'
LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)


def quat_to_matrix(q):
    """Return the rotation matrix body->world of a geometry_msgs quaternion."""
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def roll_pitch(rot):
    """Return roll and pitch in degrees from a body->world matrix (NED/FRD)."""
    return (math.degrees(math.atan2(rot[2, 1], rot[2, 2])),
            math.degrees(-math.asin(max(-1.0, min(1.0, rot[2, 0])))))


class Probe(Node):
    """Collects everything the simulator publishes."""

    def __init__(self):
        super().__init__('acceptance_probe')
        self.count = {}
        self.last = {}
        self.track = []
        self._sub(Imu, '/auv/sensors/imu')
        self._sub(FluidPressure, '/auv/sensors/pressure')
        self._sub(DVL, '/auv/sensors/dvl')
        self._sub(Range, '/auv/sensors/altitude')
        self._sub(ThrusterState, '/auv/thrusters/state')
        self.create_subscription(Odometry, '/auv/ground_truth/odometry', self._odom, 50)
        self.cmd = self.create_publisher(Float64MultiArray, SETPOINTS, 10)
        self.mode = self.create_publisher(String, '/auv/control/mode', LATCHED)
        self.estop = self.create_publisher(Bool, '/auv/safety/estop', LATCHED)
        self.wrench = self.create_publisher(WrenchStamped, '/auv/control/test_wrench', 10)
        self.current = self.create_publisher(Vector3, '/auv/environment/current_velocity', 10)

    def _sub(self, msg_type, topic):
        def callback(msg, name=topic):
            self.count[name] = self.count.get(name, 0) + 1
            self.last[name] = msg
        self.create_subscription(msg_type, topic, callback, 50)

    def _odom(self, msg):
        name = '/auv/ground_truth/odometry'
        self.count[name] = self.count.get(name, 0) + 1
        self.last[name] = msg
        p, v, w = msg.pose.pose.position, msg.twist.twist.linear, msg.twist.twist.angular
        rot = quat_to_matrix(msg.pose.pose.orientation)
        self.track.append((time.monotonic(), np.array([p.x, p.y, p.z]), rot,
                           np.array([v.x, v.y, v.z]), np.array([w.x, w.y, w.z])))

    def spin_for(self, seconds, every=None, rate=25.0):
        """Spin for a while; call `every()` at a fixed rate."""
        end = time.monotonic() + seconds
        nxt = time.monotonic()
        while time.monotonic() < end:
            if every is not None and time.monotonic() >= nxt:
                every()
                nxt += 1.0 / rate
            rclpy.spin_once(self, timeout_sec=0.005)

    def send(self, values):
        self.cmd.publish(Float64MultiArray(data=[float(v) for v in values]))

    def rotor(self):
        msg = self.last.get('/auv/thrusters/state')
        return None if msg is None else np.array(msg.rpm if hasattr(msg, 'rpm') else msg.setpoint)


def run(cmd, log):
    """Start a process group with its output in a file."""
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def stop(proc, sig=signal.SIGINT, wait=10.0):
    if proc is None or proc.poll() is not None:
        return
    os.killpg(proc.pid, sig)
    try:
        proc.wait(wait)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(5)


def mean_twist(track, t0, t1):
    sel = [r for r in track if t0 <= r[0] <= t1]
    if not sel:
        return None
    return np.mean([np.concatenate([r[3], r[4]]) for r in sel], axis=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--out', default='acceptance.json')
    ap.add_argument('--logs', default='/tmp/acceptance_logs')
    ap.add_argument('--scenario', default='development')
    ap.add_argument('--deployment', default='offset_mid_water')
    ap.add_argument('--thrusters', required=True, help='path of thrusters.yaml')
    ap.add_argument('--only', default='')
    args = ap.parse_args()
    only = {s for s in args.only.split(',') if s}
    os.makedirs(args.logs, exist_ok=True)
    results = []

    def record(name, ok, **data):
        results.append({'test': name, 'ok': bool(ok), **data})
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {json.dumps(data, default=str)[:900]}", flush=True)

    def wanted(name):
        return not only or name in only

    with open(args.thrusters, encoding='utf-8') as f:
        thr = yaml.safe_load(f)
    b_matrix = np.array(thr['allocation_matrix']['matrix'], float)
    if b_matrix.shape != (6, 8):
        raise SystemExit(f'{args.thrusters}: the allocation matrix must be 6 x 8')
    # The vehicle is slightly buoyant.  A small constant down-thrust, equal on the four vertical
    # thrusters, keeps it at its depth during the tests; it cancels in every "gain" below.
    model = thr['thruster_model']
    buoyancy = float(thr['net_buoyancy_n'])
    trim_u = math.sqrt(buoyancy / 4.0 / float(model['max_force_forward_n']))
    trim = [0.0] * 4 + [trim_u] * 4

    sim_log = open(os.path.join(args.logs, 'simulator.log'), 'w', encoding='utf-8')
    sim = run(['ros2', 'launch', 'auv_bringup', 'simulator.launch.py', 'headless:=true',
               f'scenario:={args.scenario}', f'deployment:={args.deployment}', 'current:=calm'], sim_log)
    control = None
    rclpy.init()
    probe = Probe()
    try:
        t_end = time.monotonic() + 60
        while time.monotonic() < t_end and len(probe.track) < 5:
            rclpy.spin_once(probe, timeout_sec=0.1)
            if sim.poll() is not None:
                break
        if len(probe.track) < 5:
            record('T0_start', False, reason='no ground truth odometry within 60 s',
                   simulator_exit=sim.poll())
            return finish(results, args.out)
        record('T0_start', True)
        t_start = probe.track[0][0]

        # T3 first: the vehicle is released tilted, nothing drives it
        if wanted('T3'):
            probe.spin_for(14.0)
            first, last = probe.track[0], probe.track[-1]
            rp0, rp1 = roll_pitch(first[2]), roll_pitch(last[2])
            rotor = probe.rotor()
            pubs = probe.count_publishers(SETPOINTS)
            still = rotor is None or float(np.max(np.abs(rotor))) < 1e-6
            rise = float(first[1][2] - last[1][2])
            record('T3_powered_off', still and max(map(abs, rp1)) < 3.0 and -0.05 < rise < 3.0,
                   start_roll_pitch_deg=[round(v, 2) for v in rp0],
                   end_roll_pitch_deg=[round(v, 2) for v in rp1], rise_m=round(rise, 3),
                   rotors_still=still, setpoint_publishers_besides_probe=pubs - 1)

        if wanted('T1'):
            expected = {
                '/auv/sensors/imu': 'sensor_msgs/msg/Imu',
                '/auv/sensors/pressure': 'sensor_msgs/msg/FluidPressure',
                '/auv/sensors/dvl': 'stonefish_ros2/msg/DVL',
                '/auv/sensors/altitude': 'sensor_msgs/msg/Range',
                '/auv/ground_truth/odometry': 'nav_msgs/msg/Odometry',
                '/auv/thrusters/state': 'stonefish_ros2/msg/ThrusterState',
                SETPOINTS: 'std_msgs/msg/Float64MultiArray'}
            seen = {n: t for n, t in probe.get_topic_names_and_types()}
            wrong = {n: seen.get(n) for n, t in expected.items() if seen.get(n) != [t]}
            stray = [n for n in seen if n.startswith('/mola')]
            subs = probe.count_subscribers(SETPOINTS)
            record('T1_topics', not wrong and not stray and subs == 1, wrong=wrong, stray=stray,
                   setpoint_subscribers=subs)

        if wanted('T2'):
            probe.count.clear()
            t0 = time.monotonic()
            probe.spin_for(10.0)
            dt = time.monotonic() - t0
            rates = {k: round(v / dt, 1) for k, v in sorted(probe.count.items())}
            need = {'/auv/sensors/imu': (50, 110), '/auv/sensors/pressure': (10, 21),
                    '/auv/sensors/dvl': (9, 21), '/auv/sensors/altitude': (9, 21),
                    '/auv/ground_truth/odometry': (20, 110)}
            bad = {k: rates.get(k, 0) for k, (lo, hi) in need.items()
                   if not lo * 0.9 <= rates.get(k, 0) <= hi * 1.05}
            record('T2_rates', not bad, rates_hz=rates, out_of_range=bad)

        def window(start):
            # Early enough that the righting moment has not yet swung a rolling hull back.
            return start + 0.4, start + 0.6

        def settle(seconds=6.0):
            probe.spin_for(seconds, lambda: probe.send(trim))

        if wanted('T4'):
            settle(4.0)
            rows, ok_all = [], True
            for i in range(8):
                for sign in (1, -1):
                    settle(5.0)
                    base = mean_twist(probe.track, time.monotonic() - 0.4, time.monotonic())
                    t0 = time.monotonic()
                    u = list(trim)
                    u[i] = 0.8 * sign
                    probe.spin_for(0.7, lambda: probe.send(u))
                    gain = mean_twist(probe.track, *window(t0)) - base
                    want = b_matrix[:, i] * sign
                    # force direction from the velocity gain, compared with the matrix column
                    f_got, f_want = gain[:3], want[:3]
                    cos_f = float(f_got @ f_want / (np.linalg.norm(f_got) * np.linalg.norm(f_want) + 1e-12))
                    axis = 2 if i < 4 else 0  # horizontals yaw, verticals roll
                    same_turn = gain[3 + axis] * want[3 + axis] > 0
                    ok = cos_f > 0.9 and same_turn
                    ok_all &= ok
                    rows.append({'thruster': i + 1, 'command': u[i], 'cos_force': round(cos_f, 3),
                                 'turn_ok': bool(same_turn),
                                 'gain': [round(float(v), 4) for v in gain], 'ok': bool(ok)})
            settle(4.0)
            record('T4_pulses', ok_all, rows=rows)

        if wanted('T5'):
            probe.spin_for(2.0, lambda: probe.send([0.6] * 4 + [0.0] * 4))
            moving = probe.rotor()
            probe.spin_for(2.5)   # nothing is sent any more
            after = probe.rotor()
            v_drop = mean_twist(probe.track, time.monotonic() - 0.3, time.monotonic())
            record('T5_watchdog', moving is not None and np.max(np.abs(moving)) > 1.0
                   and np.max(np.abs(after)) < 0.02 * np.max(np.abs(moving)),
                   rotor_while_commanded=np.round(moving, 1).tolist(),
                   rotor_2p5s_after_last_command=np.round(after, 3).tolist(),
                   surge_speed_after=round(float(v_drop[0]), 3))

        # From here on control_node is the only publisher
        if any(wanted(t) for t in ('T6', 'T7', 'T8')):
            settle(5.0)
            probe.destroy_publisher(probe.cmd)
            ctl_log = open(os.path.join(args.logs, 'control_node.log'), 'w', encoding='utf-8')
            params = subprocess.run(['ros2', 'pkg', 'prefix', '--share', 'auv_control'],
                                    capture_output=True, text=True).stdout.strip()
            cmd = ['ros2', 'run', 'auv_control', 'control_node', '--ros-args',
                   '--params-file', os.path.join(params, 'config', 'controllers.yaml')]
            control = run(cmd, ctl_log)
            probe.spin_for(4.0)

            def push(vec, mode='TEST'):
                # control_node ignores an operating mode that is not repeated (operator link lost)
                probe.mode.publish(String(data=mode))
                msg = WrenchStamped()
                msg.header.stamp = probe.get_clock().now().to_msg()
                msg.header.frame_id = 'auv/base_link'
                (msg.wrench.force.x, msg.wrench.force.y, msg.wrench.force.z,
                 msg.wrench.torque.x, msg.wrench.torque.y, msg.wrench.torque.z) = map(float, vec)
                probe.wrench.publish(msg)

        if wanted('T6'):
            level = [12.0, 12.0, 12.0, 1.0, 0.8, 2.0]
            rows, ok_all = [], True
            for axis in range(6):
                for sign in (1, -1):
                    probe.spin_for(6.0, lambda: push([0, 0, buoyancy, 0, 0, 0]))
                    base = mean_twist(probe.track, time.monotonic() - 0.4, time.monotonic())
                    t0 = time.monotonic()
                    w = [0.0] * 6
                    w[axis] = level[axis] * sign
                    w[2] += buoyancy
                    probe.spin_for(0.7, lambda: push(w))
                    gain = mean_twist(probe.track, *window(t0)) - base
                    own = gain[axis] * sign
                    group = gain[:3] if axis < 3 else gain[3:]
                    share = abs(gain[axis]) / (np.linalg.norm(group) + 1e-12)
                    ok = own > 0 and share > 0.9
                    ok_all &= ok
                    rows.append({'axis': 'surge sway heave roll pitch yaw'.split()[axis], 'sign': sign,
                                 'gain': [round(float(v), 4) for v in gain],
                                 'share_of_wanted_axis': round(float(share), 3), 'ok': bool(ok)})
            record('T6_axes', ok_all, rows=rows)

        if wanted('T7'):
            probe.spin_for(2.0, lambda: push([12, 0, 0, 0, 0, 0]))
            on = probe.rotor()
            probe.estop.publish(Bool(data=True))
            probe.spin_for(2.5, lambda: push([12, 0, 0, 0, 0, 0]))
            stopped = probe.rotor()
            probe.estop.publish(Bool(data=False))
            probe.spin_for(1.5, lambda: push([12, 0, 0, 0, 0, 0]))
            latched = probe.rotor()
            cli = probe.create_client(Trigger, '/auv/safety/reset')
            reset_ok = cli.wait_for_service(timeout_sec=3.0)
            if reset_ok:
                fut = cli.call_async(Trigger.Request())
                rclpy.spin_until_future_complete(probe, fut, timeout_sec=3.0)
            still_locked = reset_ok
            if reset_ok:
                probe.spin_for(1.5, lambda: push([12, 0, 0, 0, 0, 0]))
                still_locked = float(np.max(np.abs(probe.rotor()))) < 0.02 * float(np.max(np.abs(on)))
            # after a reset the operator has to choose IDLE or MANUAL before TEST is accepted again
            probe.spin_for(0.6, lambda: push([0] * 6, 'IDLE'))
            probe.spin_for(2.5, lambda: push([12, 0, 0, 0, 0, 0]))
            again = probe.rotor()
            peak = float(np.max(np.abs(on)))
            record('T7_estop', peak > 1.0 and np.max(np.abs(stopped)) < 0.02 * peak
                   and np.max(np.abs(latched)) < 0.02 * peak and reset_ok and still_locked
                   and np.max(np.abs(again)) > 0.5 * peak,
                   before=np.round(on, 1).tolist(), during=np.round(stopped, 3).tolist(),
                   released_without_reset=np.round(latched, 3).tolist(),
                   after_reset=np.round(again, 1).tolist())

        if wanted('T8'):
            probe.spin_for(0.6, lambda: push([0] * 6, 'IDLE'))
            probe.spin_for(2.0, lambda: push([12, 0, 0, 0, 0, 0]))
            on = probe.rotor()
            stop(control, signal.SIGKILL)
            control = None
            probe.spin_for(2.5)
            off = probe.rotor()
            record('T8_node_killed', np.max(np.abs(on)) > 1.0
                   and np.max(np.abs(off)) < 0.02 * np.max(np.abs(on)),
                   before=np.round(on, 1).tolist(), after=np.round(off, 3).tolist())

        if wanted('T9'):
            cli = None
            names = [n for n, t in probe.get_service_names_and_types() if n.endswith('/enable_currents')
                     or n == 'enable_currents']
            if names:
                cli = probe.create_client(Trigger, names[0])
                if cli.wait_for_service(timeout_sec=3.0):
                    fut = cli.call_async(Trigger.Request())
                    rclpy.spin_until_future_complete(probe, fut, timeout_sec=3.0)
            probe.spin_for(8.0)
            p0 = probe.track[-1][1]
            flow = Vector3(x=0.2, y=-0.15, z=0.0)
            probe.spin_for(25.0, lambda: probe.current.publish(flow), rate=5.0)
            p1 = probe.track[-1][1]
            sel = [r for r in probe.track if r[0] > time.monotonic() - 3.0]
            v_world = np.mean([r[2] @ r[3] for r in sel], axis=0)
            record('T9_current', v_world[0] > 0.08 and v_world[1] < -0.06, services=names,
                   displacement_m=np.round(p1 - p0, 3).tolist(),
                   final_velocity_ned=np.round(v_world, 3).tolist(), flow_ned=[0.2, -0.15, 0.0])
        record('T10_alive', sim.poll() is None, seconds=round(time.monotonic() - t_start, 1))
    finally:
        stop(control)
        running = sim.poll() is None
        stop(sim)
        sim_log.close()
        with open(sim_log.name, encoding='utf-8', errors='replace') as f:
            crashed = [line.strip()[:120] for line in f
                       if 'stonefish_simulator' in line and 'process has died' in line]
        record('T11_clean_shutdown', running and not crashed, crashed=crashed)
        probe.destroy_node()
        rclpy.shutdown()
    return finish(results, args.out)


def finish(results, out):
    ok = bool(results) and all(r['ok'] for r in results)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump({'ok': ok, 'results': results}, f, indent=1, default=str)
    print(('ACCEPTANCE PASSED' if ok else 'ACCEPTANCE FAILED')
          + f" ({sum(r['ok'] for r in results)}/{len(results)})", flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
