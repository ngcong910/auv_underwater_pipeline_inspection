#!/usr/bin/env python3
"""Measure the simulator on the machine it will be used on.

Two independent parts, each run for every scenario/profile combination:

  tool  `auv_sim_tool bench`: render frame rate, real-time factor, frames per camera (no ROS 2 needed)
  ros   the real launch file: message rate of every sensor topic against its configured rate

GPU memory and load are sampled with nvidia-smi when it exists. Nothing is estimated: a value that
could not be measured is written as null. The thrusters stay at zero.

Examples
  python3 simulation/scripts/benchmark_simulator.py --part tool
  python3 simulation/scripts/benchmark_simulator.py --part both --scenarios development pipeline_1000m
"""

import argparse
import datetime
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
SIM_ROOT = SCRIPTS.parent
TOPICS = {
    '/auv/sensors/imu': ('sensor_msgs.msg', 'Imu'),
    '/auv/sensors/pressure': ('sensor_msgs.msg', 'FluidPressure'),
    '/auv/sensors/dvl': ('stonefish_ros2.msg', 'DVL'),
    '/auv/sensors/altitude': ('sensor_msgs.msg', 'Range'),
    '/auv/sensors/camera/image_raw': ('sensor_msgs.msg', 'Image'),
    '/auv/sensors/fls/image': ('sensor_msgs.msg', 'Image'),
    '/auv/ground_truth/odometry': ('nav_msgs.msg', 'Odometry'),
    '/auv/ground_truth/segmentation/image_raw': ('sensor_msgs.msg', 'Image'),
    '/auv/ground_truth/depth/image_depth': ('sensor_msgs.msg', 'Image'),
}
PREVIEW_ENV = {'STONEFISH_TEX_COMPRESS': '1', 'STONEFISH_TEX_MAX': '1024',
               'STONEFISH_TEX_LAZY': '1', 'STONEFISH_TEX_DEDUP': '1'}
CAPTURE_ENV = {'STONEFISH_TEX_COMPRESS': '0', 'STONEFISH_TEX_LAZY': '1', 'STONEFISH_TEX_DEDUP': '1'}


def smi(query):
    """Return one nvidia-smi query as a list of strings, or None."""
    exe = shutil.which('nvidia-smi')
    if exe is None:
        return None
    try:
        res = subprocess.run([exe, f'--query-gpu={query}', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=10, check=True)
        return [v.strip() for v in res.stdout.strip().splitlines()[0].split(',')]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


class GpuSampler(threading.Thread):
    """Samples total GPU memory and load once per second."""

    def __init__(self):
        super().__init__(daemon=True)
        self.memory, self.load, self.done = [], [], threading.Event()

    def run(self):
        while not self.done.is_set():
            row = smi('memory.used,utilization.gpu')
            if row:
                self.memory.append(int(row[0]))
                self.load.append(int(row[1]))
            self.done.wait(1.0)

    def result(self, base):
        self.done.set()
        self.join(5)
        if not self.memory:
            return {'gpu_memory_added_mib': None, 'gpu_memory_total_mib': None, 'gpu_load_mean_pct': None}
        tail = self.load[len(self.load) // 3:] or self.load
        return {'gpu_memory_added_mib': None if base is None else max(self.memory) - base,
                'gpu_memory_total_mib': max(self.memory),
                'gpu_load_mean_pct': round(sum(tail) / len(tail), 1)}


def machine():
    """Describe the computer."""
    gpu = smi('name,driver_version,memory.total')
    cpu = platform.processor()
    try:
        for line in Path('/proc/cpuinfo').read_text(encoding='utf-8').splitlines():
            if line.startswith('model name'):
                cpu = line.split(':', 1)[1].strip()
                break
    except OSError:
        pass
    return {'system': platform.platform(), 'cpu': cpu, 'logical_cpus': os.cpu_count(),
            'gpu': None if gpu is None else {'name': gpu[0], 'driver': gpu[1], 'memory_mib': int(gpu[2])},
            'date': datetime.datetime.now().isoformat(timespec='seconds')}


def find_tool(explicit):
    """Locate the auv_sim_tool binary."""
    names = [explicit] if explicit else [
        str(SCRIPTS / 'sim_tool' / 'build' / n) for n in ('auv_sim_tool', 'auv_sim_tool.exe')]
    for name in names:
        if name and Path(name).is_file():
            return name
    return shutil.which('auv_sim_tool')


def compose(scenario, sensors, out):
    """Write one flat scenario file."""
    subprocess.run([sys.executable, str(SCRIPTS / 'compose_scenario.py'), '--scenario', scenario,
                    '--sensors', sensors, '--out', str(out)], check=True, stdout=subprocess.DEVNULL)


def bench_tool(tool, runner, scenario, sensors, quality, size, seconds, env):
    """Run `auv_sim_tool bench` once."""
    with tempfile.TemporaryDirectory() as tmp:
        scn = Path(tmp) / 'bench.scn'
        compose(scenario, sensors, scn)
        base = smi('memory.used')
        sampler = GpuSampler()
        sampler.start()
        cmd = [*runner, tool, 'bench', '--data', str(SIM_ROOT), '--scenario', str(scn), '--duration',
               str(seconds), '--quality', quality, '--width', str(size[0]), '--height', str(size[1])]
        res = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, **env},
                             timeout=seconds + 240, check=False)
        gpu = sampler.result(None if base is None else int(base[0]))
    line = next((ln for ln in reversed(res.stdout.splitlines()) if ln.strip().startswith('{')), None)
    data = json.loads(line) if line else None
    return {'part': 'tool', 'exit_code': res.returncode, 'measured': data, **gpu,
            'error': None if data else (res.stderr or res.stdout)[-400:]}


def bench_ros(scenario, sensors, quality, size, seconds, env):
    """Launch the simulator with ROS 2 and count messages."""
    import importlib
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    base = smi('memory.used')
    sampler = GpuSampler()
    sampler.start()
    log = tempfile.NamedTemporaryFile('w', suffix='.log', delete=False)
    sim = subprocess.Popen(['ros2', 'launch', 'auv_bringup', 'simulator.launch.py', f'scenario:={scenario}',
                            f'sensors:={sensors}', f'quality:={quality}', f'width:={size[0]}',
                            f'height:={size[1]}'], stdout=log, stderr=subprocess.STDOUT,
                           env={**os.environ, **env}, start_new_session=True)
    rclpy.init()
    node = Node('simulator_benchmark')
    count = dict.fromkeys(TOPICS, 0)
    for topic, (module, name) in TOPICS.items():
        def callback(_msg, key=topic):
            count[key] += 1
        node.create_subscription(getattr(importlib.import_module(module), name), topic, callback,
                                 qos_profile_sensor_data)
    end = time.monotonic() + 120
    while time.monotonic() < end and count['/auv/ground_truth/odometry'] < 20 and sim.poll() is None:
        rclpy.spin_once(node, timeout_sec=0.1)
    warm = time.monotonic() + 5
    while time.monotonic() < warm:
        rclpy.spin_once(node, timeout_sec=0.01)
    for key in count:
        count[key] = 0
    t0 = time.monotonic()
    while time.monotonic() - t0 < seconds:
        rclpy.spin_once(node, timeout_sec=0.01)
    dt = time.monotonic() - t0
    rates = {k: round(v / dt, 2) for k, v in count.items() if v}
    alive = sim.poll() is None
    node.destroy_node()
    rclpy.shutdown()
    if alive:
        os.killpg(sim.pid, signal.SIGINT)
        try:
            sim.wait(20)
        except subprocess.TimeoutExpired:
            os.killpg(sim.pid, signal.SIGKILL)
    return {'part': 'ros', 'simulator_alive': alive, 'rates_hz': rates, 'log': log.name,
            **sampler.result(None if base is None else int(base[0]))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--part', choices=('tool', 'ros', 'both'), default='tool')
    ap.add_argument('--scenarios', nargs='+', default=['development'])
    ap.add_argument('--profiles', nargs='+', default=['development_preview', 'dataset_capture'])
    ap.add_argument('--qualities', nargs='+', default=['low', 'medium'])
    ap.add_argument('--window', nargs=2, type=int, default=[960, 540], metavar=('W', 'H'))
    ap.add_argument('--seconds', type=int, default=15)
    ap.add_argument('--tool', help='path of the auv_sim_tool binary')
    ap.add_argument('--runner', nargs='*', default=[], help='command prefix for GPU programs')
    ap.add_argument('--out', default='benchmark.json')
    args = ap.parse_args()
    tool = find_tool(args.tool) if args.part in ('tool', 'both') else None
    if args.part in ('tool', 'both') and tool is None:
        ap.error('auv_sim_tool not found: build simulation/scripts/sim_tool first or pass --tool')
    report = {'machine': machine(), 'window': args.window, 'seconds': args.seconds, 'runs': []}
    for scenario in args.scenarios:
        for profile in args.profiles:
            env = PREVIEW_ENV if profile == 'development_preview' else CAPTURE_ENV
            for quality in args.qualities:
                head = {'scenario': scenario, 'profile': profile, 'quality': quality}
                if tool:
                    report['runs'].append({**head, **bench_tool(tool, args.runner, scenario, profile, quality,
                                                                args.window, args.seconds, env)})
                if args.part in ('ros', 'both'):
                    report['runs'].append({**head, **bench_ros(scenario, profile, quality, args.window,
                                                               args.seconds, env)})
                print(json.dumps(report['runs'][-1]), flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1), encoding='utf-8')
    rows = ['| Scenario | Profile | Quality | Part | FPS | Real-time factor | VRAM added [MiB] | GPU load [%] |',
            '|---|---|---|---|---:|---:|---:|---:|']
    for run in report['runs']:
        m = run.get('measured') or {}
        rows.append('| {scenario} | {profile} | {quality} | {part} | '.format(**run)
                    + f"{m.get('fps_mean', '-')} | {m.get('real_time_factor', '-')} | "
                    + f"{run.get('gpu_memory_added_mib')} | {run.get('gpu_load_mean_pct')} |")
    print('\n'.join(rows))
    return 0


if __name__ == '__main__':
    sys.exit(main())
