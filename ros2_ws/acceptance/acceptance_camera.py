#!/usr/bin/env python3
"""Check the graphical simulator through ROS 2: RGB image, camera info, topic separation.

Run it where a display exists, or under a virtual one:
  xvfb-run -a -s "-screen 0 1280x720x24" python3 acceptance_camera.py --out camera.json
With software rendering the frame rate is low; only presence, format and content are checked.
"""

import argparse
import json
import math
import os
import signal
import struct
import subprocess
import sys
import time
import zlib

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

IMAGE = '/auv/sensors/camera/image_raw'
INFO = '/auv/sensors/camera/camera_info'


def write_png(path, rgb):
    """Write an 8-bit RGB array without any image library."""
    h, w, _ = rgb.shape
    raw = b''.join(b'\x00' + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        body = tag + data
        return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body))
    with open(path, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
                + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))


class CameraProbe(Node):
    """Keeps the last image, the camera info and arrival times."""

    def __init__(self):
        super().__init__('acceptance_camera')
        self.images, self.info, self.stamps = [], None, []
        self.create_subscription(Image, IMAGE, self._image, 10)
        self.create_subscription(CameraInfo, INFO, self._info, 10)

    def _image(self, msg):
        self.stamps.append(time.monotonic())
        self.images = [msg]

    def _info(self, msg):
        self.info = msg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--out', default='camera.json')
    ap.add_argument('--png', default='camera.png')
    ap.add_argument('--log', default='simulator_gl.log')
    ap.add_argument('--timeout', type=float, default=180.0)
    ap.add_argument('--hfov-deg', type=float, default=90.0)
    ap.add_argument('--launch-args', nargs='*', default=['scenario:=development', 'sensors:=development_preview',
                                                         'deployment:=over_pipe_aligned', 'quality:=low',
                                                         'width:=640', 'height:=360'])
    args = ap.parse_args()
    with open(args.log, 'w', encoding='utf-8') as log:
        sim = subprocess.Popen(['ros2', 'launch', 'auv_bringup', 'simulator.launch.py', *args.launch_args],
                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        rclpy.init()
        node = CameraProbe()
        end = time.monotonic() + args.timeout
        while time.monotonic() < end and len(node.stamps) < 12 and sim.poll() is None:
            rclpy.spin_once(node, timeout_sec=0.2)
        topics = {n: t for n, t in node.get_topic_names_and_types()}
        out = {'frames': len(node.stamps), 'simulator_exit': sim.poll(), 'topics': topics}
        checks = {'image_received': bool(node.images), 'camera_info_received': node.info is not None}
        if node.images:
            m = node.images[0]
            img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width * 3]
            img = img.reshape(m.height, m.width, 3)
            write_png(args.png, img)
            out.update(size=[m.width, m.height], encoding=m.encoding, frame_id=m.header.frame_id,
                       mean=float(img.mean()), std=float(img.std()))
            if len(node.stamps) > 2:
                out['rate_hz'] = round((len(node.stamps) - 1) / (node.stamps[-1] - node.stamps[0]), 2)
            checks['image_not_empty'] = img.std() > 2.0 and img.mean() > 2.0
            checks['encoding_rgb8'] = m.encoding == 'rgb8'
        if node.info is not None and node.images:
            fx = node.info.k[0]
            want = 0.5 * node.info.width / math.tan(math.radians(args.hfov_deg) / 2)
            out.update(fx=fx, fx_expected=want)
            checks['intrinsics'] = abs(fx - want) < 0.01 * want
        checks['ground_truth_separated'] = '/auv/ground_truth/odometry' in topics and not any(
            n.startswith('/auv/sensors') and ('odometry' in n or 'segmentation' in n or 'depth' in n)
            for n in topics)
        node.destroy_node()
        rclpy.shutdown()
        if sim.poll() is None:
            os.killpg(sim.pid, signal.SIGINT)
            try:
                sim.wait(15)
            except subprocess.TimeoutExpired:
                os.killpg(sim.pid, signal.SIGKILL)
    # numpy comparisons give numpy booleans, which JSON cannot store
    out['checks'] = {name: bool(value) for name, value in checks.items()}
    out['ok'] = all(out['checks'].values())
    with open(args.out, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'topics'}, indent=1))
    print('CAMERA CHECK PASSED' if out['ok'] else 'CAMERA CHECK FAILED')
    return 0 if out['ok'] else 1


if __name__ == '__main__':
    sys.exit(main())
