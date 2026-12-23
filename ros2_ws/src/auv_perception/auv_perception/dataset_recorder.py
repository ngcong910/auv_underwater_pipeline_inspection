"""
ROS 2 node that records vehicle poses for the paired dataset (complete).

- /auv/dataset/capture_once (key N of the teleoperation): save one sample now,
- /auv/dataset/recording (key C): save samples continuously, spaced by travelled way or by time.

Every sample is a line in a pose log plus a preview of the live camera image; pose_log.py explains
the files.  The degraded and reference images of the dataset are not taken here: the capture tool
does that later at the recorded poses, with the vehicle standing still.

This is the only node of the package that reads the true vehicle pose of the simulator.  It writes
it to a file and publishes nothing, so the pose cannot reach control, navigation or perception.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import shutil
import sys
from typing import Any

from auv_perception.configuration import RECORDER_GROUPS, RELIABLE
from auv_perception.image_preprocessing import (
    encode_picture, image_from_message, ImageFormatError)
from auv_perception.node_support import load_parameters, stamp_to_seconds
from auv_perception.pose_log import (
    pose_from_odometry, PoseBuffer, PoseLog, SPACING_DISTANCE, SpacingRule, VehiclePose)
from nav_msgs.msg import Odometry
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Empty

TOPIC_POSE = '/auv/ground_truth/odometry'
TOPIC_IMAGE = '/auv/sensors/camera/image_raw'
TOPIC_CAPTURE = '/auv/dataset/capture_once'
TOPIC_RECORDING = '/auv/dataset/recording'

POSE_QOS = QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT)
LATCHED_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)

TRIGGER_SINGLE = 'single'
TRIGGER_CONTINUOUS = 'continuous'
PROGRESS = 50
"""Continuous recording writes one log line per this number of samples."""


class DatasetRecorder(Node):
    """Save vehicle poses and preview images on request."""

    def __init__(self, **options: Any) -> None:
        """
        Read the parameters and connect the topics; files are created with the first sample.

        :param options: passed on to rclpy.node.Node, used by tests to set parameters.
        """
        super().__init__('dataset_recorder', **options)
        loaded = {group: load_parameters(self, group, cls)
                  for group, cls in RECORDER_GROUPS.items()}
        self.settings, self.camera_settings = loaded['recorder'], loaded['camera']
        session = self.settings.session or datetime.now().strftime('live_%Y%m%d_%H%M%S')
        parent = (Path(self.settings.output_dir).expanduser() if self.settings.output_dir
                  else Path.home() / 'auv_recordings')
        self.log = PoseLog(parent / session, session, self.describe(session))

        self.poses = PoseBuffer()
        self.spacing = SpacingRule(self.settings.spacing, self.settings.interval_s,
                                   self.settings.distance_m)
        self.recording = False
        self.recorded = 0
        self.images = 0
        self.last_image: Image | None = None
        self.last_image_time = float('-inf')

        reliable = self.camera_settings.reliability == RELIABLE
        image_qos = QoSProfile(depth=1, reliability=(
            ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT))
        self.create_subscription(Odometry, TOPIC_POSE, self.on_pose, POSE_QOS)
        self.create_subscription(Image, TOPIC_IMAGE, self.on_image, image_qos)
        self.create_subscription(Empty, TOPIC_CAPTURE, self.on_capture, 10)
        self.create_subscription(Bool, TOPIC_RECORDING, self.on_recording, LATCHED_QOS)
        text = (f'{self.settings.distance_m:g} m' if self.settings.spacing == SPACING_DISTANCE
                else f'{self.settings.interval_s:g} s')
        self.get_logger().info(
            f'dataset_recorder ready: session {self.log.folder} ({self.log.count} samples), '
            f'continuous recording every {text}')

    # ------------------------------------------------------------------------------------ helpers
    def now(self) -> float:
        """Return the ROS time in seconds."""
        return self.get_clock().now().nanoseconds * 1e-9

    def describe(self, session: str) -> dict[str, Any]:
        """Return the content of `session.yaml`."""
        settings = self.settings
        return {
            'session': session,
            'created': datetime.now().astimezone().isoformat(timespec='seconds'),
            'purpose': 'vehicle poses for the paired capture tool, with live preview images',
            'pose_source': TOPIC_POSE,
            'pose_frame': 'body origin in the world frame NED; m, rad, R = Rz(yaw) Ry(pitch) '
                          'Rx(roll); velocities in the body frame FRD; stamp = ROS time in s',
            'image_source': TOPIC_IMAGE if settings.save_images else '',
            'spacing': {'mode': settings.spacing, 'distance_m': settings.distance_m,
                        'interval_s': settings.interval_s},
            'conditions': {'scenario': settings.scenario, 'deployment': settings.deployment,
                           'water': settings.water, 'lighting': settings.lighting,
                           'current': settings.current}}

    def camera_is_live(self) -> bool:
        """Return True when an image arrived a short time ago."""
        return 0.0 <= self.now() - self.last_image_time <= self.camera_settings.timeout_s

    def sample_is_due(self) -> bool:
        """Ask the spacing rule; without any pose the answer is True, so that `save` complains."""
        newest = self.poses.newest
        return newest is None or self.spacing.due(newest.stamp)

    def pose_of_image(self, image: Image, newest: VehiclePose) -> VehiclePose:
        """Return the pose at the time of the image, the newest one when the clocks differ."""
        stamp = stamp_to_seconds(image.header.stamp)
        pose = self.poses.nearest(stamp) or newest
        difference = abs(pose.stamp - stamp)
        if difference <= self.settings.pose_timeout_s:
            return pose
        self.get_logger().warning(
            f'image stamp and vehicle pose are {difference:.1f} s apart, the newest pose is '
            'used: check the clocks', throttle_duration_sec=5.0)
        return newest

    # -------------------------------------------------------------------------------------- input
    def on_pose(self, message: Odometry) -> None:
        """Take the true pose (about 50 Hz); it triggers samples only when there is no camera."""
        try:
            pose = pose_from_odometry(message)
        except ValueError as error:
            self.get_logger().error(f'vehicle pose ignored: {error}', throttle_duration_sec=5.0)
            return
        self.poses.add(pose)
        self.spacing.move(pose.position)
        if self.recording and not self.camera_is_live() and self.sample_is_due():
            self.save(TRIGGER_CONTINUOUS)

    def on_image(self, message: Image) -> None:
        """Take a camera image; during a recording it triggers the samples."""
        self.images += 1
        self.last_image, self.last_image_time = message, self.now()
        if self.recording and self.sample_is_due():
            self.save(TRIGGER_CONTINUOUS)

    def on_capture(self, message: Empty) -> None:
        """Save one sample now."""
        self.save(TRIGGER_SINGLE)

    def on_recording(self, message: Bool) -> None:
        """Start or stop the continuous recording."""
        if message.data == self.recording:
            return
        if message.data:
            self.recording, self.recorded = True, 0
            self.spacing.restart()
            self.get_logger().info(f'recording started: {self.log.folder}')
        else:
            self.stop_recording('on request')

    def stop_recording(self, reason: str) -> None:
        """End the continuous recording."""
        self.recording = False
        self.get_logger().info(f'recording stopped {reason}: {self.recorded} new samples')

    # ------------------------------------------------------------------------------------- output
    def save(self, trigger: str) -> None:
        """Save one sample, or explain in the log why that is not possible."""
        image = self.last_image if self.camera_is_live() else None
        newest = self.poses.newest
        if newest is None or abs(self.now() - newest.stamp) > self.settings.pose_timeout_s:
            what = 'no vehicle pose' if newest is None else 'no new vehicle pose'
            self.get_logger().warning(f'sample not saved: {what} on {TOPIC_POSE}',
                                      throttle_duration_sec=5.0)
            return
        pose = newest if image is None else self.pose_of_image(image, newest)
        details = {
            'trigger': trigger, 'travelled_m': f'{self.spacing.travelled:.3f}',
            'scenario': self.settings.scenario, 'deployment': self.settings.deployment,
            'water': self.settings.water, 'lighting': self.settings.lighting,
            'current': self.settings.current}
        if image is not None:
            stamp = image.header.stamp
            details.update(
                camera_frame=self.images, image_stamp=f'{stamp.sec}.{stamp.nanosec:09d}',
                pose_minus_image_s=f'{pose.stamp - stamp_to_seconds(stamp):.4f}')
        try:
            self.check_disk()
            sample_id = self.log.append(
                pose, details, self.preview(image), self.settings.image_format)
        except OSError as error:
            self.get_logger().error(f'sample not saved: {error}')
            if self.recording:
                self.stop_recording('because of an error')
            return
        if trigger == TRIGGER_CONTINUOUS:
            self.spacing.taken(newest.stamp)
            self.recorded += 1
        if trigger == TRIGGER_SINGLE or self.recorded % PROGRESS == 0:
            self.get_logger().info(f'saved {sample_id}' + (
                '' if image is not None else ' without a preview: no live camera image'))

    def preview(self, image: Image | None) -> bytes | None:
        """Return the encoded preview; None when it is switched off or cannot be made."""
        if image is None or not self.settings.save_images:
            return None
        try:
            return encode_picture(image_from_message(image), self.settings.image_format,
                                  self.settings.jpeg_quality)
        except ImageFormatError as error:
            self.get_logger().error(f'no preview: {error}', throttle_duration_sec=5.0)
            return None

    def check_disk(self) -> None:
        """Raise an OSError when the disk is nearly full."""
        folder = self.log.folder
        while not folder.exists():
            folder = folder.parent
        free = shutil.disk_usage(folder).free / 1e6
        if free < self.settings.min_free_space_mb:
            raise OSError(f'only {free:.0f} MB free on the disk of {self.log.folder}, limit is '
                          f'{self.settings.min_free_space_mb:.0f} MB')


def main(args: list[str] | None = None) -> int:
    """Run the node until Ctrl+C; return 1 when a parameter is wrong."""
    rclpy.init(args=args)
    node = None
    try:
        node = DatasetRecorder()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        # rclpy raises RCLError when Ctrl+C closes the context while spin() builds its wait set
        if rclpy.ok():
            raise
    except ValueError as error:
        if node is not None:
            raise
        print(f'dataset_recorder cannot start: {error}', file=sys.stderr)
        return 1
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
