#!/usr/bin/env python3
"""Native ROS 2 synchronized RGB + SegmentationCamera + DepthCamera collector for Linux.

Subscribes to stonefish_ros2 topics:
  - /mola_auv/camera/image_color
  - /mola_auv/segmentation/image_raw    (16UC1 object IDs)
  - /mola_auv/segmentation/image_color  (RGB8 display)
  - /mola_auv/depth/image_depth         (32FC1 metric depth, optional)
And optionally steps through config/dataset_*_poses.csv using stonefish_ros2's
Respawn service (/stonefish_ros2/respawn_robot) or records live at fixed intervals.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import time

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_srvs.srv import SetBool

try:
    from stonefish_ros2.srv import Respawn
except ImportError:  # Allows syntax check on machines without ROS 2 built yet
    Respawn = None


def euler_zyx_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """Convert ZYX Euler radians to (x, y, z, w) quaternion."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return (
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    )


class Ros2SegCollector(Node):
    """Collect synchronized RGB, 16-bit SegmentationCamera, and metric DepthCamera frames."""

    def __init__(self, out_dir: Path, stage_tag: str, poses_csv: Path | None, interval_s: float) -> None:
        super().__init__("mola_auv_ros2_collector")
        self.out_dir = out_dir
        self.stage_tag = stage_tag
        self.interval_s = interval_s
        self.bridge = CvBridge()

        self.last_rgb: np.ndarray | None = None
        self.last_seg16: np.ndarray | None = None
        self.last_seg_rgb: np.ndarray | None = None
        self.last_depth: np.ndarray | None = None
        self.rgb_seq = 0
        self.seg_seq = 0

        self.create_subscription(Image, "/mola_auv/camera/image_color", self._on_rgb, 10)
        self.create_subscription(Image, "/mola_auv/segmentation/image_raw", self._on_seg16, 10)
        self.create_subscription(Image, "/mola_auv/segmentation/image_color", self._on_seg_rgb, 10)
        self.create_subscription(Image, "/mola_auv/depth/image_depth", self._on_depth, 10)

        self.light_l = self.create_client(SetBool, "/mola_auv/lights/left")
        self.light_r = self.create_client(SetBool, "/mola_auv/lights/right")
        self.respawn_cli = self.create_client(Respawn, "/stonefish_ros2/respawn_robot") if Respawn else None

        self.poses: list[dict] = []
        if poses_csv and poses_csv.exists():
            with poses_csv.open(encoding="utf-8") as f:
                self.poses = list(csv.DictReader(f))
        self.pose_idx = 0
        self.live_idx = 0
        self.last_save_t = time.monotonic()

        self._turn_lights_on()
        self.get_logger().info(
            f"ROS 2 Collector ready -> {self.out_dir} (stage={self.stage_tag}, poses={len(self.poses)})"
        )

    def _turn_lights_on(self) -> None:
        req = SetBool.Request()
        req.data = True
        for cli in (self.light_l, self.light_r):
            if cli.wait_for_service(timeout_sec=1.0):
                cli.call_async(req)

    def _on_rgb(self, msg: Image) -> None:
        self.last_rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        self.rgb_seq += 1

    def _on_seg16(self, msg: Image) -> None:
        self.last_seg16 = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
        self.seg_seq += 1

    def _on_seg_rgb(self, msg: Image) -> None:
        self.last_seg_rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

    def _on_depth(self, msg: Image) -> None:
        self.last_depth = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")

    def _save_bundle(self, split: str, sample_id: str, extra_meta: dict) -> None:
        if self.last_rgb is None or self.last_seg16 is None:
            return
        base = self.out_dir / split
        for sub in (f"images/{self.stage_tag}", "seg_raw16", "seg_stonefish", "depth_mm", "meta"):
            (base / sub).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(base / "images" / self.stage_tag / f"{sample_id}.png"), self.last_rgb)
        cv2.imwrite(str(base / "seg_raw16" / f"{sample_id}.png"), self.last_seg16.astype(np.uint16))
        if self.last_seg_rgb is not None:
            cv2.imwrite(str(base / "seg_stonefish" / f"{sample_id}.png"), self.last_seg_rgb)
        if self.last_depth is not None:
            depth_mm = np.clip(np.nan_to_num(self.last_depth, nan=0.0) * 1000.0, 0, 65535).astype(np.uint16)
            cv2.imwrite(str(base / "depth_mm" / f"{sample_id}.png"), depth_mm)
        meta = {
            "sample_id": sample_id,
            "stage": self.stage_tag,
            "unique_seg_ids": [int(v) for v in np.unique(self.last_seg16)[:32]],
            "particle_pixels": int(np.sum(self.last_seg16 == 65534)),
            **extra_meta,
        }
        (base / "meta" / f"{sample_id}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self.get_logger().info(f"Saved {split}/{sample_id} (stage={self.stage_tag})")

    def run(self) -> None:
        if self.poses and self.respawn_cli is not None:
            self.respawn_cli.wait_for_service(timeout_sec=10.0)
            for row in self.poses:
                req = Respawn.Request()
                req.name = "mola_auv"
                pose = Pose()
                pose.position.x = float(row["x"])
                pose.position.y = float(row["y"])
                pose.position.z = float(row["z"])
                qx, qy, qz, qw = euler_zyx_to_quat(float(row["roll"]), float(row["pitch"]), float(row["yaw"]))
                pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = qx, qy, qz, qw
                req.origin = pose
                fut = self.respawn_cli.call_async(req)
                rclpy.spin_until_future_complete(self, fut, timeout_sec=2.0)
                start_rgb, start_seg = self.rgb_seq, self.seg_seq
                while rclpy.ok() and (self.rgb_seq < start_rgb + 3 or self.seg_seq < start_seg + 3):
                    rclpy.spin_once(self, timeout_sec=0.05)
                self._save_bundle(row["split"], row["pose_id"], dict(row))
            return

        # Live streaming recorder mode
        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)
            now = time.monotonic()
            if now - self.last_save_t >= self.interval_s and self.last_rgb is not None and self.last_seg16 is not None:
                self.last_save_t = now
                self.live_idx += 1
                self._save_bundle("live", f"ros2_{self.live_idx:04d}", {"timestamp": now})


def main(args=None) -> None:
    ap = argparse.ArgumentParser(description="ROS 2 RGB + SegmentationCamera + DepthCamera collector")
    ap.add_argument("--out-dir", type=Path, default=Path("datasets/ros2_capture"))
    ap.add_argument("--stage", default="S1_j15")
    ap.add_argument("--poses", type=Path, default=None)
    ap.add_argument("--interval", type=float, default=1.5)
    parsed, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = Ros2SegCollector(parsed.out_dir, parsed.stage, parsed.poses, parsed.interval)
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
