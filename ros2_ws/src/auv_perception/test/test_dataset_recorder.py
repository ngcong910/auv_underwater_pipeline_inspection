"""Test of the running dataset recorder: needs ROS 2 with the message packages, else skipped."""

import csv
import importlib.util
import math
import os
from pathlib import Path
import tempfile
import time
import unittest

HAVE_ROS = importlib.util.find_spec('rclpy') is not None
if HAVE_ROS:  # an import error after this point is a real failure and must be seen
    import array

    from auv_perception import dataset_recorder
    import cv2
    from nav_msgs.msg import Odometry
    import numpy as np
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Image
    from std_msgs.msg import Bool, Empty
    import yaml

CONFIG = Path(__file__).resolve().parents[1] / 'config' / 'perception.yaml'
WIDTH, HEIGHT = 48, 32


def setUpModule():
    """Use an own ROS domain: tests that run in parallel and a simulator must not interfere."""
    os.environ['ROS_DOMAIN_ID'] = '72'
    os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'


@unittest.skipUnless(HAVE_ROS, 'ROS 2 (rclpy) is not installed')
class TestDatasetRecorder(unittest.TestCase):
    """Behaviour seen from the outside: topics in, files out."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.x = 0.0
        self.speed = 0.0
        self.camera = True
        self.vehicle = True

    def start(self, *options):
        rclpy.init(args=['--ros-args', '--params-file', str(CONFIG),
                         '-p', f'recorder.output_dir:={self.folder.as_posix()}',
                         '-p', 'recorder.session:=run_1', '-p', 'recorder.water:=coastal',
                         '-p', 'recorder.lighting:=low_ambient', '-p', 'recorder.current:=calm',
                         '-p', 'recorder.min_free_space_mb:=1.0', *options])
        self.addCleanup(rclpy.shutdown)
        self.node = dataset_recorder.DatasetRecorder()
        self.addCleanup(self.node.destroy_node)
        self.probe = Node('recorder_probe')
        self.addCleanup(self.probe.destroy_node)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        create = self.probe.create_publisher
        self.poses = create(Odometry, '/auv/ground_truth/odometry', 50)
        self.images = create(Image, '/auv/sensors/camera/image_raw', 10)
        self.capture = create(Empty, '/auv/dataset/capture_once', 10)
        self.recording = create(Bool, '/auv/dataset/recording', latched)
        self.executor = SingleThreadedExecutor()
        self.addCleanup(self.executor.shutdown)
        self.executor.add_node(self.node)
        self.executor.add_node(self.probe)

    def spin(self, seconds, condition=lambda: False):
        """Send poses with 50 Hz and images with 10 Hz while both nodes run."""
        end, step = time.monotonic() + seconds, 0
        following = time.monotonic()
        while time.monotonic() < end and not condition():
            if time.monotonic() >= following:
                following += 0.02
                self.x += 0.02 * self.speed
                stamp = self.probe.get_clock().now().to_msg()
                if self.vehicle:
                    message = Odometry()
                    message.header.stamp = stamp
                    message.pose.pose.position.x = self.x
                    message.pose.pose.position.z = 5.0
                    message.pose.pose.orientation.z = math.sin(0.25)
                    message.pose.pose.orientation.w = math.cos(0.25)
                    message.twist.twist.linear.x = self.speed
                    self.poses.publish(message)
                if self.camera and step % 5 == 0:
                    image = Image()
                    image.header.stamp = stamp
                    image.width, image.height, image.encoding = WIDTH, HEIGHT, 'rgb8'
                    image.step = 3 * WIDTH
                    image.data = array.array('B', bytes([200, 40, 10]) * (WIDTH * HEIGHT))
                    self.images.publish(image)
                step += 1
            self.executor.spin_once(timeout_sec=0.002)
        return condition()

    def rows(self, name='poses.csv'):
        """Return the lines of a CSV file as dictionaries."""
        path = self.folder / 'run_1' / name
        if not path.exists():
            return []
        with open(path, encoding='utf-8', newline='') as stream:
            return list(csv.DictReader(stream))

    def ready(self):
        """Run until the recorder has received a pose and, with a camera, an image."""
        self.assertTrue(self.spin(10.0, lambda: self.node.poses.newest is not None
                                  and (self.node.images > 0 or not self.camera)))

    def test_nothing_happens_without_a_request(self):
        self.start()
        self.ready()
        self.spin(0.5)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_capture_once(self):
        self.start()
        self.speed = 0.5
        self.ready()
        self.capture.publish(Empty())
        self.assertTrue(self.spin(10.0, lambda: len(self.rows()) == 1))
        self.spin(0.3)
        pose = self.rows()[0]
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(','.join(pose), 'sample_id,x,y,z,roll,pitch,yaw,u,v,w,p,q,r,stamp')
        self.assertEqual(pose['sample_id'], 'run_1_000001')
        self.assertAlmostEqual(float(pose['z']), 5.0)
        self.assertAlmostEqual(float(pose['yaw']), 0.5, places=6)
        self.assertAlmostEqual(float(pose['u']), 0.5)
        sample = self.rows('samples.csv')[0]
        self.assertEqual((sample['trigger'], sample['water'], sample['lighting'],
                          sample['current']), ('single', 'coastal', 'low_ambient', 'calm'))
        self.assertGreaterEqual(int(sample['camera_frame']), 1)
        self.assertLess(abs(float(sample['pose_minus_image_s'])), 0.05)
        data = np.fromfile(self.folder / 'run_1' / sample['image_file'], np.uint8)
        blue, green, red = cv2.imdecode(data, cv2.IMREAD_COLOR)[10, 10]
        self.assertGreater(int(red), 180)
        self.assertLess(int(blue), 40)
        about = yaml.safe_load(
            (self.folder / 'run_1' / 'session.yaml').read_text(encoding='utf-8'))
        self.assertEqual(about['conditions']['water'], 'coastal')

    def test_recording_by_distance(self):
        self.start('-p', 'recorder.distance_m:=0.1')
        self.speed = 0.5
        self.ready()
        self.recording.publish(Bool(data=True))
        self.assertTrue(self.spin(20.0, lambda: len(self.rows()) >= 6))
        self.recording.publish(Bool(data=False))
        self.assertTrue(self.spin(10.0, lambda: not self.node.recording))
        count = len(self.rows())
        self.spin(0.5)
        self.assertEqual(len(self.rows()), count, 'recording has stopped')
        places = [float(row['x']) for row in self.rows()]
        self.assertEqual(places, sorted(places))
        # Only a lower limit: a slow disk makes the way longer.  Without the spacing rule there
        # would be a sample for every image, one per 0.05 m.  test_pose_log.py tests the rule.
        self.assertGreater((places[-1] - places[0]) / (len(places) - 1), 0.08)
        self.assertEqual({row['trigger'] for row in self.rows('samples.csv')}, {'continuous'})

    def test_recording_by_time_with_a_vehicle_at_rest(self):
        self.start('-p', 'recorder.spacing:=time', '-p', 'recorder.interval_s:=0.3')
        self.ready()
        self.recording.publish(Bool(data=True))
        self.assertTrue(self.spin(20.0, lambda: len(self.rows()) >= 4))
        stamps = [float(row['stamp']) for row in self.rows()]
        self.assertGreater((stamps[-1] - stamps[0]) / (len(stamps) - 1), 0.25)

    def test_without_a_camera_the_poses_are_still_recorded(self):
        self.camera = False
        self.start('-p', 'recorder.distance_m:=0.1')
        self.speed = 0.5
        self.ready()
        self.recording.publish(Bool(data=True))
        self.assertTrue(self.spin(20.0, lambda: len(self.rows()) >= 3))
        self.assertEqual({row['image_file'] for row in self.rows('samples.csv')}, {''})

    def test_no_sample_without_a_vehicle_pose(self):
        self.vehicle = False
        self.start()
        self.assertTrue(self.spin(10.0, lambda: self.node.images > 0))
        self.capture.publish(Empty())
        self.recording.publish(Bool(data=True))
        self.spin(0.7)
        self.assertEqual(self.rows(), [])

    def test_full_disk_stops_the_recording(self):
        self.start('-p', 'recorder.min_free_space_mb:=1000000000000.0')
        self.ready()
        stopped = []
        stop = self.node.stop_recording
        self.node.stop_recording = lambda reason: (stopped.append(reason), stop(reason))
        self.recording.publish(Bool(data=True))
        self.assertTrue(self.spin(10.0, lambda: bool(stopped)))
        self.assertIn('error', stopped[0])
        self.assertFalse(self.node.recording)
        self.assertEqual(self.rows(), [])

    def test_existing_session_is_continued(self):
        folder = self.folder / 'run_1'
        folder.mkdir()
        (folder / 'preview').mkdir()
        (folder / 'poses.csv').write_text(
            'sample_id,x,y,z,roll,pitch,yaw,u,v,w,p,q,r,stamp\n'
            'run_1_000007,1,2,3,0,0,0,0,0,0,0,0,0,5.000000000\n', encoding='utf-8')
        self.start()
        self.ready()
        self.capture.publish(Empty())
        self.assertTrue(self.spin(10.0, lambda: len(self.rows()) == 2))
        self.assertEqual([row['sample_id'] for row in self.rows()],
                         ['run_1_000007', 'run_1_000008'])

    def test_wrong_parameter_ends_the_program_with_a_message(self):
        code = dataset_recorder.main(['--ros-args', '-p', 'recorder.session:=a/b'])
        self.assertEqual(code, 1)
        self.assertFalse(rclpy.ok())


if __name__ == '__main__':
    unittest.main()
