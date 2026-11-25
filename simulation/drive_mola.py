#!/usr/bin/env python3
"""Manual short thrust pulses; no autonomous controller or capture/dataset code."""
import time
import rclpy
from std_msgs.msg import Float64MultiArray

def main():
    rclpy.init()
    node = rclpy.create_node('mola_manual_pulse')
    pub = node.create_publisher(Float64MultiArray, '/mola_auv/controller/thruster_setpoints_sim', 10)
    def pulse(value, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end and rclpy.ok():
            pub.publish(Float64MultiArray(data=[value] * 8))
            rclpy.spin_once(node, timeout_sec=0.05)
    try:
        pulse(0.0, 1.0)
        if pub.get_subscription_count() == 0:
            print('No simulator subscriber. Start run_mola.sh first, using the same ROS_DOMAIN_ID.')
            return
        print('f: forward pulse | b: backward pulse | Enter: zero thrust | q: quit')
        while rclpy.ok():
            cmd = input('MOLA> ').strip().lower()
            if cmd == 'q':
                break
            if cmd in ('f', 'b'):
                pulse(-0.3 if cmd == 'f' else 0.3, 2.0)
            pulse(0.0, 0.5)
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        if rclpy.ok():
            pulse(0.0, 0.5)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()
