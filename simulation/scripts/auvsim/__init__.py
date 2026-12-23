"""Shared Python code of the simulation tools (scenario composer, vehicle and asset generators).

The package has no side effects on import and needs only numpy, Pillow and PyYAML (cv2 in the
image tools).  It never imports ROS, so every module can be used and tested on any machine.
"""
