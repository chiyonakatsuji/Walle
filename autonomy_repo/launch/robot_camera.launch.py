#!/usr/bin/env python3
"""
Run ON THE ROBOT instead of `bringup.launch.py camera:=true`: starts the USB camera
and its JPEG stream, but NOT asl_tb3_driver's detector.py. Detection runs once per
frame on the laptop (multi_detector.py, started by frontier_exploration.launch.py),
which reads /image/compressed so only small JPEG frames cross the wifi.

    ros2 launch asl_tb3_driver bringup.launch.py        # camera:=false (the default)
    ros2 launch autonomy_repo robot_camera.launch.py

Same camera nodes as asl_tb3_driver's camera.launch.py, minus the detector and the
republisher for its /detector_image.
"""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        # USB camera -> /image (raw; stays on the robot)
        Node(
            package="image_tools",
            executable="cam2image",
            output="log",
            ros_arguments=["--log-level", "cam2image:=WARN"],
        ),
        # /image -> /image/compressed (JPEG; what the laptop subscribes to)
        Node(
            package="image_transport",
            executable="republish",
            arguments=["raw", "compressed"],
            remappings=[("in", "image"), ("out/compressed", "image/compressed")],
        ),
    ])
