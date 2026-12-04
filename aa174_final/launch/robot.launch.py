#!/usr/bin/env python3
"""Real robot: run on the laptop AFTER the robot is brought up with the camera
(`ros2 launch asl_tb3_driver bringup_with_cam.launch.py` on the robot, or whatever the
TAs tell you on demo day)."""
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([IncludeLaunchDescription(
        PathJoinSubstitution([FindPackageShare("aa174_final"), "launch", "final.launch.py"]),
        launch_arguments={"use_sim_time": "false", "perception": "true"}.items(),
    )])
