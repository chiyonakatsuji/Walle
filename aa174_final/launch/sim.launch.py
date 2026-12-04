#!/usr/bin/env python3
"""Simulation: run AFTER `ros2 launch asl_tb3_sim project_city.launch.py` (or any world)."""
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription([IncludeLaunchDescription(
        PathJoinSubstitution([FindPackageShare("aa174_final"), "launch", "final.launch.py"]),
        launch_arguments={"use_sim_time": "true", "perception": "false"}.items(),
    )])
