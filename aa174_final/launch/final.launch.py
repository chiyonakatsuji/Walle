#!/usr/bin/env python3
"""Starts the whole final-project stack.

Arguments
  use_sim_time  true in Gazebo, false on the real robot
  perception    true to start the camera detector (the simulator has no camera)
  rviz          true to open RViz
  return_home   true = extra feature: bring Rudolph back to the start
The explorer starts 5 s after the rest so SLAM has published a first map.
"""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")
    sim = {"use_sim_time": use_sim_time}

    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        DeclareLaunchArgument("perception", default_value="false"),
        DeclareLaunchArgument("rviz", default_value="true"),
        DeclareLaunchArgument("return_home", default_value="true"),

        IncludeLaunchDescription(
            PathJoinSubstitution([FindPackageShare("asl_tb3_sim"), "launch", "rviz.launch.py"]),
            launch_arguments={"use_sim_time": use_sim_time}.items(),
            condition=IfCondition(LaunchConfiguration("rviz")),
        ),
        # publishes the robot pose on /state (from the map -> base_footprint transform)
        Node(package="asl_tb3_lib", executable="state_publisher.py", parameters=[sim]),
        # plan_resolution: A* grid spacing. The course default 0.1 m can miss narrow streets.
        Node(package="aa174_final", executable="navigator.py", output="screen",
             parameters=[sim, {"plan_resolution": 0.05}]),
        Node(package="aa174_final", executable="perception.py", output="screen", parameters=[sim],
             condition=IfCondition(LaunchConfiguration("perception"))),
        TimerAction(
            period=5.0,
            actions=[Node(
                package="aa174_final", executable="explorer.py", output="screen",
                parameters=[sim, {"return_home": LaunchConfiguration("return_home")}],
            )],
        ),
    ])
