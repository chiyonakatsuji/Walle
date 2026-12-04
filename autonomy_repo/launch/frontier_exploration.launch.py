#!/usr/bin/env python3
"""
Launch file for autonomous frontier exploration.
Does NOT launch the simulator or the hardware bringup. Start those separately.

VERIFY: Compare the RViz / relay / state_publisher / navigator entries below
against your HW2 navigator.launch.py and copy any differences from yours.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

PACKAGE = "autonomy_repo"   # CHANGE if your package has a different name

# Detector node, confirmed with `ros2 pkg executables` / `ros2 node info`: the robot's
# test_detector.launch.py runs it as /mobilenet_detector (package asl_tb3_driver, detector.py).
# It subscribes to /image and publishes /detector_bool, /detector_class, /detector_image.
# Parameters: target_classes, threshold, republish_img, use_sim_time.
DETECTOR_PACKAGE = "asl_tb3_driver"
DETECTOR_EXECUTABLE = "detector.py"

# (topic label, target_classes, threshold). 0.9 is what the robot's own detector uses,
# but at 0.9 stop signs and the reindeer were not being detected, so the stop sign is
# lowered to 0.6, the person to 0.8 and the reindeer to 0.7 (at 0.6 it sometimes fired
# on a stop sign). If one triggers on things that aren't there, raise its threshold a little.
# mission_manager.py also ignores person/reindeer detections while a stop sign is seen.
# If the reindeer shows up under another label (e.g. "dog", "sheep"), add that label.
DETECTOR_CLASSES = [
    ("stop_sign", ["stop sign"], 0.6),
    ("person", ["person"], 0.8),
    ("reindeer", ["teddy bear"], 0.7),
]


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")

    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),

        # ---------------- RViz (requirement 4: see the map build in real time) ----------------
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                PathJoinSubstitution([FindPackageShare("asl_tb3_sim"), "launch", "rviz.launch.py"])
            ),
            launch_arguments={
                "config": PathJoinSubstitution([FindPackageShare(PACKAGE), "rviz", "default.rviz"]),
                "use_sim_time": use_sim_time,
            }.items(),
        ),

        # ---------------- Helpers from asl_tb3_lib (same as HW2) ----------------
        Node(
            executable="rviz_goal_relay.py",
            package="asl_tb3_lib",
            parameters=[{"output_channel": "/cmd_nav"}],
        ),
        Node(
            executable="state_publisher.py",
            package="asl_tb3_lib",
        ),

        # ---------------- Your navigator from HW2 ----------------
        Node(
            executable="navigator.py",
            package=PACKAGE,
            parameters=[{"use_sim_time": use_sim_time}],
        ),

        # ---------------- Object detectors: one per class ----------------
        # /detector_bool is a single True/False for "any of target_classes", so we
        # run one detector per class and rename its topics so mission_manager can
        # tell them apart. Each one starts with its own target_classes and threshold,
        # so no `ros2 param set` is needed.
        #
        # These replace the robot's test_detector.launch.py (/mobilenet_detector):
        # you don't need to launch that any more. If it is running anyway it is
        # harmless, since nothing here listens to /detector_bool, but it uses the
        # robot's CPU.
        #
        # In RViz, view /stop_sign_image, /person_image or /reindeer_image to see
        # what each detector sees.
        *[
            Node(
                package=DETECTOR_PACKAGE,
                executable=DETECTOR_EXECUTABLE,
                name=f"{label}_detector",
                output="screen",
                parameters=[{
                    "use_sim_time": use_sim_time,
                    "target_classes": classes,
                    "threshold": threshold,
                }],
                remappings=[
                    ("/detector_bool", f"/{label}_bool"),
                    ("/detector_class", f"/{label}_class"),
                    ("/detector_image", f"/{label}_image"),
                ],
            )
            for label, classes, threshold in DETECTOR_CLASSES
        ],

        # ---------------- Detection summary: one topic saying what is seen ----------------
        # /detected lists the classes seen now (e.g. "stop_sign, reindeer" or "none");
        # /stop_or_reindeer_bool is true if a stop sign or the reindeer is seen.
        Node(
            executable="detection_summary.py",
            package=PACKAGE,
            output="screen",
            parameters=[{"use_sim_time": use_sim_time}],
        ),

        # ---------------- Mission manager: stop signs, pedestrians, reindeer ----------------
        Node(
            executable="mission_manager.py",
            package=PACKAGE,
            output="screen",
            parameters=[{"use_sim_time": use_sim_time}],
        ),

        # ---------------- Frontier explorer (delayed so map + navigator are up) ----------------
        TimerAction(
            period=5.0,
            actions=[
                Node(
                    executable="frontier_explorer.py",
                    package=PACKAGE,
                    output="screen",
                    parameters=[{
                        "use_sim_time": use_sim_time,
                        "window_size": 13,
                    }],
                ),
            ],
        ),
    ])
