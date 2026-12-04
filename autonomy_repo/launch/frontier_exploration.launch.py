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

# Detector node: asl_tb3_driver's detector.py, the node the robot's test_detector.launch.py
# runs as /mobilenet_detector. It subscribes to /image and publishes /detector_bool (true if
# the target class is seen with score > threshold) and /detector_image (the camera image
# with boxes and labels).
#
# The class parameter's name differs between versions of detector.py:
#   - the public StanfordASL/asl-tb3-driver version reads `target_class` (one name,
#     default "stop sign"),
#   - the robot's version was confirmed earlier to read `target_classes` (a list).
# A node silently ignores a parameter it doesn't declare, so passing the wrong name
# leaves the detector on its default class. We pass BOTH names; each version uses its
# own and ignores the other. Check on the robot with:
#   ros2 param list /stop_sign_detector
#   ros2 param get /stop_sign_detector target_classes   (or target_class)
DETECTOR_PACKAGE = "asl_tb3_driver"
DETECTOR_EXECUTABLE = "detector.py"

# (topic label, target_class, threshold). 0.9 is what the robot's own detector uses,
# but at 0.9 stop signs and the reindeer were not being detected, so the stop sign is
# lowered to 0.5, the person to 0.8 and the reindeer to 0.7 (at 0.6 it sometimes fired
# on a stop sign). If one triggers on things that aren't there, raise its threshold a little.
# Each detector takes one class; to also accept another label for the reindeer
# (e.g. "dog"), add another detector entry with its own topic label.
DETECTOR_CLASSES = [
    ("stop_sign", "stop sign", 0.5),
    ("person", "person", 0.8),
    ("reindeer", "teddy bear", 0.7),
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
        # Each detector looks for one class and /detector_bool is just True/False,
        # so we run one detector per class and rename its topics so mission_manager can
        # tell them apart. Each one starts with its own target_class and threshold,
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
                    "target_class": target_class,      # public detector.py
                    "target_classes": [target_class],  # robot's detector.py
                    "threshold": threshold,
                }],
                remappings=[
                    ("/detector_bool", f"/{label}_bool"),
                    ("/detector_image", f"/{label}_image"),
                    ("/detector_class", f"/{label}_class"),   # only if this version publishes it
                ],
            )
            for label, target_class, threshold in DETECTOR_CLASSES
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
