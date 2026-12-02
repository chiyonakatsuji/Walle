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

# Detector node: BEST GUESS, see the step-by-step check in the detectors section below.
DETECTOR_PACKAGE = "asl_tb3_lib"            # CHANGE to the package the detector comes from
DETECTOR_EXECUTABLE = "object_detector.py"  # CHANGE to the detector's executable name
DETECTOR_THRESHOLD = 0.5                    # CHANGE to match `ros2 param get <detector> threshold`

# (topic label, target_classes). The model may see the reindeer as a "teddy bear";
# if it shows up as something else in testing (e.g. "dog", "sheep"), add it here.
DETECTOR_CLASSES = [
    ("stop_sign", ["stop sign"]),
    ("person", ["person"]),
    ("reindeer", ["teddy bear"]),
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
        # /detector_bool is a single True/False for "any of target_classes", so one
        # detector can't say WHICH object it saw. We run one copy per class and
        # rename its topics so mission_manager can tell them apart.
        #
        # >>> BEST GUESS - CHECK WHEN THE STACK IS RUNNING <<<
        #   1. `ros2 node list`              -> find the detector's node name
        #   2. `ros2 node info /<that node>` -> confirm it publishes /detector_bool
        #                                       and /detector_image (exact names)
        #   3. Find its package + executable: look at the launch file that starts it
        #      (e.g. `ros2 pkg executables | grep -i detect`), then set
        #      DETECTOR_PACKAGE and DETECTOR_EXECUTABLE at the top of this file.
        #   4. `ros2 param list /<that node>` -> confirm the parameter names
        #      `target_classes` and `threshold`; rename them below if different.
        #   5. If the bringup/sim launch ALREADY starts a detector with
        #      target_classes ["stop sign"], either delete stop_sign_detector below
        #      and add a relay from /detector_bool to /stop_sign_bool, or leave it:
        #      nothing subscribes to /detector_bool anymore, it just costs CPU.
        #   6. /detector_image_decompressed is probably made by a separate
        #      republish node from /detector_image, so it won't exist for the
        #      renamed images. In RViz, add /stop_sign_image, /person_image,
        #      /reindeer_image instead (or add republish nodes for them).
        *[
            Node(
                package=DETECTOR_PACKAGE,
                executable=DETECTOR_EXECUTABLE,
                name=f"{label}_detector",
                output="screen",
                parameters=[{
                    "use_sim_time": use_sim_time,
                    "target_classes": classes,
                    "threshold": DETECTOR_THRESHOLD,
                }],
                remappings=[
                    ("/detector_bool", f"/{label}_bool"),
                    ("/detector_image", f"/{label}_image"),
                ],
            )
            for label, classes in DETECTOR_CLASSES
        ],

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
