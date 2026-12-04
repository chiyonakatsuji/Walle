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

# Object detection: ONE node (scripts/multi_detector.py) runs the COCO SSDLite model
# once per camera frame and publishes /stop_sign_bool, /person_bool and /reindeer_bool
# from that single result. It reads the robot's JPEG stream /image/compressed (much
# smaller over wifi than the raw /image) and only ever works on the newest frame.
# In RViz, /detections_image shows every box and label.
#
# On the robot, start the camera WITHOUT asl_tb3_driver's own detector:
#   ros2 launch asl_tb3_driver bringup.launch.py            (camera:=false, the default)
#   ros2 launch autonomy_repo robot_camera.launch.py
# (bringup.launch.py camera:=true also starts detector.py on the robot, which would run
# the model a second time for nothing.)

# (topic name, COCO class, threshold). 0.9 is what the robot's own detector uses,
# but at 0.9 stop signs and the reindeer were not being detected, so the stop sign is
# lowered to 0.5, the person to 0.8 and the reindeer to 0.5. If one triggers on things
# that aren't there, raise its threshold a little.
DETECTOR_CLASSES = [
    ("stop_sign", "stop sign", 0.5),
    ("person", "person", 0.8),
    ("reindeer", "teddy bear", 0.5),
]


def generate_launch_description():
    use_sim_time = LaunchConfiguration("use_sim_time")

    return LaunchDescription([
        DeclareLaunchArgument("use_sim_time", default_value="true"),
        # Camera input for the detector: the robot's JPEG stream by default. For a
        # simulator that only publishes raw images: image_topic:=/image compressed:=false
        DeclareLaunchArgument("image_topic", default_value="/image/compressed"),
        DeclareLaunchArgument("compressed", default_value="true"),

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

        # ---------------- Object detector: one model run per frame, all classes ----------------
        Node(
            executable="multi_detector.py",
            package=PACKAGE,
            output="screen",
            parameters=[{
                "use_sim_time": use_sim_time,
                "image_topic": LaunchConfiguration("image_topic"),
                "compressed": LaunchConfiguration("compressed"),
                **{f"{name}_class": target_class for name, target_class, _ in DETECTOR_CLASSES},
                **{f"{name}_threshold": threshold for name, _, threshold in DETECTOR_CLASSES},
            }],
        ),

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
