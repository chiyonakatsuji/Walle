#!/usr/bin/env python3
"""
Detection summary: merges the three per-class detectors into topics that are easy
to watch with `ros2 topic echo`.

Inputs (one detector node per class, see frontier_exploration.launch.py):
  /stop_sign_bool (std_msgs/Bool)
  /person_bool    (std_msgs/Bool)
  /reindeer_bool  (std_msgs/Bool)   "teddy bear" detections

Outputs (published 5 times a second):
  /detected               (std_msgs/String)  which classes are seen now, e.g.
                                             "stop_sign, reindeer", or "none"
  /stop_or_reindeer_bool  (std_msgs/Bool)    true if a stop sign or the reindeer is seen

A detector that has not said True within `stale_time` seconds counts as not seeing
anything, so a detector that stops publishing doesn't leave a stale True behind.
Something seen as a stop sign is not also reported as a person or reindeer, the same
rule mission_manager.py uses.
Each change is also logged, so the launch terminal shows what is being seen.
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String


LABELS = ("stop_sign", "person", "reindeer")


class DetectionSummary(Node):
    def __init__(self):
        super().__init__("detection_summary")

        self.declare_parameter("stale_time", 1.0)   # [s] older True detections are ignored

        self.last_true = {label: None for label in LABELS}   # [s] last time each said True
        self.last_seen = None   # last published list, to log only changes

        for label in LABELS:
            self.create_subscription(
                Bool, f"/{label}_bool",
                lambda msg, label=label: self.detector_callback(label, msg), 10)

        self.detected_pub = self.create_publisher(String, "/detected", 10)
        self.stop_or_reindeer_pub = self.create_publisher(Bool, "/stop_or_reindeer_bool", 10)

        self.create_timer(0.2, self.tick)
        self.get_logger().info("Detection summary ready: echo /detected or /stop_or_reindeer_bool.")

    def now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def detector_callback(self, label: str, msg: Bool):
        if msg.data:
            self.last_true[label] = self.now_sec()
        else:
            self.last_true[label] = None

    def tick(self):
        now = self.now_sec()
        stale = float(self.get_parameter("stale_time").value)
        seen = [label for label in LABELS
                if self.last_true[label] is not None and now - self.last_true[label] <= stale]
        if "stop_sign" in seen:
            seen = ["stop_sign"]

        self.detected_pub.publish(String(data=", ".join(seen) if seen else "none"))
        self.stop_or_reindeer_pub.publish(
            Bool(data=("stop_sign" in seen) or ("reindeer" in seen)))

        if seen != self.last_seen:
            self.get_logger().info(f"Seen: {', '.join(seen) if seen else 'nothing'}")
            self.last_seen = seen


def main(args=None):
    rclpy.init(args=args)
    node = DetectionSummary()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
