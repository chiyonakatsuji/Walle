#!/usr/bin/env python3
"""
Mission manager: decides when the robot stops, waits, celebrates and finishes.

Inputs (one detector node per class, see frontier_exploration.launch.py):
  /stop_sign_bool (std_msgs/Bool)   detector with target_classes ["stop sign"]
  /person_bool    (std_msgs/Bool)   detector with target_classes ["person"]
  /reindeer_bool  (std_msgs/Bool)   detector with target_classes ["teddy bear"]
  /state (asl_tb3_msgs/TurtleBotState)  used to count rotations while spinning

Outputs (republished every tick, so a node that starts late still gets them):
  /nav_pause    (std_msgs/Bool)  navigator outputs zero and freezes its plan clock
  /nav_spin     (std_msgs/Bool)  navigator spins in place
  /mission_done (std_msgs/Bool)  frontier explorer stops sending goals

Rules:
  - Stop sign: stop for 5 s, then ignore stop signs for 8 s so we can drive past it.
  - Pedestrian (a person detection): stop and wait until no person has been seen
    for `person_clear_time` seconds, i.e. they have left the road.
  - Reindeer (seen as "teddy bear"): after `reindeer_confirm_count` detections in a
    row, spin 3 full turns, then stop for good. Nothing else is acted on after that.
  - Something seen as a stop sign is not also a person or a reindeer: while a stop
    sign has been seen in the last `stop_sign_exclusive_time` seconds, person and
    reindeer detections are ignored.
"""

import math

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool

from asl_tb3_msgs.msg import TurtleBotState


EXPLORE = "EXPLORE"
STOP_SIGN = "STOP_SIGN"
WAIT_PEDESTRIAN = "WAIT_PEDESTRIAN"
CELEBRATE = "CELEBRATE"
DONE = "DONE"


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


class MissionManager(Node):
    def __init__(self):
        super().__init__("mission_manager")

        self.declare_parameter("stop_duration", 5.0)          # [s] stop at a stop sign
        self.declare_parameter("stop_cooldown", 8.0)          # [s] ignore stop signs after resuming
        self.declare_parameter("person_clear_time", 2.0)      # [s] no person seen -> they have left
        self.declare_parameter("reindeer_confirm_count", 5)   # detections in a row to confirm
        self.declare_parameter("spin_turns", 3.0)             # full rotations when the reindeer is found
        self.declare_parameter("stop_sign_exclusive_time", 0.5)  # [s] ignore person/reindeer after a stop sign

        self.mode = EXPLORE
        self.stop_until = 0.0          # [s] end of the current stop-sign stop
        self.stop_ignore_until = 0.0   # [s] end of the stop-sign cooldown
        self.last_person_time = None   # [s] last time a person was detected
        self.last_stop_sign_seen = None  # [s] last time any stop sign was detected
        self.reindeer_streak = 0
        self.spin_total = 0.0          # [rad] rotation so far while celebrating
        self.last_theta = None

        self.pause_pub = self.create_publisher(Bool, "/nav_pause", 10)
        self.spin_pub = self.create_publisher(Bool, "/nav_spin", 10)
        self.done_pub = self.create_publisher(Bool, "/mission_done", 10)

        self.create_subscription(Bool, "/stop_sign_bool", self.stop_sign_callback, 10)
        self.create_subscription(Bool, "/person_bool", self.person_callback, 10)
        self.create_subscription(Bool, "/reindeer_bool", self.reindeer_callback, 10)
        self.create_subscription(TurtleBotState, "/state", self.state_callback, 10)

        self.create_timer(0.1, self.tick)
        self.get_logger().info("Mission manager ready.")

    # ------------------------------------------------------------------ #
    def now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def param(self, name):
        return self.get_parameter(name).value

    def finished_or_celebrating(self) -> bool:
        return self.mode in (CELEBRATE, DONE)

    # ------------------------------------------------------------------ #
    # Detector callbacks
    # ------------------------------------------------------------------ #
    def stop_sign_seen_recently(self) -> bool:
        """True if a stop sign was detected in the last stop_sign_exclusive_time seconds:
        whatever the other detectors see then is the stop sign, not a person or reindeer."""
        return (self.last_stop_sign_seen is not None and
                self.now_sec() - self.last_stop_sign_seen
                <= float(self.param("stop_sign_exclusive_time")))

    def stop_sign_callback(self, msg: Bool):
        if msg.data:
            self.last_stop_sign_seen = self.now_sec()
        if not msg.data or self.finished_or_celebrating():
            return
        now = self.now_sec()
        if now < self.stop_ignore_until:
            return   # still stopped for this sign, or in the cooldown after it
        duration = float(self.param("stop_duration"))
        self.stop_until = now + duration
        self.stop_ignore_until = now + duration + float(self.param("stop_cooldown"))
        self.get_logger().info(f"Stop sign: stopping for {duration:.0f} s.")

    def person_callback(self, msg: Bool):
        if msg.data and not self.finished_or_celebrating() and not self.stop_sign_seen_recently():
            self.last_person_time = self.now_sec()

    def reindeer_callback(self, msg: Bool):
        if self.finished_or_celebrating():
            return
        seen = msg.data and not self.stop_sign_seen_recently()
        self.reindeer_streak = self.reindeer_streak + 1 if seen else 0
        if self.reindeer_streak >= int(self.param("reindeer_confirm_count")):
            self.set_mode(CELEBRATE)
            self.spin_total = 0.0
            self.last_theta = None
            self.get_logger().info("Found Rudolph! Spinning to celebrate.")

    def state_callback(self, msg: TurtleBotState):
        if self.mode != CELEBRATE:
            return
        # Add up the heading change (wrapped) instead of timing the spin:
        # acceleration and command clipping would make a timer inaccurate.
        if self.last_theta is not None:
            self.spin_total += abs(wrap_angle(msg.theta - self.last_theta))
        self.last_theta = msg.theta
        if self.spin_total >= float(self.param("spin_turns")) * 2.0 * math.pi:
            self.set_mode(DONE)
            self.get_logger().info("Celebration finished. Mission done.")

    # ------------------------------------------------------------------ #
    def set_mode(self, mode: str):
        if mode != self.mode:
            self.get_logger().info(f"Mode: {self.mode} -> {mode}")
            self.mode = mode

    def tick(self):
        if not self.finished_or_celebrating():
            now = self.now_sec()
            person_present = (self.last_person_time is not None and
                              now - self.last_person_time < float(self.param("person_clear_time")))
            # A pedestrian takes priority over a stop sign; if both apply, we
            # resume only when both are over.
            if person_present:
                self.set_mode(WAIT_PEDESTRIAN)
            elif now < self.stop_until:
                self.set_mode(STOP_SIGN)
            else:
                self.set_mode(EXPLORE)

        self.pause_pub.publish(Bool(data=self.mode != EXPLORE))
        self.spin_pub.publish(Bool(data=self.mode == CELEBRATE))
        self.done_pub.publish(Bool(data=self.mode == DONE))


def main():
    rclpy.init()
    node = MissionManager()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
