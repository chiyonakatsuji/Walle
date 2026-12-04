#!/usr/bin/env python3

import numpy as np
import rclpy

from asl_tb3_lib.control import BaseHeadingController
from asl_tb3_lib.math_utils import wrap_angle
from asl_tb3_msgs.msg import TurtleBotControl, TurtleBotState
from std_msgs.msg import Bool


class HeadingController(BaseHeadingController):
    """Rotate toward the goal heading using wrapped proportional error."""

    def __init__(self) -> None:
        super().__init__()
        self.declare_parameter("kp", 2.0)
        #self.kp = 2.0
        # Obey the mission manager's stop (stop sign / pedestrian): send zero while paused.
        self.paused = False
        self.create_subscription(Bool, "/nav_pause", self.pause_callback, 10)

    def pause_callback(self, msg: Bool):
        self.paused = bool(msg.data)

    def can_compute_control(self) -> bool:
        # False -> BaseController publishes zero velocity.
        return not self.paused and super().can_compute_control()
    
    @property
    def kp(self) -> float:
        return self.get_parameter("kp").value

    def compute_control_with_goal(
    self, state: TurtleBotState, goal: TurtleBotState
    ) -> TurtleBotControl:
        err = wrap_angle(goal.theta - state.theta)
        control = TurtleBotControl()
        control.omega = float(np.multiply(self.kp, err))
        return control


if __name__ == "__main__":
    rclpy.init()
    node = HeadingController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()

