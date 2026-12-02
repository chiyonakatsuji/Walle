#!/usr/bin/env python3
"""Navigator node.

Built on the course's BaseNavigator (asl_tb3_lib), which already runs the
ALIGN -> TRACK -> PARK state machine, listens to /cmd_nav for goals, /map for the
occupancy grid, and publishes /nav_success. We fill in its three missing pieces:
  * compute_heading_control        -> turn in place (ALIGN and PARK modes)
  * compute_trajectory_tracking_control -> follow the smoothed path (TRACK mode)
  * compute_trajectory_plan        -> A* + cubic spline

Added for the final demo: the explorer can override us through /mission_cmd
(std_msgs/String): "go" (normal), "stop" (stand still), "spin" (turn in place,
used to celebrate finding Rudolph). When we go back to "go" we re-plan to the last
goal, because the old trajectory's clock kept running while we were stopped.
"""
import numpy as np
import rclpy
from std_msgs.msg import String

from asl_tb3_lib.grids import StochOccupancyGrid2D
from asl_tb3_lib.navigation import BaseNavigator, TrajectoryPlan
from asl_tb3_msgs.msg import TurtleBotControl, TurtleBotState

from aa174_final.control_laws import TrajectoryTracker, heading_control
from aa174_final.planning import plan_path


class Navigator(BaseNavigator):
    def __init__(self) -> None:
        super().__init__("navigator")
        self.declare_parameter("kp_heading", 2.0)
        self.declare_parameter("kp_track", 2.0)
        self.declare_parameter("kd_track", 2.0)
        self.declare_parameter("v_desired", 0.15)
        self.declare_parameter("spline_alpha", 0.05)
        self.declare_parameter("spin_speed", 0.4)
        # Wall clearance. A cell counts as "occupied" if there is a wall anywhere in a window of
        # this many cells around it (at 5 cm/cell: 7 -> +-0.15 m, 9 -> +-0.20 m).
        #  occupancy_window: hard limit, the robot never plans closer than this (TurtleBot radius
        #                    is ~0.105 m). The course default is 9; we use 7 so it fits through the
        #                    narrow streets of the project_city world.
        #  comfort_window:   preferred clearance; cells closer than this to a wall cost 5x more,
        #                    so paths stay in the middle of the street whenever possible.
        # If the robot scrapes walls on the real course, raise occupancy_window to 9.
        self.declare_parameter("occupancy_window", 7)
        self.declare_parameter("comfort_window", 11)
        self.comfort = None

        kp = self.get_parameter("kp_track").value
        kd = self.get_parameter("kd_track").value
        self.tracker = TrajectoryTracker(kpx=kp, kpy=kp, kdx=kd, kdy=kd)

        self.override = "go"
        self.create_subscription(String, "/mission_cmd", self.mission_cmd_callback, 10)

    # ---- override from the explorer -----------------------------------
    def mission_cmd_callback(self, msg: String) -> None:
        cmd = msg.data.strip().lower()
        if cmd not in ("go", "stop", "spin") or cmd == self.override:
            return
        self.get_logger().info(f"Mission command: {self.override} -> {cmd}")
        previous = self.override
        self.override = cmd
        if cmd != "go":
            self.stop()
        elif previous != "go" and self.goal is not None and self.is_planned:
            # trajectory time kept running while we were stopped: plan again from here
            self.is_planned = False
            self.replan(self.goal)

    def make_grid(self, msg, window: int) -> StochOccupancyGrid2D:
        return StochOccupancyGrid2D(
            resolution=msg.info.resolution,
            size_xy=np.array([msg.info.width, msg.info.height]),
            origin_xy=np.array([msg.info.origin.position.x, msg.info.origin.position.y]),
            window_size=int(window),
            probs=msg.data,
        )

    def map_callback(self, msg) -> None:
        """Same as BaseNavigator.map_callback, with our clearance settings."""
        self.occupancy = self.make_grid(msg, self.get_parameter("occupancy_window").value)
        self.comfort = self.make_grid(msg, self.get_parameter("comfort_window").value)
        if self.is_planned and not all(self.occupancy.is_free(s) for s in self.plan.path[1:]):
            self.is_planned = False
            self.replan(self.goal)

    def can_compute_control(self) -> bool:
        if self.override != "go":
            return True  # we still want to publish zero / spin commands
        return super().can_compute_control()

    def compute_control(self) -> TurtleBotControl:
        if self.override == "stop":
            return TurtleBotControl(v=0.0, omega=0.0)
        if self.override == "spin":
            return TurtleBotControl(v=0.0, omega=float(self.get_parameter("spin_speed").value))
        return super().compute_control()

    # ---- the three pieces BaseNavigator asks for --------------------------
    def compute_heading_control(self, state: TurtleBotState, goal: TurtleBotState) -> TurtleBotControl:
        om = heading_control(state.theta, goal.theta, self.get_parameter("kp_heading").value)
        return TurtleBotControl(v=0.0, omega=float(om))

    def compute_trajectory_tracking_control(self, state: TurtleBotState, plan: TrajectoryPlan,
                                            t: float) -> TurtleBotControl:
        self.tracker.v_max = self.v_max
        v, om = self.tracker.compute(state.x, state.y, state.theta, t,
                                     plan.path_x_spline, plan.path_y_spline)
        return TurtleBotControl(v=v, omega=om)

    def compute_trajectory_plan(self, state, goal, occupancy, resolution, horizon):
        result = plan_path(
            (state.x, state.y), (goal.x, goal.y), occupancy, resolution, horizon,
            v_desired=self.get_parameter("v_desired").value,
            spline_alpha=self.get_parameter("spline_alpha").value,
            bounds=(tuple(occupancy.origin_xy),
                    tuple(occupancy.origin_xy + occupancy.size_xy * occupancy.resolution)),
            comfort=self.comfort,
        )
        if result is None:
            return None
        path, x_spline, y_spline, duration = result
        self.tracker.reset()  # new plan: start the velocity integrator from zero
        return TrajectoryPlan(path=np.asarray(path), path_x_spline=x_spline,
                              path_y_spline=y_spline, duration=duration)


def main() -> None:
    rclpy.init()
    node = Navigator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.stop()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
