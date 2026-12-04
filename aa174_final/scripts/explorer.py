#!/usr/bin/env python3
"""Explorer / mission node ("the brain").

Every 0.1 s it:
  1. reads the latest detections (stop sign, person, reindeer) from the perception node,
     and only believes one after it was seen ``min_hits`` times within ``hit_window`` s
     (one bad camera frame should not stop the robot);
  2. asks the Mission state machine (aa174_final/mission.py) what to do: "go", "stop" or "spin",
     and sends that to the navigator on /mission_cmd;
  3. while exploring, picks the closest frontier (edge between known free space and unknown
     space) and sends it to the navigator on /cmd_nav;
  4. when there is nothing left to map but Rudolph was not seen (the lidar sees ~3.5 m,
     the camera only recognises him up close), SEARCH: drive to known free places the robot
     has not been near yet and turn around once at each;
  5. after Rudolph is found (extra feature), sends the starting pose as the goal so the robot
     brings him home.

Goals that fail (planner says no, or we take longer than ``goal_timeout`` s) are blacklisted
so we never get stuck retrying the same unreachable spot.
When there are no frontiers left it prints "Finished exploring".
"""
import collections
import math
import typing as T

import numpy as np
import rclpy
from scipy import ndimage
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Bool, String

from asl_tb3_lib.grids import StochOccupancyGrid2D
from asl_tb3_msgs.msg import TurtleBotState

from aa174_final import mission as M
from aa174_final.frontier import choose_frontier, frontier_points


class Debouncer:
    """True only if the detector said True at least ``min_hits`` times in the last ``window`` s."""

    def __init__(self, min_hits: int, window: float) -> None:
        self.min_hits = min_hits
        self.window = window
        self.hits: T.Deque[float] = collections.deque()

    def add(self, now: float, value: bool) -> None:
        if value:
            self.hits.append(now)

    def active(self, now: float) -> bool:
        while self.hits and now - self.hits[0] > self.window:
            self.hits.popleft()
        return len(self.hits) >= self.min_hits


class Explorer(Node):
    def __init__(self) -> None:
        super().__init__("frontier_explorer")

        # ---- parameters (all can be changed from the launch file or `ros2 param set`) ----
        p = self.declare_parameter
        p("occupancy_window", 7)          # same as the navigator's occupancy_window (hard wall clearance)
        p("min_unknown_region", 20)       # [cells] ignore smaller unknown holes in the map
        p("min_cluster", 4)               # [cells] ignore smaller frontier pieces
        p("min_frontier_distance", 0.25)  # [m] ignore frontiers under the robot
        p("blacklist_radius", 0.4)        # [m]
        p("goal_timeout", 45.0)           # [s] give up on a goal after this long
        p("goal_check_period", 2.0)       # [s] how often to check the goal is still a frontier
        p("max_recoveries", 3)            # times we forgive a streak of instant planner failures
        p("finish_wait", 3.0)             # [s] no target for this long (map refreshed) before we give up
        p("max_blacklist_resets", 2)      # before giving up, forget failed goals and retry (this many times)
        p("min_hits", 2)                  # detection debouncing
        p("hit_window", 1.0)              # [s]
        p("stop_time", 6.0)               # [s] spec says at least 5 s
        p("sign_cooldown", 10.0)          # [s] ignore stop signs after a stop
        p("pedestrian_clear_time", 2.0)   # [s] nobody seen for this long -> go
        p("spin_speed", 0.4)              # [rad/s] must match the navigator's spin_speed
        p("spin_turns", 1.0)
        p("return_home", True)            # extra feature
        p("search", True)                 # search phase after the map is complete
        p("search_radius", 0.8)           # [m] places farther than this from our path get visited
        p("search_spacing", 0.25)         # [m] spacing of candidate search points
        p("home_max_failures", 30)        # planner failures in a row (robot not moving) before we stop trying to get home

        gp = lambda name: self.get_parameter(name).value  # noqa: E731
        self.mission = M.Mission(
            stop_time=gp("stop_time"),
            sign_cooldown=gp("sign_cooldown"),
            pedestrian_clear_time=gp("pedestrian_clear_time"),
            spin_speed=gp("spin_speed"),
            spin_turns=gp("spin_turns"),
            return_home=gp("return_home"),
            search=gp("search"),
        )
        self.det = {k: Debouncer(gp("min_hits"), gp("hit_window"))
                    for k in ("stop_sign", "person", "reindeer")}

        self.state: T.Optional[TurtleBotState] = None
        self.home: T.Optional[TurtleBotState] = None
        self.map_msg: T.Optional[OccupancyGrid] = None
        self.goal: T.Optional[np.ndarray] = None
        self.goal_kind = ""               # "frontier" or "home"
        self.goal_sent_at = 0.0
        self.last_goal_check = 0.0
        self.need_new_goal = True
        self.blacklist: T.List[np.ndarray] = []
        self.quick_fails = 0              # planner failures in a row, each right after a new goal
        self.recoveries = 0               # how many times we un-blacklisted such a streak
        self.wait_until = 0.0
        self.none_since: T.Optional[float] = None   # when we first found no target
        self.blacklist_resets = 0
        self.visited: T.List[np.ndarray] = []   # where the robot has been (for the search phase)
        self.home_fails = 0                       # failed plans home since the robot last moved
        self.home_fail_pos: T.Optional[np.ndarray] = None
        self.log_printed = 0

        # ---- ROS I/O ----
        self.create_subscription(TurtleBotState, "/state", self.state_cb, 10)
        self.create_subscription(OccupancyGrid, "/map", self.map_cb, 10)
        self.create_subscription(Bool, "/nav_success", self.nav_success_cb, 10)
        for key in self.det:
            self.create_subscription(Bool, f"/detector/{key}",
                                     lambda msg, k=key: self.det[k].add(self.now(), msg.data), 10)
        self.cmd_nav_pub = self.create_publisher(TurtleBotState, "/cmd_nav", 10)
        self.mission_cmd_pub = self.create_publisher(String, "/mission_cmd", 10)
        self.status_pub = self.create_publisher(String, "/mission_status", 10)
        self.reindeer_pub = self.create_publisher(Bool, "/reindeer_found", 10)
        self.create_timer(0.1, self.tick)
        self.get_logger().info("Explorer ready: looking for Rudolph")

    # ---- helpers -----------------------------------------------------------
    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def state_cb(self, msg: TurtleBotState) -> None:
        self.state = msg
        here = np.array([msg.x, msg.y])
        if not self.visited or np.linalg.norm(self.visited[-1] - here) > 0.2:
            self.visited.append(here)
        if self.home is None:
            self.home = TurtleBotState(x=msg.x, y=msg.y, theta=msg.theta)
            self.get_logger().info(f"Home recorded at ({msg.x:.2f}, {msg.y:.2f})")

    def map_cb(self, msg: OccupancyGrid) -> None:
        self.map_msg = msg

    def occupancy(self) -> StochOccupancyGrid2D:
        m = self.map_msg
        return StochOccupancyGrid2D(
            resolution=m.info.resolution,
            size_xy=np.array([m.info.width, m.info.height]),
            origin_xy=np.array([m.info.origin.position.x, m.info.origin.position.y]),
            window_size=int(self.get_parameter("occupancy_window").value),
            probs=m.data,
        )

    def frontiers(self) -> np.ndarray:
        m = self.map_msg
        probs = np.reshape(np.asarray(m.data, dtype=float), (m.info.height, m.info.width))
        return frontier_points(
            probs, m.info.resolution, (m.info.origin.position.x, m.info.origin.position.y),
            min_unknown_region=self.get_parameter("min_unknown_region").value,
            min_cluster=self.get_parameter("min_cluster").value,
        )

    def send_goal(self, xy: T.Sequence[float], kind: str, theta: T.Optional[float] = None) -> None:
        if theta is None:  # face the direction we are driving in
            theta = math.atan2(xy[1] - self.state.y, xy[0] - self.state.x)
        self.goal = np.array([float(xy[0]), float(xy[1])])
        self.goal_kind = kind
        self.goal_sent_at = self.now()
        self.need_new_goal = False
        self.cmd_nav_pub.publish(TurtleBotState(x=float(xy[0]), y=float(xy[1]), theta=float(theta)))
        self.get_logger().info(f"New {kind} goal: ({xy[0]:.2f}, {xy[1]:.2f})")

    def fail_goal(self, reason: str, quick: bool = False) -> None:
        if self.goal is not None and self.goal_kind in ("frontier", "search"):
            self.blacklist.append(self.goal.copy())
            self.get_logger().warn(f"Giving up on {self.goal_kind} goal {self.goal.round(2)}: {reason}")
            # Several goals in a row failing instantly means the problem is where the ROBOT is
            # (e.g. it is squeezed against a wall), not the goals. Forgive those goals, wait a
            # moment for the map/pose to settle, and try again (at most max_recoveries times).
            self.quick_fails = self.quick_fails + 1 if quick else 0
            if self.quick_fails >= 3 and self.recoveries < self.get_parameter("max_recoveries").value:
                del self.blacklist[-self.quick_fails:]
                self.recoveries += 1
                self.quick_fails = 0
                self.wait_until = self.now() + 2.0
                self.get_logger().warn("Planner keeps failing from here: retrying those goals in 2 s")
        self.need_new_goal = True

    def nothing_left(self, now: float, what: str) -> bool:
        """Called when there is no target. Returns True only when we should really give up:
        the map gets a few seconds to refresh (SLAM publishes it every few seconds, e.g. right
        after a look-around), and goals that failed earlier get another chance, because the map
        may have changed since they failed."""
        if self.none_since is None:
            self.none_since = now
            return False
        if now - self.none_since < self.get_parameter("finish_wait").value:
            return False
        if self.blacklist and self.blacklist_resets < self.get_parameter("max_blacklist_resets").value:
            self.get_logger().info(f"No {what} left: retrying the {len(self.blacklist)} goals that failed before")
            self.blacklist.clear()
            self.blacklist_resets += 1
            self.none_since = None
            return False
        return True

    # ---- navigator feedback --------------------------------------------------
    def nav_success_cb(self, msg: Bool) -> None:
        if self.goal is None:
            return
        if msg.data:
            self.quick_fails = 0
            self.home_fails, self.home_fail_pos = 0, None
            if self.goal_kind == "home" and self.mission.state == M.RETURN_HOME:
                self.mission.home_reached(self.now())
            elif self.goal_kind == "search" and self.mission.state == M.SEARCH:
                self.visited.append(self.goal.copy())
                self.mission.start_look(self.now())
            self.need_new_goal = True
        elif self.mission.moving:
            # a planning failure while we are paused is just a side effect of the pause
            if self.goal_kind == "home" and self.mission.state == M.RETURN_HOME:
                self.home_failed()
            self.fail_goal("planner could not find a path",
                           quick=self.now() - self.goal_sent_at < 1.5)

    def home_failed(self) -> None:
        """Count failed plans home while the robot stays in the same place. Seen in Gazebo: SLAM
        jumped ~0.8 m, drew a wall across the street, and every plan home failed forever."""
        here = np.array([self.state.x, self.state.y])
        if self.home_fail_pos is None or np.linalg.norm(here - self.home_fail_pos) > 0.2:
            self.home_fail_pos, self.home_fails = here, 0
        self.home_fails += 1
        if self.home_fails >= self.get_parameter("home_max_failures").value:
            self.get_logger().warn(f"Could not plan a path home {self.home_fails} times in a row: stopping")
            self.mission.home_unreachable(self.now())
            self.print_mission_log()
            self.mission_cmd_pub.publish(String(data="stop"))

    # ---- main loop -------------------------------------------------------------
    def tick(self) -> None:
        if self.state is None:
            return
        now = self.now()

        prev_state = self.mission.state
        cmd = self.mission.update(now,
                                  stop_sign=self.det["stop_sign"].active(now),
                                  person=self.det["person"].active(now),
                                  reindeer=self.det["reindeer"].active(now))
        self.print_mission_log()
        if self.mission.state == M.CELEBRATE and prev_state != M.CELEBRATE:
            self.reindeer_pub.publish(Bool(data=True))

        self.mission_cmd_pub.publish(String(data=cmd))
        self.status_pub.publish(String(data=self.mission.state))

        if cmd != "go" or self.map_msg is None or now < self.wait_until:
            return
        # we are moving: keep the navigator busy
        if self.mission.state == M.RETURN_HOME:
            self.drive_home(now)
        elif self.mission.state == M.EXPLORE:
            self.explore(now)
        elif self.mission.state == M.SEARCH:
            self.search(now)

    def drive_home(self, now: float) -> None:
        # (re)send the home goal if we are not heading home yet, if planning failed,
        # or if it is taking too long; wait 1 s between retries
        retry = self.need_new_goal or now - self.goal_sent_at > self.get_parameter("goal_timeout").value
        if self.goal_kind != "home" or (retry and now - self.goal_sent_at > 1.0):
            self.send_goal((self.home.x, self.home.y), "home", theta=self.home.theta)

    def explore(self, now: float) -> None:
        if not self.need_new_goal and self.goal is not None:
            if now - self.goal_sent_at > self.get_parameter("goal_timeout").value:
                self.fail_goal("took too long")
            elif now - self.last_goal_check > self.get_parameter("goal_check_period").value:
                # if the area around our goal got mapped already, it is no longer worth going to
                self.last_goal_check = now
                pts = self.frontiers()
                if len(pts) == 0 or np.min(np.linalg.norm(pts - self.goal, axis=1)) > 0.3:
                    self.need_new_goal = True
        if not self.need_new_goal:
            return

        pts = self.frontiers()
        occ = self.occupancy()
        target = choose_frontier(
            pts, (self.state.x, self.state.y), self.blacklist,
            blacklist_radius=self.get_parameter("blacklist_radius").value,
            min_distance=self.get_parameter("min_frontier_distance").value,
            is_free=occ.is_free,
        )
        if target is None and not self.nothing_left(now, "frontiers"):
            return
        self.none_since = None
        if target is None:
            print("Finished exploring")
            self.get_logger().info("Finished exploring")
            self.mission.exploration_finished(now)
            self.print_mission_log()
            self.mission_cmd_pub.publish(String(data="stop"))
            return
        self.send_goal(target, "frontier")
        self.last_goal_check = now

    def search_points(self) -> np.ndarray:
        """Known-free places the robot can drive to that are far from everywhere it has been."""
        m = self.map_msg
        res = m.info.resolution
        probs = np.reshape(np.asarray(m.data, dtype=float), (m.info.height, m.info.width))
        # drivable = known free AND no wall within the planner's clearance window
        win = int(self.get_parameter("occupancy_window").value)
        near_wall = ndimage.maximum_filter(probs, size=win, mode="constant", cval=0.0) >= 50
        rows, cols = np.nonzero((probs >= 0) & (probs < 50) & ~near_wall)
        step = max(1, int(round(self.get_parameter("search_spacing").value / res)))
        keep = (rows % step == 0) | (cols % step == 0)   # thin out: grid lines every search_spacing
        rows, cols = rows[keep], cols[keep]
        pts = np.column_stack([cols * res + m.info.origin.position.x,
                               rows * res + m.info.origin.position.y])
        if len(pts) == 0 or not self.visited:
            return pts
        visited = np.array(self.visited)
        d = np.min(np.linalg.norm(pts[:, None, :] - visited[None, :, :], axis=2), axis=1)
        return pts[d > self.get_parameter("search_radius").value]

    def search(self, now: float) -> None:
        if not self.need_new_goal and self.goal is not None and self.goal_kind == "search":
            if now - self.goal_sent_at > self.get_parameter("goal_timeout").value:
                self.fail_goal("took too long")
            else:
                return
        target = choose_frontier(
            self.search_points(), (self.state.x, self.state.y), self.blacklist,
            blacklist_radius=self.get_parameter("blacklist_radius").value,
            min_distance=self.get_parameter("min_frontier_distance").value,
            is_free=self.occupancy().is_free,
        )
        if target is None and not self.nothing_left(now, "search points"):
            return
        self.none_since = None
        if target is None:
            self.mission.search_finished(now)
            self.print_mission_log()
            self.mission_cmd_pub.publish(String(data="stop"))
            return
        self.send_goal(target, "search")

    def print_mission_log(self) -> None:
        while self.log_printed < len(self.mission.log):
            line = self.mission.log[self.log_printed]
            self.log_printed += 1
            print(line, flush=True)
            self.get_logger().info(line)


def main() -> None:
    rclpy.init()
    node = Explorer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
