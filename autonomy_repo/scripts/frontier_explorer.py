#!/usr/bin/env python3
"""
Frontier exploration node for the AA174A TurtleBot stack.

Data flow:
  /map   (nav_msgs/OccupancyGrid)    --> map_callback         --> self.occupancy
  /state (asl_tb3_msgs/TurtleBotState) --> state_callback     --> self.state
  /nav_success (std_msgs/Bool)       --> nav_success_callback --> choose next frontier
  /mission_done (std_msgs/Bool)      --> mission_done_callback --> stop exploring (reindeer found)
  /cmd_nav (asl_tb3_msgs/TurtleBotState) <-- goal for the navigator

Exploration loop:
  1. Wait until we have both a map and a robot pose, then send the first goal.
  2. When the navigator reports success, pick the next-closest frontier.
  3. When the navigator reports failure, blacklist that goal and try another.
     A goal not reached within `goal_timeout` seconds is treated as failed too.
  4. Only goals the navigator can actually reach are sent: the explorer builds the
     same safety-margin map the navigator plans on and keeps goals in the free
     space connected to the robot (see reachable_mask). Frontiers inside a wall's
     margin, in the lidar shadow right behind an object, or past a gap too narrow
     for the robot are skipped instead of failing one after another.
  5. When no frontiers remain, visit free space the lidar has seen but the robot
     hasn't been near yet (the camera sees much less than the lidar, so a reindeer
     or stop sign could be in an area that is mapped but never looked at).
     "Visited" means within `visit_radius` of somewhere the robot has been.
  6. When everything is mapped and visited and the reindeer still hasn't been found,
     forget the visited places and sweep the free space again. Exploration only ends
     when mission_manager reports the mission is done (reindeer found), or, if
     `give_up_time` > 0, after that many seconds without any goal to go to.

Stopping for stop signs and pedestrians is handled by mission_manager.py, which
pauses the navigator; the navigator then resumes its own plan, so this node
does not need to resend anything.
"""

import numpy as np
import rclpy
from rclpy.node import Node
from scipy.ndimage import label
from scipy.signal import convolve2d

from std_msgs.msg import Bool
from nav_msgs.msg import OccupancyGrid
from asl_tb3_msgs.msg import TurtleBotState
from asl_tb3_lib.grids import StochOccupancyGrid2D   # VERIFY: same import as the base navigator

class FrontierExplorer(Node):
    def __init__(self):
        super().__init__("frontier_explorer")

        # ---------------- Tunable parameters ----------------
        self.declare_parameter("window_size", 13)            # side length of heuristic window (cells)
        self.declare_parameter("unknown_frac_min", 0.2)      # rule 1
        self.declare_parameter("unoccupied_frac_min", 0.3)   # rule 3
        self.declare_parameter("occupied_frac_max", 0.1)     # rule 2: a few obstacle cells allowed (doorways, walls)
        self.declare_parameter("occupied_thresh", 0.5)       # prob >= this counts as occupied
        self.declare_parameter("blacklist_radius", 0.3)      # [m] skip frontiers near failed goals
        self.declare_parameter("blacklist_timeout", 30.0)    # [s] failed goals become eligible again
        self.declare_parameter("min_goal_dist", 0.4)         # [m] skip frontiers too close to plan a path to
        self.declare_parameter("retry_period", 2.0)          # [s] how often to look again when out of frontiers
        self.declare_parameter("give_up_time", 0.0)          # [s] no goal to go to for this long -> finished; 0 = never (keep looking for the reindeer)
        self.declare_parameter("goal_timeout", 90.0)         # [s] goal not reached in this long (pauses excluded) -> treat as failed
        self.declare_parameter("heading_weight", 0.4)        # [m/rad] on start, prefer frontiers ahead
        self.declare_parameter("visit_radius", 1.0)          # [m] free space this close to the robot's path counts as visited
        self.declare_parameter("visit_spacing", 0.5)         # [m] spacing of candidate points when visiting free space
        self.declare_parameter("visit_record_step", 0.2)     # [m] record the robot's position every this far

        # ---------------- State ----------------
        self.occupancy = None
        self.state = None
        self.started = False
        self.finished = False
        self.failed_goals = []      # list of (np.array([x, y]), time failed [s]) the planner could not reach
        self.current_goal = None
        self.goal_age = 0.0         # [s] time spent on the current goal, not counting pauses
        self.waiting_since = None   # [s] when we first ran out of frontiers since the last goal reached
        self.paused = False         # mission_manager has paused the navigator
        self.last_retry_tick = None
        self.visited_points = []    # robot positions (x, y) recorded every visit_record_step

        # ---------------- ROS interfaces ----------------
        self.cmd_nav_pub = self.create_publisher(TurtleBotState, "/cmd_nav", 10)
        self.create_subscription(TurtleBotState, "/state", self.state_callback, 10)
        self.create_subscription(OccupancyGrid, "/map", self.map_callback, 10)
        self.create_subscription(Bool, "/nav_success", self.nav_success_callback, 10)
        self.create_subscription(Bool, "/mission_done", self.mission_done_callback, 10)
        self.create_subscription(Bool, "/nav_pause", self.pause_callback, 10)

        # Checks once per second whether we can start (map + pose both received).
        self.start_timer = self.create_timer(1.0, self.try_start)
        # While out of frontiers, look again periodically as the map fills in.
        self.retry_timer = self.create_timer(
            float(self.get_parameter("retry_period").value), self.retry_tick)

        self.get_logger().info("Frontier explorer ready, waiting for /map and /state ...")

    # ================================================================== #
    # Callbacks
    # ================================================================== #
    def now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def state_callback(self, msg: TurtleBotState):
        self.state = msg
        xy = np.array([msg.x, msg.y])
        step = float(self.get_parameter("visit_record_step").value)
        if not self.visited_points or np.linalg.norm(xy - self.visited_points[-1]) >= step:
            self.visited_points.append(xy)

    def pause_callback(self, msg: Bool):
        self.paused = bool(msg.data)

    def map_callback(self, msg: OccupancyGrid):
        # VERIFY: argument names match how the base navigator constructs this object.
        self.occupancy = StochOccupancyGrid2D(
            resolution=msg.info.resolution,
            size_xy=np.array([msg.info.width, msg.info.height]),
            origin_xy=np.array([msg.info.origin.position.x, msg.info.origin.position.y]),
            window_size=9,
            probs=msg.data,
        )

    def try_start(self):
        if self.started:
            return
        if self.occupancy is None or self.state is None:
            return
        self.started = True
        self.start_timer.cancel()
        self.get_logger().info("Map and pose received, starting exploration.")
        self.send_next_goal(prefer_ahead=True)

    def mission_done_callback(self, msg: Bool):
        if msg.data and not self.finished:
            self.finished = True
            self.current_goal = None
            self.get_logger().info("Mission done (reindeer found): no more exploration goals.")

    def nav_success_callback(self, msg: Bool):
        if not self.started or self.finished:
            return

        if msg.data:
            self.get_logger().info("Reached frontier goal.")
            self.waiting_since = None   # progress: restart the give-up clock
        else:
            self.blacklist_current_goal("Planning failed")

        self.send_next_goal()

    def blacklist_current_goal(self, reason):
        """Skip the current goal for a while (it may only be blocked temporarily,
        e.g. by a person the lidar mapped as an obstacle)."""
        if self.current_goal is None:
            return
        self.failed_goals.append((self.current_goal.copy(), self.now_sec()))
        self.get_logger().warn(
            f"{reason} for ({self.current_goal[0]:.2f}, {self.current_goal[1]:.2f}), "
            f"blacklisting it ({len(self.failed_goals)} total)."
        )
        self.current_goal = None

    # ================================================================== #
    # Exploration logic (ported from HW4 Problem 2)
    # ================================================================== #
    def scaled_probs(self):
        """Map cells as -1 (unknown) or 0..1 occupancy probability."""
        probs = np.array(self.occupancy.probs, dtype=float)
        # ROS OccupancyGrid uses -1 (unknown) and 0..100 (known). The notebook used 0..1.
        # Rescale known cells to 0..1 so the same thresholds work in both places.
        if probs.max() > 1.0:
            known = probs >= 0
            probs[known] = probs[known] / 100.0
        return probs

    def explore(self):
        """Return frontier states, shape (N, 2), in (x, y) world coordinates."""
        occupancy = self.occupancy
        window_size = int(self.get_parameter("window_size").value)
        unknown_frac_min = float(self.get_parameter("unknown_frac_min").value)
        unoccupied_frac_min = float(self.get_parameter("unoccupied_frac_min").value)
        occupied_frac_max = float(self.get_parameter("occupied_frac_max").value)
        occ_thresh = float(self.get_parameter("occupied_thresh").value)

        probs = self.scaled_probs()

        unknown = (probs == -1).astype(float)
        occupied = (probs >= occ_thresh).astype(float)
        unoccupied = ((probs >= 0) & (probs < occ_thresh)).astype(float)

        kernel = np.ones((window_size, window_size))
        unknown_count = convolve2d(unknown, kernel, mode="same")
        occupied_count = convolve2d(occupied, kernel, mode="same")
        unoccupied_count = convolve2d(unoccupied, kernel, mode="same")

        unknown_frac = unknown_count / window_size**2
        occupied_frac = occupied_count / window_size**2
        unoccupied_frac = unoccupied_count / window_size**2

        frontier_mask = (
            (unknown_frac >= unknown_frac_min)
            & (occupied_frac <= occupied_frac_max)
            & (unoccupied_frac >= unoccupied_frac_min)
            & (unoccupied == 1)          # the cell itself must be known free
        )

        frontier_grid = np.argwhere(frontier_mask)[:, ::-1]   # (row, col) -> (x, y)
        if len(frontier_grid) == 0:
            return np.zeros((0, 2))

        frontier_states = occupancy.grid2state(frontier_grid)
        return np.asarray(frontier_states).reshape(-1, 2)

    def unvisited_free_space(self):
        """Return points, shape (N, 2), in known free space that the robot hasn't been
        within visit_radius of, on a grid visit_spacing apart."""
        occupancy = self.occupancy
        probs = self.scaled_probs()
        occ_thresh = float(self.get_parameter("occupied_thresh").value)
        res = float(occupancy.resolution)
        height, width = probs.shape

        # Mark every cell within visit_radius of a recorded robot position as visited.
        visited = np.zeros((height, width), dtype=bool)
        r = int(np.ceil(float(self.get_parameter("visit_radius").value) / res))
        dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
        disk = dx**2 + dy**2 <= r**2
        for xy in self.visited_points:
            gx, gy = np.asarray(occupancy.state2grid(xy)).reshape(-1)[:2].astype(int)
            x0, x1 = max(gx - r, 0), min(gx + r + 1, width)
            y0, y1 = max(gy - r, 0), min(gy + r + 1, height)
            if x0 >= x1 or y0 >= y1:
                continue
            visited[y0:y1, x0:x1] |= disk[y0 - (gy - r):y1 - (gy - r), x0 - (gx - r):x1 - (gx - r)]

        # Candidate cells on a coarse grid: known free and not visited.
        step = max(1, int(round(float(self.get_parameter("visit_spacing").value) / res)))
        sub = np.zeros((height, width), dtype=bool)
        sub[::step, ::step] = True
        free = (probs >= 0) & (probs < occ_thresh)
        cells = np.argwhere(sub & free & ~visited)[:, ::-1]   # (row, col) -> (x, y)
        if len(cells) == 0:
            return np.zeros((0, 2))
        return np.asarray(occupancy.grid2state(cells)).reshape(-1, 2)

    def reachable_mask(self, current_xy):
        """Map cells (rows = y, cols = x) the navigator can plan a path to from the robot,
        or None if that can't be worked out (the robot itself is inside a safety margin;
        the navigator backs up then).

        A cell counts if it is outside every obstacle's safety margin (the same test as
        the navigator's occupancy.is_free: the window around it must be < thresh
        likely to hold an obstacle), it has been seen (the navigator doesn't plan
        through unknown space, except right next to the robot), and it connects to
        the robot through such cells."""
        occupancy = self.occupancy
        probs = np.asarray(occupancy.probs, dtype=float)
        res = float(occupancy.resolution)

        # Safety margin: is_free tests 1 - prod(1 - p) < thresh over a k x k window,
        # i.e. sum(log(1 - p)) > log(1 - thresh). Unknown (-1) counts as p = 0, as there.
        p = np.clip(probs, 0.0, 100.0) / 100.0
        log_free = np.log(np.clip(1.0 - p, 1e-9, 1.0))
        k = int(occupancy.window_size)
        thresh = float(getattr(occupancy, "thresh", 0.5))
        outside_margin = convolve2d(log_free, np.ones((k, k)), mode="same") > np.log(1.0 - thresh)

        # Unknown space is only allowed close to the robot (navigator: 0.3 m).
        height, width = probs.shape
        ys, xs = np.mgrid[0:height, 0:width]
        gx, gy = np.asarray(occupancy.state2grid(current_xy)).reshape(-1)[:2].astype(int)
        dist = np.hypot(xs - gx, ys - gy) * res
        passable = outside_margin & ((probs >= 0) | (dist <= 0.3))

        # Connected regions (diagonal moves allowed, as in A*); the robot's region is
        # the one containing a passable cell next to it.
        regions, _ = label(passable, structure=np.ones((3, 3)))
        start_regions = np.unique(regions[(dist <= 0.15) & passable])
        start_regions = start_regions[start_regions > 0]
        if len(start_regions) == 0:
            return None
        return np.isin(regions, start_regions)

    def keep_reachable(self, points, reachable):
        """Points whose map cell is in `reachable`; if that is None, those outside the
        safety margin."""
        if len(points) == 0:
            return points
        if reachable is None:
            return points[[bool(self.occupancy.is_free(p)) for p in points]].reshape(-1, 2)
        cells = np.array([np.asarray(self.occupancy.state2grid(p)).reshape(-1)[:2] for p in points]).astype(int)
        height, width = reachable.shape
        inside = (cells[:, 0] >= 0) & (cells[:, 0] < width) & (cells[:, 1] >= 0) & (cells[:, 1] < height)
        keep = np.zeros(len(points), dtype=bool)
        keep[inside] = reachable[cells[inside, 1], cells[inside, 0]]
        return points[keep]

    def filter_frontiers(self, frontier_states, current_xy):
        """Drop frontiers near recently failed goals or too close to the robot."""
        keep = np.ones(len(frontier_states), dtype=bool)

        # Forget failures older than blacklist_timeout.
        timeout = float(self.get_parameter("blacklist_timeout").value)
        now = self.now_sec()
        self.failed_goals = [(xy, t) for xy, t in self.failed_goals if now - t < timeout]

        blacklist_radius = float(self.get_parameter("blacklist_radius").value)
        for bad, _ in self.failed_goals:
            keep &= np.linalg.norm(frontier_states - bad, axis=1) > blacklist_radius

        min_goal_dist = float(self.get_parameter("min_goal_dist").value)
        keep &= np.linalg.norm(frontier_states - current_xy, axis=1) > min_goal_dist

        return frontier_states[keep]

    def handle_no_frontiers(self):
        """No goal to go to: clear the blacklist and retry later. Only give up if
        give_up_time > 0 and we have had nothing to do for that long."""
        now = self.now_sec()
        if self.waiting_since is None:
            self.waiting_since = now
        give_up = float(self.get_parameter("give_up_time").value)
        if give_up > 0 and now - self.waiting_since >= give_up:
            self.finished = True
            self.get_logger().info(
                f"Finished exploring (no reachable goal for {give_up:.0f} s).")
            return
        if self.failed_goals:
            self.get_logger().info(
                f"No usable frontiers or unvisited free space; clearing "
                f"{len(self.failed_goals)} blacklisted goals and retrying.")
            self.failed_goals = []
        else:
            self.get_logger().info(
                "No usable frontiers or unvisited free space right now; retrying as the map updates.")

    def retry_tick(self):
        now = self.now_sec()
        dt = 0.0 if self.last_retry_tick is None else now - self.last_retry_tick
        self.last_retry_tick = now
        if not self.started or self.finished:
            return
        if self.paused:
            # Time stopped for a stop sign or pedestrian doesn't count toward giving up
            # or toward the goal timeout.
            if self.waiting_since is not None:
                self.waiting_since += dt
            return
        if self.current_goal is not None:
            # A goal that is taking far too long (the robot keeps replanning, or the
            # navigator never answered) is dropped so exploration keeps going.
            self.goal_age += dt
            if self.goal_age >= float(self.get_parameter("goal_timeout").value):
                self.blacklist_current_goal("Goal not reached in time")
                self.send_next_goal()
            return
        self.send_next_goal()

    def send_next_goal(self, prefer_ahead=False):
        """Send the closest frontier to the navigator. With prefer_ahead (used when
        exploration starts), frontiers that need a big turn
        are penalized so the robot heads off in the direction it already faces."""
        if self.finished or self.occupancy is None or self.state is None:
            return

        current_xy = np.array([self.state.x, self.state.y])
        reachable = self.reachable_mask(current_xy)

        def candidates(points):
            return self.keep_reachable(self.filter_frontiers(points, current_xy), reachable)

        frontier_states = candidates(self.explore())
        kind = "frontier"

        if len(frontier_states) == 0:
            # Everything reachable is mapped: go look at free space the robot hasn't been near.
            frontier_states = candidates(self.unvisited_free_space())
            kind = "unvisited free space"
            prefer_ahead = False

        if len(frontier_states) == 0 and len(self.visited_points) > 1:
            # Mapped and visited everywhere, but the reindeer hasn't been found:
            # forget where we have been and sweep the free space again.
            self.get_logger().info(
                "Everything reachable is mapped and visited, but the reindeer hasn't been "
                "found: starting another sweep of the free space.")
            self.visited_points = [current_xy]
            frontier_states = candidates(self.unvisited_free_space())
            kind = "free space (new sweep)"

        if len(frontier_states) == 0:
            self.current_goal = None
            self.handle_no_frontiers()
            return

        distances = np.linalg.norm(frontier_states - current_xy, axis=1)
        cost = distances
        if prefer_ahead:
            offsets = frontier_states - current_xy
            bearings = np.arctan2(offsets[:, 1], offsets[:, 0])
            turn = np.abs(np.arctan2(np.sin(bearings - self.state.theta),
                                     np.cos(bearings - self.state.theta)))
            cost = distances + float(self.get_parameter("heading_weight").value) * turn
        best = int(np.argmin(cost))
        goal_xy = frontier_states[best]
        self.current_goal = goal_xy
        self.goal_age = 0.0
        self.waiting_since = None

        goal = TurtleBotState()
        goal.x = float(goal_xy[0])
        goal.y = float(goal_xy[1])
        # Face the direction we are driving, so the camera/lidar points toward new space.
        goal.theta = float(np.arctan2(goal_xy[1] - current_xy[1], goal_xy[0] - current_xy[0]))
        self.cmd_nav_pub.publish(goal)

        self.get_logger().info(
            f"New {kind} goal: ({goal.x:.2f}, {goal.y:.2f}), "
            f"{distances[best]:.2f} m away, {len(frontier_states)} candidates."
        )


def main(args=None):
    rclpy.init(args=args)
    node = FrontierExplorer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()