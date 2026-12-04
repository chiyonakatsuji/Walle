#!/usr/bin/env python3
"""HW2 navigation: A*, cubic-spline planning, and HW1 feedback controllers."""
import numpy as np
import rclpy
from scipy.interpolate import splev, splrep

from asl_tb3_lib.math_utils import wrap_angle
from asl_tb3_lib.navigation import BaseNavigator, TrajectoryPlan
from asl_tb3_msgs.msg import TurtleBotControl, TurtleBotState
from std_msgs.msg import Bool
import matplotlib.pyplot as plt
import matplotlib.patches as patches
#from utils import plot_line_segments

# Unknown map cells (value -1, grey in RViz) are treated as blocked, so plans only go
# through space the lidar has actually seen to be free. The exceptions are small
# circles around the start and the goal: the lidar can't see the floor right next to
# the robot, and a frontier goal sits at the edge of unknown space by definition.
UNKNOWN_OK_NEAR_START = 0.3   # [m]
UNKNOWN_OK_NEAR_GOAL = 0.15   # [m]


def cell_value(occupancy, x):
    """The map value of the cell containing x: -1 unknown, 0..100 occupancy, or None
    if x is off the map. Returns NotImplemented if the map doesn't expose its cells."""
    probs = getattr(occupancy, "probs", None)
    if probs is None or not hasattr(occupancy, "state2grid"):
        return NotImplemented
    probs = np.asarray(probs)
    if probs.ndim != 2:
        return NotImplemented
    grid = np.asarray(occupancy.state2grid(np.asarray(x, dtype=float))).reshape(-1)
    gx, gy = int(grid[0]), int(grid[1])
    if not (0 <= gy < probs.shape[0] and 0 <= gx < probs.shape[1]):
        return None
    return probs[gy, gx]


def is_known(occupancy, x):
    """True if the map cell containing x has been observed (is not -1).
    Treats x as known if the map doesn't expose its cells, so planning still works."""
    value = cell_value(occupancy, x)
    if value is NotImplemented:
        return True
    return value is not None and value >= 0


class AStar(object):
    """Represents a motion planning problem to be solved using A*"""

    def __init__(self, statespace_lo, statespace_hi, x_init, x_goal, occupancy, resolution=1):
        self.statespace_lo = statespace_lo         # state space lower bound (e.g., [-5, -5])
        self.statespace_hi = statespace_hi         # state space upper bound (e.g., [5, 5])
        self.occupancy = occupancy                 # occupancy grid (a DetOccupancyGrid2D object)
        self.resolution = resolution               # resolution of the discretization of state space (cell/m)
        self.x_offset = x_init                     
        self.x_init = self.snap_to_grid(x_init)    # initial state
        self.x_goal = self.snap_to_grid(x_goal)    # goal state

        self.closed_set = set()    # the set containing the states that have been visited
        self.open_set = set()      # the set containing the states that are condidate for future expension

        self.est_cost_through = {}  # dictionary of the estimated cost from start to goal passing through state (often called f score)
        self.cost_to_arrive = {}    # dictionary of the cost-to-arrive at state from start (often called g score)
        self.came_from = {}         # dictionary keeping track of each state's parent to reconstruct the path

        self.open_set.add(self.x_init)
        self.cost_to_arrive[self.x_init] = 0
        self.est_cost_through[self.x_init] = self.distance(self.x_init,self.x_goal)

        self.path = None        # the final path as a list of states

    def is_free(self, x):
        """
        Checks if a give state x is free, meaning it is inside the bounds of the map and
        is not inside any obstacle.
        Inputs:
            x: state tuple
        Output:
            Boolean True/False
        Hint: self.occupancy is a DetOccupancyGrid2D object, take a look at its methods for what might be
              useful here
        """
        ########## Code starts here ##########
        for i in range(len(x)):
            if x[i] < self.statespace_lo[i] or x[i] > self.statespace_hi[i]:
                return False
        if not self.occupancy.is_free(np.asarray(x, dtype=float)):
            return False
        # Don't plan through unknown space, except right around the start and goal.
        return (is_known(self.occupancy, x)
                or self.distance(x, self.x_init) <= UNKNOWN_OK_NEAR_START
                or self.distance(x, self.x_goal) <= UNKNOWN_OK_NEAR_GOAL)
        #raise NotImplementedError("is_free not implemented")
        ########## Code ends here ##########

    def distance(self, x1, x2):
        """
        Computes the Euclidean distance between two states.
        Inputs:
            x1: First state tuple
            x2: Second state tuple
        Output:
            Float Euclidean distance

        HINT: This should take one line. Tuples can be converted to numpy arrays using np.array().
        """
        ########## Code starts here ##########
        return np.linalg.norm(np.array(x1) - np.array(x2))
        #raise NotImplementedError("distance not implemented")
        ########## Code ends here ##########

    def snap_to_grid(self, x):
        """ Returns the closest point on a discrete state grid
        Input:
            x: tuple state
        Output:
            A tuple that represents the closest point to x on the discrete state grid
        """
        return (
            self.resolution * round((x[0] - self.x_offset[0]) / self.resolution) + self.x_offset[0],
            self.resolution * round((x[1] - self.x_offset[1]) / self.resolution) + self.x_offset[1],
        )

    def get_neighbors(self, x):
        """
        Gets the FREE neighbor states of a given state x. Assumes a motion model
        where we can move up, down, left, right, or along the diagonals by an
        amount equal to self.resolution.
        Input:
            x: tuple state
        Ouput:
            List of neighbors that are free, as a list of TUPLES

        HINTS: Use self.is_free to check whether a given state is indeed free.
               Use 
               (see above) to ensure that the neighbors
               you compute are actually on the discrete grid, i.e., if you were
               to compute neighbors by adding/subtracting self.resolution from x,
               numerical errors could creep in over the course of many additions
               and cause grid point equality checks to fail. To remedy this, you
               should make sure that every neighbor is snapped to the grid as it
               is computed.
        """
        neighbors = []
        ########## Code starts here ##########
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx==0 and dy==0:
                    continue
                candidate = self.snap_to_grid((x[0] + dx * self.resolution, 
                                              x[1] + dy*self.resolution))
                if self.is_free(candidate):
                    neighbors.append(candidate)
        #raise NotImplementedError("get_neighbors not implemented")
        ########## Code ends here ##########
        return neighbors

    def find_best_est_cost_through(self):
        """
        Gets the state in open_set that has the lowest est_cost_through
        Output: A tuple, the state found in open_set that has the lowest est_cost_through
        """
        return min(self.open_set, key=lambda x: self.est_cost_through[x])

    def reconstruct_path(self):
        """
        Use the came_from map to reconstruct a path from the initial location to
        the goal location
        Output:
            A list of tuples, which is a list of the states that go from start to goal
        """
        path = [self.x_goal]
        current = path[-1]
        while current != self.x_init:
            path.append(self.came_from[current])
            current = path[-1]
        return list(reversed(path))

    def plot_path(self, fig_num=0, show_init_label=True):
        """Plots the path found in self.path and the obstacles"""
        if not self.path:
            return

        self.occupancy.plot(fig_num)

        solution_path = np.asarray(self.path)
        plt.plot(solution_path[:,0],solution_path[:,1], color="green", linewidth=2, label="A* solution path", zorder=10)
        plt.scatter([self.x_init[0], self.x_goal[0]], [self.x_init[1], self.x_goal[1]], color="green", s=30, zorder=10)
        if show_init_label:
            plt.annotate(r"$x_{init}$", np.array(self.x_init) + np.array([.2, .2]), fontsize=16)
        plt.annotate(r"$x_{goal}$", np.array(self.x_goal) + np.array([.2, .2]), fontsize=16)
        plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.03), fancybox=True, ncol=3)

        plt.axis([0, self.occupancy.width, 0, self.occupancy.height])

    '''def plot_tree(self, point_size=15):
        plot_line_segments([(x, self.came_from[x]) for x in self.open_set if x != self.x_init], linewidth=1, color="blue", alpha=0.2)
        plot_line_segments([(x, self.came_from[x]) for x in self.closed_set if x != self.x_init], linewidth=1, color="blue", alpha=0.2)
        px = [x[0] for x in self.open_set | self.closed_set if x != self.x_init and x != self.x_goal]
        py = [x[1] for x in self.open_set | self.closed_set if x != self.x_init and x != self.x_goal]
        plt.scatter(px, py, color="blue", s=point_size, zorder=10, alpha=0.2)'''

    def solve(self):
        """
        Solves the planning problem using the A* search algorithm. It places
        the solution as a list of tuples (each representing a state) that go
        from self.x_init to self.x_goal inside the variable self.path
        Input:
            None
        Output:
            Boolean, True if a solution from x_init to x_goal was found

        HINTS:  We're representing the open and closed sets using python's built-in
                set() class. This allows easily adding and removing items using
                .add(item) and .remove(item) respectively, as well as checking for
                set membership efficiently using the syntax "if item in set".
        """
        ########## Code starts here ##########
        while len(self.open_set) > 0:
            x_current = self.find_best_est_cost_through()
            if x_current == self.x_goal:
                self.path = self.reconstruct_path()
                return True
            self.open_set.remove(x_current)
            self.closed_set.add(x_current)
            for x_neigh in self.get_neighbors(x_current):
                if x_neigh in self.closed_set:
                     continue 
                tentative_cost_to_arrive = self.cost_to_arrive[x_current] + self.distance(x_current, x_neigh)
                if x_neigh not in self.open_set:
                    self.open_set.add(x_neigh)
                elif tentative_cost_to_arrive > self.cost_to_arrive[x_neigh]:
                    continue
                self.came_from[x_neigh] = x_current
                self.cost_to_arrive[x_neigh] = tentative_cost_to_arrive
                self.est_cost_through[x_neigh] = tentative_cost_to_arrive + self.distance(x_neigh, self.x_goal)
        return False
        #raise NotImplementedError("solve not implemented")
        ########## Code ends here ##########

class DetOccupancyGrid2D(object):
    """
    A 2D state space grid with a set of rectangular obstacles. The grid is
    fully deterministic
    """
    def __init__(self, width, height, obstacles):
        self.width = width
        self.height = height
        self.obstacles = obstacles

    def is_free(self, x):
        """Verifies that point is not inside any obstacles by some margin"""
        for obs in self.obstacles:
            if x[0] >= obs[0][0] - self.width * .01 and \
               x[0] <= obs[1][0] + self.width * .01 and \
               x[1] >= obs[0][1] - self.height * .01 and \
               x[1] <= obs[1][1] + self.height * .01:
                return False
        return True

    def plot(self, fig_num=0):
        """Plots the space and its obstacles"""
        fig = plt.figure(fig_num)
        ax = fig.add_subplot(111, aspect='equal')
        for obs in self.obstacles:
            ax.add_patch(
            patches.Rectangle(
            obs[0],
            obs[1][0]-obs[0][0],
            obs[1][1]-obs[0][1],))
        ax.set(xlim=(0,self.width), ylim=(0,self.height))

def compute_smooth_plan(path, v_desired=0.15, spline_alpha=0.05) -> TrajectoryPlan:
    # Ensure path is a numpy array
    # path = np.asarray(AStar.path)

    # Compute and set the following variables:
    #   1. ts: 
    #      Compute an array of time stamps for each planned waypoint assuming some constant 
    #      velocity between waypoints. 
    #
    #   2. path_x_spline, path_y_spline:
    #      Fit cubic splines to the x and y coordinates of the path separately
    #      with respect to the computed time stamp array.
    #      Hint: Use scipy.interpolate.splrep
    
    ##### YOUR CODE STARTS HERE #####
    segment_lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    ts = np.concatenate(([0.0], np.cumsum(segment_lengths / v_desired)))
    path = np.array(path)
    path_x_spline = splrep(ts, path[:, 0], k=3, s=spline_alpha)
    path_y_spline = splrep(ts, path[:, 1], k=3, s=spline_alpha)
    ###### YOUR CODE END HERE ######
    
    return TrajectoryPlan(
        path=path,
        path_x_spline=path_x_spline,
        path_y_spline=path_y_spline,
        duration=ts[-1],
    )

class Navigator(BaseNavigator):
    def __init__(self):
        super().__init__()
        self.kp = 2.0
        self.kpx = self.kpy = self.kdx = self.kdy = 2.0
        self.V_PREV_THRESH = 0.05   # speed floor; avoids a huge omega when starting from rest
        self.v_desired = 0.15
        self.spline_alpha = 0.005
        self.reset_tracking_history()
        # Pause / spin requests come from mission_manager.py, which decides
        # when to stop (stop sign, pedestrian) and when to celebrate (reindeer).
        self.paused = False
        self.pending_goal = None    # goal received while paused, planned when the pause ends
        self.spinning = False
        self.pause_started = None   # rclpy Time when the current pause began
        self.resumed_at = None      # [s] when the last pause ended
        # Straight start: on the first plan after launch, and on plans made during
        # or just after a stop, begin with a straight run along the current heading
        # (if it is clear) so the robot doesn't spin in place before moving.
        self.first_plan_done = False
        self.STRAIGHT_RUNS = (0.5, 0.3, 0.15)   # [m] run lengths to try, longest first
        self.STRAIGHT_CHECK_STEP = 0.05         # [m] spacing of collision checks
        self.RESTART_WINDOW = 1.0               # [s] after a stop that still counts as a restart
        # Back away when stuck: if planning fails because the robot has no free cell
        # next to it (e.g. it is pressed against a wall, inside the wall's safety
        # margin), reverse a little so the next plan has room to start. Only if the
        # space behind is free on the map.
        self.BACKUP_DIST = 0.2       # [m] how far to reverse
        self.BACKUP_SPEED = 0.1      # [m/s]
        self.BACKUP_SETTLE = 0.5     # [s] command zero after reversing, then hand back control
        self.BACKUP_COOLDOWN = 3.0   # [s] after a backup before another may start
        self.backup_until = None     # [s] reverse until this time
        self.backup_stop_until = None  # [s] then hold still until this time
        self.create_subscription(Bool, "/nav_pause", self.pause_callback, 10)
        self.create_subscription(Bool, "/nav_spin", self.spin_callback, 10)

    def reset_tracking_history(self):
        self.V_prev = 0.0
        self.om_prev = 0.0
        self.t_prev = 0.0

    def now_sec(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def is_stopped(self):
        return self.paused or self.spinning

    def is_backing_up(self):
        return self.backup_stop_until is not None and self.now_sec() < self.backup_stop_until

    def pause_callback(self, msg: Bool):
        if msg.data and not self.paused:
            self.paused = True
            self.pause_started = self.get_clock().now()
            self.get_logger().info("Paused by mission manager.")
        elif not msg.data and self.paused:
            self.paused = False
            self.end_pause()

    def replan(self, goal):
        """While paused, don't plan (a new goal or a map update would otherwise start a
        new plan mid-stop): remember the goal and plan for it when the pause ends."""
        if self.paused:
            self.pending_goal = goal
            self.get_logger().info("Paused: will plan for the new goal when the pause ends.")
            return
        super().replan(goal)

    def spin_callback(self, msg: Bool):
        if msg.data != self.spinning:
            self.spinning = bool(msg.data)
            self.get_logger().info("Spinning." if self.spinning else "Spin finished.")

    def can_compute_control(self) -> bool:
        # Keep the control loop running while paused or spinning, even with no
        # goal, so this node is the only one publishing /cmd_vel and its zero
        # (or spin) command isn't fighting another publisher.
        return self.is_stopped() or self.is_backing_up() or super().can_compute_control()

    def compute_control(self) -> TurtleBotControl:
        # Spinning (reindeer found): turn in place; the mission manager counts turns.
        if self.spinning:
            return TurtleBotControl(v=0.0, omega=float(self.om_max))
        # While paused, return zero BEFORE the base class runs its mode logic,
        # so it doesn't see the robot falling behind the plan and replan.
        if self.paused:
            return TurtleBotControl()
        # Backing away from a wall after getting stuck, then holding still briefly.
        if self.is_backing_up():
            if self.now_sec() < self.backup_until:
                return TurtleBotControl(v=-float(self.BACKUP_SPEED), omega=0.0)
            self.reset_tracking_history()
            return TurtleBotControl()
        return super().compute_control()

    def end_pause(self):
        """Shift the plan clock forward by the paused time so tracking resumes
        from the same point on the trajectory instead of jumping ahead."""
        now = self.get_clock().now()
        plan_start = getattr(self, "plan_start_time", None)
        if plan_start is not None:
            # If a new plan started mid-pause (e.g. a new /cmd_nav goal or a map
            # update), only the part of the pause after it started counts.
            shift_from = max(self.pause_started, plan_start)
            self.plan_start_time = plan_start + (now - shift_from)
        # The robot is actually at rest now.
        self.V_prev = 0.0
        self.om_prev = 0.0
        self.pause_started = None
        self.resumed_at = self.now_sec()
        self.get_logger().info("Pause finished: resuming the plan.")
        # A goal or replan that arrived during the pause is handled now.
        if self.pending_goal is not None:
            goal, self.pending_goal = self.pending_goal, None
            self.replan(goal)

    def compute_heading_control(self, state: TurtleBotState,
                                goal: TurtleBotState) -> TurtleBotControl:
        control = TurtleBotControl()
        control.omega = float(self.kp * wrap_angle(goal.theta - state.theta))
        return control

    def compute_trajectory_tracking_control(self, state: TurtleBotState,
                                            plan: TrajectoryPlan,
                                            t: float) -> TurtleBotControl:
        # The base class supplies elapsed plan time and manages mode transitions.
        # Clamp only the spline evaluation time, never extrapolate past its domain.
        t_eval = float(np.clip(t, 0.0, plan.duration))
        if t < self.t_prev:
            self.reset_tracking_history()
        dt = max(0.0, float(t) - self.t_prev)
        x_d, xd_d, xdd_d = [float(splev(t_eval, plan.path_x_spline, der=i))
                            for i in range(3)]
        y_d, yd_d, ydd_d = [float(splev(t_eval, plan.path_y_spline, der=i))
                            for i in range(3)]
        speed = max(self.V_prev, self.V_PREV_THRESH)
        c, s = np.cos(state.theta), np.sin(state.theta)
        xd, yd = speed * c, speed * s
        u1 = xdd_d + self.kpx * (x_d - state.x) + self.kdx * (xd_d - xd)
        u2 = ydd_d + self.kpy * (y_d - state.y) + self.kdy * (yd_d - yd)
        acceleration = u1 * c + u2 * s
        omega = (-u1 * s + u2 * c) / speed
        velocity = speed + dt * acceleration
        control = TurtleBotControl(v=float(velocity), omega=float(omega))
        # BaseController clips these commands before publishing. Store that
        # applied speed, as in HW1, rather than an unrealizable raw command.
        self.V_prev = float(np.clip(velocity, -self.v_max, self.v_max))
        self.om_prev = float(np.clip(omega, -self.om_max, self.om_max))
        self.t_prev = float(t)
        return control

    def compute_trajectory_plan(self, state, goal, occupancy,
                                resolution, horizon):
        if resolution <= 0 or horizon <= 0:
            return None
        start = np.array([state.x, state.y], dtype=float)
        target = np.array([goal.x, goal.y], dtype=float)
        # Interpret horizon as the full width of a square centered at the robot.
        lower, upper = start - horizon / 2, start + horizon / 2
        # StochOccupancyGrid2D clips its probability window at map edges;
        # explicit bounds keep empty out-of-map windows out of the graph.
        if hasattr(occupancy, 'origin_xy'):
            lower = np.maximum(lower, occupancy.origin_xy)
            upper = np.minimum(upper, occupancy.origin_xy
                               + (occupancy.size_xy - 1) * occupancy.resolution)
        path = None
        if self.wants_straight_start():
            path = self.plan_with_straight_start(state, start, target, occupancy,
                                                 resolution, lower, upper)
        if path is None:
            planner = AStar(tuple(lower), tuple(upper), tuple(start), tuple(target),
                            occupancy, resolution=resolution)
            if planner.solve():
                path = planner.path
            elif not planner.get_neighbors(planner.x_init):
                # No free cell next to the robot: it is stuck against something.
                self.start_backup(state, start, occupancy)
        if path is None or len(path) < 4:
            return None
        self.first_plan_done = True
        self.reset_tracking_history()
        return compute_smooth_plan(path, self.v_desired, self.spline_alpha)

    def start_backup(self, state, start, occupancy):
        """Reverse BACKUP_DIST straight back if the map shows that space is free."""
        now = self.now_sec()
        if self.backup_stop_until is not None and now < self.backup_stop_until + self.BACKUP_COOLDOWN:
            return   # already backing up, or just did: don't keep reversing
        heading = np.array([np.cos(state.theta), np.sin(state.theta)])
        steps = np.arange(self.STRAIGHT_CHECK_STEP, self.BACKUP_DIST + 1e-9, self.STRAIGHT_CHECK_STEP)
        # Every map cell up to a little past the stopping point (the robot's back edge)
        # must be seen and free. This checks the cells themselves, not the planner's
        # safety margin: a stuck robot is already inside a margin.
        behind = [start - (d + 0.1) * heading for d in steps]
        values = [cell_value(occupancy, p) for p in behind]
        if any(v is NotImplemented for v in values):
            ok = all(occupancy.is_free(p) for p in behind)
        else:
            ok = all(v is not None and 0 <= v < 50 for v in values)
        if not ok:
            self.get_logger().warn("Stuck: no free space next to the robot, and none behind to back into.")
            return
        self.backup_until = now + self.BACKUP_DIST / self.BACKUP_SPEED
        self.backup_stop_until = self.backup_until + self.BACKUP_SETTLE
        self.get_logger().warn(f"Stuck: no free space next to the robot. Backing up {self.BACKUP_DIST:.2f} m.")

    def wants_straight_start(self):
        """True for the first plan after launch, and for plans made while paused
        or within RESTART_WINDOW seconds after a pause ends."""
        if not self.first_plan_done or self.paused:
            return True
        return (self.resumed_at is not None
                and self.now_sec() < self.resumed_at + self.RESTART_WINDOW)

    def plan_with_straight_start(self, state, start, target, occupancy,
                                 resolution, lower, upper):
        """Drive straight ahead first if that space is free, then A* from there.
        Returns a path (list of tuples) or None to fall back to plain A*."""
        heading = np.array([np.cos(state.theta), np.sin(state.theta)])
        to_goal = target - start
        dist_to_goal = np.linalg.norm(to_goal)
        # Don't drive away from a goal that is behind us, only to turn back.
        if dist_to_goal < 1e-6 or np.dot(heading, to_goal) <= 0.0:
            return None
        for run in self.STRAIGHT_RUNS:
            # Leave room for A* to finish the path after the straight run.
            if run > dist_to_goal - 2 * resolution:
                continue
            end = start + run * heading
            if np.any(end < lower) or np.any(end > upper):
                continue
            steps = np.arange(self.STRAIGHT_CHECK_STEP, run + 1e-9, self.STRAIGHT_CHECK_STEP)
            # Every point of the run must be free and, beyond the robot's own blind
            # spot, already seen by the lidar: never drive straight into unknown space.
            if not all(occupancy.is_free(start + d * heading)
                       and (d <= UNKNOWN_OK_NEAR_START or is_known(occupancy, start + d * heading))
                       for d in steps):
                continue
            planner = AStar(tuple(lower), tuple(upper), tuple(end), tuple(target),
                            occupancy, resolution=resolution)
            if planner.solve():
                self.get_logger().info(f"Straight start: driving {run:.2f} m ahead first.")
                return [tuple(start)] + planner.path
        return None


def main():
    rclpy.init()
    node = Navigator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
