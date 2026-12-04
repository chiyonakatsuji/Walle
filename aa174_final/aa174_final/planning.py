"""A* path planning + cubic-spline smoothing.

Nothing in this file imports ROS, so it can be tested on any computer.

The occupancy object only needs one method, ``is_free(np.array([x, y])) -> bool``.
The course's ``asl_tb3_lib.grids.StochOccupancyGrid2D`` has exactly that.
"""
import heapq
import math
import typing as T

import numpy as np
from scipy.interpolate import splrep


Point = T.Tuple[float, float]


class AStar:
    """A* on a regular grid of spacing ``resolution`` that passes through ``x_init``.

    Moves: 8-connected (up, down, left, right and the 4 diagonals).
    Cost: Euclidean length.  Heuristic: Euclidean distance to the goal (admissible).

    Optional ``comfort`` grid (same interface as ``occupancy``, but with MORE clearance from
    walls): moving into a cell that is free but not "comfortable" costs ``(1 + near_wall_penalty)``
    times more. So the path stays in the middle of the street when it can, and only hugs a wall
    when there is no other way. The heuristic is still admissible (costs only went up).

    ``escape_radius``: the robot may already be inside the "inflated" zone around a wall (the
    map changed under it, or it drifted). Then every neighbour of the start looks occupied and A*
    would fail for ANY goal. Cells within ``escape_radius`` of the start are therefore allowed
    even when they look occupied, at a high cost, so the path first leaves the wall zone by the
    shortest way and then continues normally.

    ``goal_tolerance``: the goal is snapped onto this search grid, which passes through the
    robot's position, not through the map's cells, so snapping can move it up to half a grid step.
    A goal right at the edge of the free zone (frontiers often are) can land inside the wall
    zone and be refused, even though it was free where the explorer checked it. Then the
    nearest free grid node next to the snapped goal, no farther than ``goal_tolerance`` from the
    requested goal, is used instead. Keep it below the navigator's ``near_thresh`` (0.1 m) so
    arriving there still counts as reaching the goal.
    """

    def __init__(self,
                 statespace_lo: Point,
                 statespace_hi: Point,
                 x_init: Point,
                 x_goal: Point,
                 occupancy,
                 resolution: float = 0.1,
                 max_expansions: int = 60000,
                 comfort=None,
                 near_wall_penalty: float = 4.0,
                 escape_radius: float = 0.0,
                 goal_tolerance: float = 0.0) -> None:
        self.lo = np.asarray(statespace_lo, dtype=float)
        self.hi = np.asarray(statespace_hi, dtype=float)
        self.occupancy = occupancy
        self.resolution = float(resolution)
        self.offset = (float(x_init[0]), float(x_init[1]))
        self.x_init = self.snap(x_init)
        self.x_goal = self.snap(x_goal)
        self.goal_requested = (float(x_goal[0]), float(x_goal[1]))
        self.goal_tolerance = float(goal_tolerance)
        self.max_expansions = max_expansions
        self.path: T.Optional[T.List[Point]] = None
        self.comfort = comfort
        self.near_wall_penalty = near_wall_penalty
        self._comfort_cache: T.Dict[Point, bool] = {}
        self.escape_radius = float(escape_radius)
        self._escape: T.Set[Point] = set()   # cells used only thanks to escape_radius

    # ---- grid helpers -------------------------------------------------
    def snap(self, x: Point) -> Point:
        r = self.resolution
        return (round(r * round((x[0] - self.offset[0]) / r) + self.offset[0], 6),
                round(r * round((x[1] - self.offset[1]) / r) + self.offset[1], 6))

    def in_bounds(self, x: Point) -> bool:
        return (self.lo[0] <= x[0] <= self.hi[0]) and (self.lo[1] <= x[1] <= self.hi[1])

    def is_free(self, x: Point) -> bool:
        return self.in_bounds(x) and bool(self.occupancy.is_free(np.array(x)))

    def step_cost(self, a: Point, b: Point) -> float:
        d = self.distance(a, b)
        if b in self._escape:
            return d * (1.0 + 2.0 * self.near_wall_penalty)
        if self.comfort is None:
            return d
        if b not in self._comfort_cache:
            self._comfort_cache[b] = bool(self.comfort.is_free(np.array(b)))
        return d if self._comfort_cache[b] else d * (1.0 + self.near_wall_penalty)

    @staticmethod
    def distance(a: Point, b: Point) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def neighbors(self, x: Point) -> T.List[Point]:
        r = self.resolution
        out = []
        for dx in (-r, 0.0, r):
            for dy in (-r, 0.0, r):
                if dx == 0.0 and dy == 0.0:
                    continue
                n = self.snap((x[0] + dx, x[1] + dy))
                if self.is_free(n):
                    out.append(n)
                elif (self.escape_radius > 0.0 and self.in_bounds(n)
                      and self.distance(n, self.x_init) <= self.escape_radius):
                    self._escape.add(n)
                    out.append(n)
        return out

    def nearest_free_goal(self) -> T.Optional[Point]:
        """Free grid node next to the snapped goal, closest to the requested goal and within
        ``goal_tolerance`` of it (None if there is none)."""
        if self.goal_tolerance <= 0.0:
            return None
        r = self.resolution
        best = None
        for dx in (-r, 0.0, r):
            for dy in (-r, 0.0, r):
                n = self.snap((self.x_goal[0] + dx, self.x_goal[1] + dy))
                d = self.distance(n, self.goal_requested)
                if d <= self.goal_tolerance and self.is_free(n) and (best is None or d < best[0]):
                    best = (d, n)
        return None if best is None else best[1]

    # ---- search -------------------------------------------------------
    def solve(self) -> bool:
        """Returns True and fills ``self.path`` (list of (x, y)) if a path exists."""
        if not self.is_free(self.x_goal):
            goal = self.nearest_free_goal()
            if goal is None:
                return False
            self.x_goal = goal
        # the start may look "occupied" when the robot is close to a wall
        # (the stochastic grid inflates obstacles), so we never test it.
        g = {self.x_init: 0.0}
        came_from: T.Dict[Point, Point] = {}
        open_heap = [(self.distance(self.x_init, self.x_goal), 0, self.x_init)]
        closed = set()
        tie = 0
        expansions = 0
        while open_heap:
            _, _, x = heapq.heappop(open_heap)
            if x in closed:
                continue
            if x == self.x_goal:
                path = [x]
                while path[-1] != self.x_init:
                    path.append(came_from[path[-1]])
                self.path = list(reversed(path))
                return True
            closed.add(x)
            expansions += 1
            if expansions > self.max_expansions:
                return False
            for n in self.neighbors(x):
                if n in closed:
                    continue
                g_new = g[x] + self.step_cost(x, n)
                if g_new < g.get(n, math.inf):
                    g[n] = g_new
                    came_from[n] = x
                    tie += 1
                    heapq.heappush(open_heap, (g_new + self.distance(n, self.x_goal), tie, n))
        return False


def smooth_path(path: T.Sequence[Point],
                v_desired: float = 0.15,
                spline_alpha: float = 0.05):
    """Fit cubic splines x(t), y(t) through the A* waypoints.

    Time stamps come from walking the path at constant speed ``v_desired``.
    ``spline_alpha`` is the smoothing factor (0 = pass exactly through every point).

    Returns (path_array, x_spline, y_spline, duration).
    """
    pts = np.asarray(path, dtype=float)
    # drop repeated points (splrep needs strictly increasing time)
    keep = np.ones(len(pts), dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-9
    pts = pts[keep]
    if len(pts) < 2:
        raise ValueError("path needs at least 2 distinct points")

    # cubic splines need at least 4 points: add points along the straight segments
    if len(pts) < 4:
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        s_new = np.linspace(0.0, s[-1], 4)
        pts = np.column_stack([np.interp(s_new, s, pts[:, 0]), np.interp(s_new, s, pts[:, 1])])

    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    ts = np.concatenate([[0.0], np.cumsum(seg / v_desired)])
    x_spline = splrep(ts, pts[:, 0], k=3, s=spline_alpha)
    y_spline = splrep(ts, pts[:, 1], k=3, s=spline_alpha)
    return pts, x_spline, y_spline, float(ts[-1])


def plan_path(state_xy: Point,
              goal_xy: Point,
              occupancy,
              resolution: float,
              horizon: float,
              v_desired: float = 0.15,
              spline_alpha: float = 0.05,
              bounds: T.Optional[T.Tuple[Point, Point]] = None,
              max_expansions: int = 200000,
              comfort=None,
              escape_radius: float = 0.2,
              goal_tolerance: float = 0.08):
    """A* + smoothing in one call. Returns None when no path is found.

    The search area is a square of +-``horizon`` around the robot, cut down to ``bounds``
    ((xmin, ymin), (xmax, ymax)) when given. Pass the map's edges as bounds: outside the map
    every cell looks "free", and A* would waste its time searching there.
    """
    lo = [state_xy[0] - horizon, state_xy[1] - horizon]
    hi = [state_xy[0] + horizon, state_xy[1] + horizon]
    if bounds is not None:
        lo = [max(lo[0], bounds[0][0]), max(lo[1], bounds[0][1])]
        hi = [min(hi[0], bounds[1][0]), min(hi[1], bounds[1][1])]
    astar = AStar(lo, hi, state_xy, goal_xy, occupancy, resolution,
                  max_expansions=max_expansions, comfort=comfort,
                  escape_radius=escape_radius, goal_tolerance=goal_tolerance)
    if not astar.solve() or len(astar.path) < 2:
        return None
    return smooth_path(astar.path, v_desired, spline_alpha)
