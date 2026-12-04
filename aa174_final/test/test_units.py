"""Unit tests for the pure-Python parts. Run:  python3 -m pytest test/  (or python3 test/test_units.py)"""
import math
import os
import sys

import numpy as np
from scipy.interpolate import splev

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from aa174_final import mission as M                                   # noqa: E402
from aa174_final.control_laws import TrajectoryTracker, heading_control, wrap_angle  # noqa: E402
from aa174_final.frontier import choose_frontier, frontier_mask, frontier_points    # noqa: E402
from aa174_final.planning import AStar, plan_path, smooth_path         # noqa: E402


class BoxWorld:
    """10 x 10 m free space with a wall at x = 5 from y = 0 to y = 8 (gap at the top)."""

    def is_free(self, xy):
        x, y = xy
        if not (0 <= x <= 10 and 0 <= y <= 10):
            return False
        return not (4.8 <= x <= 5.2 and y <= 8.0)


def test_astar_goes_around_wall():
    a = AStar((0, 0), (10, 10), (2, 2), (8, 2), BoxWorld(), resolution=0.1)
    assert a.solve()
    p = np.array(a.path)
    assert np.allclose(p[0], (2, 2)) and np.allclose(p[-1], (8, 2))
    assert all(BoxWorld().is_free(q) for q in p)
    assert p[:, 1].max() > 8.0  # had to go through the gap
    steps = np.linalg.norm(np.diff(p, axis=0), axis=1)
    assert steps.max() < 0.1 * math.sqrt(2) + 1e-6


def test_astar_no_path():
    class Closed(BoxWorld):
        def is_free(self, xy):
            return super().is_free(xy) and not (4.8 <= xy[0] <= 5.2)
    assert not AStar((0, 0), (10, 10), (2, 2), (8, 2), Closed()).solve()
    assert plan_path((2, 2), (8, 2), Closed(), 0.1, 10.0) is None


def test_astar_escapes_when_start_is_inside_wall_zone():
    # robot at x = 4.75 is inside the "inflated" wall zone (4.7..5.3): every neighbour looks occupied
    class Inflated(BoxWorld):
        def is_free(self, xy):
            return super().is_free(xy) and not (4.7 <= xy[0] <= 5.3 and xy[1] <= 8.1)
    start, goal = (4.75, 2.0), (2.0, 2.0)
    assert not AStar((0, 0), (10, 10), start, goal, Inflated(), resolution=0.05).solve()
    a = AStar((0, 0), (10, 10), start, goal, Inflated(), resolution=0.05, escape_radius=0.2)
    assert a.solve()
    p = np.array(a.path)
    assert all(Inflated().is_free(q) for q in p if np.linalg.norm(q - start) > 0.2)
    assert plan_path(start, goal, Inflated(), 0.05, 10.0) is not None  # plan_path escapes by default


def test_goal_at_edge_of_free_zone_is_still_reachable():
    # Seen in Gazebo (project_city, west street): the explorer checked that a frontier goal was
    # free, but A* snaps the goal onto its own grid (which passes through the robot, not through
    # the map cells) and that moved it 2.5 cm into the wall zone, so every plan to it failed.
    class Street(BoxWorld):
        def is_free(self, xy):
            return super().is_free(xy) and xy[0] <= 3.0          # wall zone starts at x = 3.0
    start, goal = (1.013, 2.0), (3.0, 4.0)                        # goal exactly on the edge
    a = AStar((0, 0), (10, 10), start, goal, Street(), resolution=0.05)
    assert not Street().is_free(a.x_goal)                         # snapping pushed it out
    assert not a.solve()                                          # old behaviour: refused
    a = AStar((0, 0), (10, 10), start, goal, Street(), resolution=0.05, goal_tolerance=0.08)
    assert a.solve()
    end = np.array(a.path[-1])
    assert Street().is_free(end) and np.linalg.norm(end - np.array(goal)) <= 0.08
    assert plan_path(start, goal, Street(), 0.05, 10.0) is not None   # plan_path uses it by default
    # a goal deep inside the wall zone is still refused
    assert plan_path(start, (3.3, 4.0), Street(), 0.05, 10.0) is None


def test_smoothing_short_and_long():
    pts, xs, ys, T = smooth_path([(0, 0), (0.1, 0)], v_desired=0.1)
    assert abs(T - 1.0) < 1e-6
    assert abs(float(splev(T, xs)) - 0.1) < 0.02
    res = plan_path((2, 2), (8, 2), BoxWorld(), 0.1, 10.0)
    assert res is not None
    _, xs, ys, T = res
    assert abs(float(splev(0, xs)) - 2) < 0.1 and abs(float(splev(T, xs)) - 8) < 0.1


def test_heading_control_wraps():
    assert abs(wrap_angle(3 * math.pi) - (-math.pi)) < 1e-9
    om = heading_control(math.radians(170), math.radians(-170), kp=1.0)
    assert om > 0 and abs(om - math.radians(20)) < 1e-9  # turn the short way


def test_tracker_follows_straight_line():
    _, xs, ys, T = smooth_path([(0, 0), (1, 0), (2, 0), (3, 0)], v_desired=0.15, spline_alpha=0.0)
    tr = TrajectoryTracker()
    x = y = th = 0.0
    dt = 0.1
    for k in range(int(T / dt)):
        v, om = tr.compute(x, y, th, k * dt, xs, ys)
        x += v * math.cos(th) * dt
        y += v * math.sin(th) * dt
        th += om * dt
        assert abs(v) <= 0.2 + 1e-9
    assert abs(x - 3) < 0.15 and abs(y) < 0.05


def test_frontier_found_at_edge_of_known_space():
    probs = -np.ones((40, 40))
    probs[:, :20] = 0           # left half known and free
    probs[0, :20] = 100         # a wall at the bottom
    mask = frontier_mask(probs)
    cols = np.nonzero(mask)[1]
    assert mask.any() and cols.min() >= 13 and cols.max() <= 26
    pts = frontier_points(probs, 0.05, (-1.0, -1.0))
    best = choose_frontier(pts, (0.0, 0.0))
    assert best is not None
    assert choose_frontier(pts, (0.0, 0.0), blacklist=pts) is None


def test_small_unknown_holes_are_not_frontiers():
    probs = np.zeros((40, 40))
    probs[20, 20] = -1          # one-cell gap between lidar rays
    probs[5:7, 5:7] = -1        # a 2x2 gap
    assert not frontier_mask(probs).any()
    probs[:, 30:] = -1          # a real unknown region
    cols = np.nonzero(frontier_mask(probs))[1]
    assert set(cols) == {29}


def test_frontier_next_to_wall_in_narrow_street():
    # 0.5 m wide street (10 cells) between two walls, unknown beyond x = 20 cells
    probs = -np.ones((30, 40))
    probs[10:20, :20] = 0
    probs[9, :20] = 100
    probs[20, :20] = 100
    assert frontier_mask(probs)[10:20, 19].all()


def test_no_frontier_when_fully_known():
    assert not frontier_mask(np.zeros((30, 30))).any()


def run_mission(events, t_end, dt=0.1, **kw):
    """events: callable t -> (stop, person, reindeer). Returns mission and command trace."""
    m = M.Mission(**kw)
    trace = []
    t = 0.0
    while t < t_end:
        trace.append((t, m.state, m.update(t, *events(t))))
        t = round(t + dt, 6)
    return m, trace


def test_stop_sign_stops_at_least_5s_then_ignores_it():
    m, tr = run_mission(lambda t: (2 <= t <= 15, False, False), 25)
    stopped = [t for t, s, c in tr if c == "stop"]
    assert stopped[0] == 2.0 and stopped[-1] - stopped[0] >= 5.0
    assert m.stop_count == 1 and m.state == M.EXPLORE  # sign still visible but on cooldown


def test_pedestrian_waits_until_gone():
    m, tr = run_mission(lambda t: (False, 3 <= t <= 9, False), 15)
    cmds = {t: c for t, s, c in tr}
    assert cmds[2.9] == "go" and cmds[3.0] == "stop" and cmds[10.0] == "stop"
    assert cmds[11.5] == "go"


def test_stop_sign_then_pedestrian():
    m, tr = run_mission(lambda t: (1 <= t <= 2, 4 <= t <= 12, False), 20)
    cmds = {t: c for t, s, c in tr}
    assert all(cmds[round(1 + 0.1 * k, 1)] == "stop" for k in range(110))  # 1 s .. 12 s
    assert cmds[15.0] == "go"


def test_reindeer_celebrate_then_home_then_done():
    m, tr = run_mission(lambda t: (False, False, 5 <= t <= 6), 40)
    states = [s for _, s, _ in tr]
    assert M.CELEBRATE in states and M.RETURN_HOME in states
    spin = [t for t, s, c in tr if c == "spin"]
    assert abs((spin[-1] - spin[0]) - 2 * math.pi / 0.4) < 0.3
    m.home_reached(40.0)
    assert m.state == M.DONE and m.finished
    assert any("RUDOLPH FOUND" in line for line in m.log)


def test_stop_sign_still_obeyed_on_the_way_home():
    m, tr = run_mission(lambda t: (t >= 30, False, 1 <= t <= 2), 45)
    assert any(s == M.STOP_SIGN for t, s, c in tr if t > 30)
    assert m.state == M.RETURN_HOME


def test_home_unreachable_ends_mission():
    m = M.Mission()
    m.update(0.0, False, False, True)                     # Rudolph -> CELEBRATE
    m.update(m.celebrate_time + 0.1, False, False, False)  # -> RETURN_HOME
    assert m.state == M.RETURN_HOME
    m.home_unreachable(100.0)
    assert m.state == M.DONE and m.finished
    assert m.update(101.0, False, False, False) == "stop"
    m2 = M.Mission()
    m2.home_unreachable(1.0)                              # ignored outside RETURN_HOME
    assert m2.state == M.EXPLORE


def test_search_and_look_then_find():
    m = M.Mission()
    m.update(0.0, False, False, False)
    m.exploration_finished(1.0)
    assert m.state == M.SEARCH and m.moving
    m.start_look(2.0)
    assert m.update(3.0, False, False, False) == "spin"
    assert m.update(2.0 + 2 * math.pi / 0.4 + 0.1, False, False, False) == "go" and m.state == M.SEARCH
    m.start_look(30.0)
    assert m.update(31.0, False, False, True) == "spin" and m.state == M.CELEBRATE  # seen while looking
    m2 = M.Mission(search=False)
    m2.exploration_finished(1.0)
    assert m2.state == M.NO_TARGET and m2.update(2.0, False, False, False) == "stop"
    m.search_finished(99.0)  # ignored: not searching any more
    assert m.state != M.NO_TARGET


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print("ok ", name)
    print(f"{n} tests passed")
