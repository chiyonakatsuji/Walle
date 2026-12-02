"""End-to-end test of the whole stack WITHOUT ROS or Gazebo.

Runs the real navigator.py and explorer.py (and the course's real BaseNavigator) on top of
fake_ros.py, in a 2D world:
  * a 6 x 4 m arena split into two rooms by a wall with a gap at the top,
  * a fake lidar that reveals the map like SLAM would (-1 unknown, 0 free, 100 wall),
  * fake detectors: stop sign, a pedestrian that walks away 8 s after being seen, Rudolph.
It checks the demo rules and prints a report. Run:  python3 test/sim_e2e.py
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_ros as F  # noqa: E402

F.install()
nav_mod = F.load_script("navigator")
exp_mod = F.load_script("explorer")
from aa174_final import mission as M  # noqa: E402

RES = 0.05
ORIGIN = np.array([-0.5, -0.5])
W, H = 140, 100          # cells -> 7 m x 5 m
ROBOT_R = 0.09           # collision radius [m]
LIDAR_RANGE = float(os.environ.get("LIDAR_RANGE", 1.5))  # short range = harder exploration
FOV = math.radians(31)   # half field of view of the camera


def build_walls():
    walls = np.zeros((H, W), dtype=bool)

    def box(x0, y0, x1, y1):
        c0, r0 = ((np.array([x0, y0]) - ORIGIN) / RES).astype(int)
        c1, r1 = ((np.array([x1, y1]) - ORIGIN) / RES).astype(int)
        walls[r0:r1 + 1, c0:c1 + 1] = True

    box(0, 0, 6, 0.1); box(0, 3.9, 6, 4.0); box(0, 0, 0.1, 4); box(5.9, 0, 6, 4)  # outside
    box(2.95, 0, 3.05, 2.4)                    # middle wall, gap y = 2.4 .. 3.9
    box(1.4, 1.4, 1.7, 1.7)                    # a box in the left room
    box(4.2, 1.0, 4.5, 1.3)                    # a box in the right room
    return walls


class Sim:
    def __init__(self, scenario, params=None):
        F.WORLD.reset()
        F.WORLD.param_overrides = params or {}   # e.g. {"frontier_explorer": {"search_radius": 0.8}}
        self.walls = build_walls()
        self.map = -np.ones((H, W), dtype=np.int8)
        self.x, self.y, self.th = 0.8, 0.8, 0.0
        self.v = self.om = 0.0
        self.collisions = 0
        self.path_len = 0.0
        self.sc = scenario
        self.person_first_seen = None
        self.trace = []  # (t, x, y, v, om, mission state)

        F.WORLD.subs.setdefault("/cmd_vel", []).append(self.cmd_vel)
        self.nav = nav_mod.Navigator()
        self.exp = exp_mod.Explorer()
        self.state_pub = F.Publisher("/state")
        self.map_pub = F.Publisher("/map")
        self.det_pubs = {k: F.Publisher(f"/detector/{k}") for k in ("stop_sign", "person", "reindeer")}

    # ---- physics / sensors ------------------------------------------------
    def cmd_vel(self, tw):
        self.v, self.om = tw.linear.x, tw.angular.z

    def cell(self, x, y):
        c, r = int((x - ORIGIN[0]) / RES), int((y - ORIGIN[1]) / RES)
        return r, c

    def hits_wall(self, x, y, r=ROBOT_R):
        for a in np.linspace(0, 2 * math.pi, 16, endpoint=False):
            for rr in (0.0, r * 0.5, r):
                i, j = self.cell(x + rr * math.cos(a), y + rr * math.sin(a))
                if not (0 <= i < H and 0 <= j < W) or self.walls[i, j]:
                    return True
        return False

    def step_robot(self, dt):
        nx = self.x + self.v * math.cos(self.th) * dt
        ny = self.y + self.v * math.sin(self.th) * dt
        self.th = math.atan2(math.sin(self.th + self.om * dt), math.cos(self.th + self.om * dt))
        if self.hits_wall(nx, ny):
            if abs(self.v) > 1e-3:
                self.collisions += 1
            return
        self.path_len += math.hypot(nx - self.x, ny - self.y)
        self.x, self.y = nx, ny

    def lidar(self):
        for a in np.linspace(-math.pi, math.pi, 240, endpoint=False):
            ca, sa = math.cos(self.th + a), math.sin(self.th + a)
            for d in np.arange(0.0, LIDAR_RANGE, RES / 2):
                i, j = self.cell(self.x + d * ca, self.y + d * sa)
                if not (0 <= i < H and 0 <= j < W):
                    break
                if self.walls[i, j]:
                    self.map[i, j] = 100
                    break
                self.map[i, j] = 0

    def publish_map(self):
        m = F.OccupancyGrid()
        m.info.resolution = RES
        m.info.width, m.info.height = W, H
        m.info.origin.position.x, m.info.origin.position.y = float(ORIGIN[0]), float(ORIGIN[1])
        m.data = self.map.flatten().tolist()
        self.map_pub.publish(m)

    def visible(self, obj_xy, rng):
        dx, dy = obj_xy[0] - self.x, obj_xy[1] - self.y
        d = math.hypot(dx, dy)
        if d > rng:
            return False
        bearing = math.atan2(dy, dx) - self.th
        if abs(math.atan2(math.sin(bearing), math.cos(bearing))) > FOV:
            return False
        for s in np.arange(0, d, RES / 2):  # line of sight
            i, j = self.cell(self.x + dx * s / d, self.y + dy * s / d)
            if self.walls[i, j]:
                return False
        return True

    def detections(self, t):
        sign = any(self.visible(p, 0.9) for p in self.sc.get("stop_signs", []))
        person = False
        if "person" in self.sc:
            p = self.sc["person"]
            gone = self.person_first_seen is not None and t > self.person_first_seen + p["leaves_after"]
            if not gone and self.visible(p["xy"], 1.5):
                person = True
                if self.person_first_seen is None:
                    self.person_first_seen = t
        reindeer = "reindeer" in self.sc and self.visible(self.sc["reindeer"], 1.2)
        return {"stop_sign": sign, "person": person, "reindeer": reindeer}

    # ---- main loop ----------------------------------------------------------
    def run(self, t_max):
        dt = 0.05
        k = 0
        while F.WORLD.t < t_max:
            if k % 2 == 0:  # 10 Hz state
                self.state_pub.publish(F.TurtleBotState(x=self.x, y=self.y, theta=self.th))
            if k % 4 == 0:  # 5 Hz camera
                for key, val in self.detections(F.WORLD.t).items():
                    self.det_pubs[key].publish(F.Bool(data=val))
            if k % 20 == 0:  # 1 Hz SLAM map
                self.lidar()
                self.publish_map()
            F.WORLD.advance(dt)
            self.step_robot(dt)
            self.trace.append((F.WORLD.t, self.x, self.y, self.v, self.om, self.exp.mission.state))
            k += 1
            if self.exp.mission.finished and k % 20 == 0:
                # let it settle 2 s after finishing then stop
                if not hasattr(self, "t_done"):
                    self.t_done = F.WORLD.t
                elif F.WORLD.t - self.t_done > 2.0:
                    break
        return self

    # ---- report ----------------------------------------------------------------
    def coverage(self):
        reachable = ~self.walls
        reachable[:, :int((0 - ORIGIN[0]) / RES)] = False
        reachable[:, int((6 - ORIGIN[0]) / RES):] = False
        reachable[:int((0 - ORIGIN[1]) / RES), :] = False
        reachable[int((4 - ORIGIN[1]) / RES):, :] = False
        return float(np.mean(self.map[reachable] >= 0))

    def stops(self, state):
        """Durations [s] of each visit to ``state`` and the max speed while in it."""
        out, start, vmax = [], None, 0.0
        for t, x, y, v, om, s in self.trace:
            if s == state:
                if start is None:
                    start, vmax = t, 0.0
                vmax = max(vmax, abs(v))
            elif start is not None:
                out.append((t - start, vmax))
                start = None
        if start is not None:
            out.append((self.trace[-1][0] - start, vmax))
        return out


def report(name, sim):
    m = sim.exp.mission
    print(f"\n=== {name} ===")
    print(f"sim time {F.WORLD.t:.0f}s, final state {m.state}, distance {sim.path_len:.1f} m, "
          f"collisions {sim.collisions}, map coverage {100 * sim.coverage():.0f}%")
    print("stop-sign stops (s, max speed):", [(round(d, 1), round(v, 3)) for d, v in sim.stops(M.STOP_SIGN)])
    print("pedestrian waits (s, max speed):", [(round(d, 1), round(v, 3)) for d, v in sim.stops(M.PEDESTRIAN)])
    for line in m.log:
        print("  ", line.replace("\n", " ").replace("*", "").strip())
    end = (sim.x, sim.y)
    print(f"robot ended at ({end[0]:.2f}, {end[1]:.2f}); home was ({sim.exp.home.x:.2f}, {sim.exp.home.y:.2f})")
    warns = [l for l in F.WORLD.logs if "WARN" in l or "ERROR" in l]
    print(f"{len(warns)} warnings; last few:", *warns[-4:], sep="\n   ")
    return m


def main():
    ok = True

    # 1) full demo: stop sign on the way, pedestrian in the gap, Rudolph in the right room
    sim = Sim({"stop_signs": [(3.0, 3.15)],                         # in the gap between the rooms
               "person": {"xy": (4.0, 2.6), "leaves_after": 8.0},
               "reindeer": (5.4, 0.6)}).run(900)
    m = report("full demo", sim)
    checks = {
        "Rudolph found": any("RUDOLPH" in l for l in m.log),
        "mission complete (back home)": m.state == M.DONE,
        "ended near home": math.hypot(sim.x - sim.exp.home.x, sim.y - sim.exp.home.y) < 0.3,
        "no collisions": sim.collisions == 0,
        "every stop-sign stop >= 5 s at zero speed":
            all(d >= 5.0 and v < 1e-6 for d, v in sim.stops(M.STOP_SIGN)) and len(sim.stops(M.STOP_SIGN)) > 0,
        "pedestrian wait at zero speed": all(v < 1e-6 for d, v in sim.stops(M.PEDESTRIAN)),
    }

    # 2) no Rudolph: must explore everything and say "Finished exploring"
    sim2 = Sim({}).run(1500)
    m2 = report("exploration only (no Rudolph)", sim2)
    checks["finished exploring when no Rudolph"] = m2.state == M.NO_TARGET
    checks["explored >= 90% of the arena"] = sim2.coverage() >= 0.9
    checks["no collisions while exploring"] = sim2.collisions == 0

    print("\n=== checks ===")
    for k, v in checks.items():
        print(("PASS " if v else "FAIL ") + k)
        ok &= v
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
