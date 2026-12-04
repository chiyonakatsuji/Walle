# aa174_final: "Saving Christmas" final demo (AA174A / CS137A / EE160A, Aut 2026)

> **Backup pipeline. The team's main code is `autonomy_repo`.** Only switch to this one if
> the main pipeline doesn't work. To switch: stop every `autonomy_repo` launch (both
> pipelines publish `/cmd_vel` and `/cmd_nav`, and both have nodes called `navigator` and
> `frontier_explorer`), then build and run:
> ```bash
> cd ~/autonomy_ws && colcon build --symlink-install --packages-select aa174_final && source install/setup.bash
> ros2 launch aa174_final robot.launch.py     # real robot (camera + perception)
> ros2 launch aa174_final sim.launch.py       # Gazebo (no camera, fake detections by hand)
> ```
> It brings its own perception node, so it does not need `perception_controller` or `mission_manager`.

One ROS2 package that does the whole demo: explore the unknown course, stop at stop signs
(at least 5 s), wait for the pedestrian to leave, find Rudolph and celebrate, then
(extra feature) drive Rudolph back to where the robot started.

> **AI disclosure:** this code was written with help from an AI assistant (Claude).
> The course policy says "AI is permitted in this course". Check whether your team
> also needs to say so in the report or the demo.

A plain-language explanation of every part is in
[EXPLANATION.md](EXPLANATION.md). Read it before the demo, because 15 of the 100 points are
for answering the staff's questions about the code.
For the robot session, use the one-page checklist [CHECKLIST_ROBOT.md](CHECKLIST_ROBOT.md).

---

## 1. What runs, and how the pieces talk

```
 camera /image ──► perception.py ──► /detector/stop_sign  /detector/person  /detector/reindeer  (Bool)
                                                │
 SLAM /map ─────────────────────┐               ▼
 /state (state_publisher) ──────┼──────► explorer.py  ("the brain": mission + frontiers)
                                │          │  /cmd_nav  (TurtleBotState goal)
                                │          │  /mission_cmd ("go" / "stop" / "spin")
                                ▼          ▼
                             navigator.py  (A* + spline + tracking controller) ──► /cmd_vel
```

| File | What it does |
|---|---|
| `scripts/navigator.py` | Fills in the course's `BaseNavigator`: heading controller, trajectory-tracking controller, A* planning. Also obeys `/mission_cmd` (stop / spin). |
| `scripts/explorer.py` | Chooses where to go (frontiers, then a search, then home) and runs the mission state machine. Prints `Finished exploring`. |
| `scripts/perception.py` | SSDLite + MobileNetV3 (COCO) on the camera. One Bool topic per object. Only counts objects that are close (big enough box). |
| `aa174_final/planning.py` | A* on a grid + cubic-spline smoothing (no ROS inside, testable anywhere). |
| `aa174_final/control_laws.py` | Heading P-controller and differential-flatness trajectory tracker. |
| `aa174_final/frontier.py` | Frontier detection (classic rule: a free cell touching a big unknown area) and closest-frontier choice. |
| `aa174_final/mission.py` | The mission state machine (states, priorities, timers). |
| `launch/final.launch.py` | Starts everything. `sim.launch.py` and `robot.launch.py` call it with the right settings. |
| `test/` | Offline tests (no ROS needed). See section 5. |

Mission states (printed in the terminal as they change):
`EXPLORE → (STOP_SIGN | PEDESTRIAN) → … → SEARCH/LOOK (only if the map is done and Rudolph not seen) → CELEBRATE → RETURN_HOME → DONE`.
Priority: Rudolph > pedestrian > stop sign.

---

## 2. Install and build (once)

This folder lives in the Walle repo, so if Walle is already cloned in your workspace's `src`
next to the course packages (`asl_tb3_lib`, `asl_tb3_msgs`, `asl_tb3_sim`, `asl_tb3_driver`)
there is nothing to copy. It is its own package (`aa174_final`), so it does not overwrite
anything in `autonomy_repo`.

```bash
cd ~/autonomy_ws                            # or wherever your workspace is
colcon build --symlink-install --packages-select aa174_final
source install/setup.bash
```

Never run this at the same time as the `autonomy_repo` launches: both would publish
`/cmd_vel` and `/cmd_nav`, and the node names `navigator` and `frontier_explorer` clash.

---

## 3. Run in simulation (no camera in Gazebo)

Terminal 1 (simulator + SLAM):
```bash
ros2 launch asl_tb3_sim project_city.launch.py
```
Terminal 2 (our stack, opens RViz too):
```bash
ros2 launch aa174_final sim.launch.py
```
The robot starts exploring 5 s later. The sim has no camera, so fake the detections by hand
in a third terminal (each one sends 5 messages a second until you press Ctrl+C):
```bash
ros2 topic pub -r 5 /detector/stop_sign std_msgs/msg/Bool "{data: true}"   # robot stops 6 s, then ignores signs for 10 s
ros2 topic pub -r 5 /detector/person    std_msgs/msg/Bool "{data: true}"   # robot waits; Ctrl+C = pedestrian left (go after 2 s)
ros2 topic pub -r 5 /detector/reindeer  std_msgs/msg/Bool "{data: true}"   # banner, one spin, then drives home
```
Watch the mission: `ros2 topic echo /mission_status`.

If the robot spins in place and `/state` looks frozen, it is the ROS middleware, not our code.
Switching to CycloneDDS fixed it in our test machine:
```bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp   # sudo apt install ros-humble-rmw-cyclonedds-cpp
export ROS_LOCALHOST_ONLY=1                    # sim only, not for the real robot
```

## 4. Run on the robot (Wednesday)

1. Bring up the robot **with the camera**, the way the TAs show you (the course driver has
   `bringup_with_cam.launch.py`, which starts `cam2image` on `/image`).
2. On the laptop:
   ```bash
   ros2 launch aa174_final robot.launch.py
   ```
3. In RViz add an Image display on `/detector_image` to see the boxes. Green box = close enough
   to count, orange = seen but too far.

### Things to check and tune on the real robot (in this order)

| Check | How | Parameter to change |
|---|---|---|
| Camera works and Rudolph is recognised | Hold Rudolph ~1 m in front of the camera, look at `/detector_image` with `show_all_classes` set to true (gray boxes = labels we ignore). What label does he get? | `reindeer_classes` (default `["teddy bear"]`; try `dog`, `sheep`, `horse`, `cow` if he shows up as one of those), `reindeer_threshold` |
| Robot stops **at** the stop sign, not too early or too late | Drive toward the sign, watch the `a=` number on its box | `stop_sign_min_area` (bigger = stops closer). Default 0.02 = 2% of the image |
| Pedestrian | Stand in front of it, then step away | `person_threshold`, `person_min_area`, explorer `pedestrian_clear_time` |
| Stop is at least 5 s | Terminal prints `Stopped 6.0s` | explorer `stop_time` (default 6.0) |
| It drives smoothly and does not hit walls | Watch it | navigator `v_desired` (0.15), `kp_track`/`kd_track` (2.0); wall clearance: `occupancy_window` (7 = hard limit) and `comfort_window` (11 = prefers to stay this far from walls). Raise both by 2 if it brushes walls, lower `occupancy_window` to 5 if it refuses narrow streets |
| It gives up on goals too fast, or retries too much | Terminal warnings `Giving up on ... goal` | explorer `goal_timeout` (45 s), `blacklist_radius` (0.4 m), `max_blacklist_resets` (2), `finish_wait` (3 s) |
| It doesn't take forever | If the search phase is too slow, turn it off or make it coarser | explorer `search` (true), `search_radius` (0.8 m) |
| Extra feature | It should drive back to the start after the celebration | explorer `return_home` (true) |

Change a parameter live, e.g.:
```bash
ros2 param set /aa174_perception stop_sign_min_area 0.03
ros2 param set /frontier_explorer search false
```
or pass it at launch: `ros2 launch aa174_final final.launch.py use_sim_time:=false perception:=true return_home:=false`.
To make a change permanent, edit the default in the `declare_parameter`/`p(...)` line of the script.

---

## 5. Tests that run without ROS

```bash
bash run_tests.sh
```
- `test/test_units.py`: 16 tests for A*, smoothing, controllers, frontiers and every mission rule
  (stop ≥ 5 s, pedestrian wait, stop sign then pedestrian, Rudolph, search, return home).
- `test/test_perception_logic.py`: the detector's decision rules with a fake network.
- `test/sim_e2e.py`: runs the **real** navigator and explorer, plus the course's real `BaseNavigator`,
  on a fake ROS layer (`test/fake_ros.py`) in a 2D world with a fake lidar and fake detections.
  It needs the course library: set `ASL_TB3_LIB=/path/to/asl-tb3-utils/asl_tb3_lib`.

What the end-to-end test showed (lidar range 1 m, 2 m and 3.5 m): the robot mapped 92–100% of
the arena, never collided, stopped 6.0 s at zero speed at every stop sign, waited for the
pedestrian, found Rudolph, celebrated and parked within 0.1 m of its start.
Without Rudolph it printed `Finished exploring`, searched, and stopped.

It found one real problem that is now fixed: with a long-range lidar the map is finished
before the robot has been close enough for the camera to see Rudolph, so it would stop
without finding him. That is why there is a SEARCH phase.

### Tested in the course's Gazebo world (`project_city`)

The full stack (`final.launch.py`, perception off) was also run in the course simulator with SLAM
(ROS 2 Humble, Gazebo Fortress). Gazebo has no camera, so a small helper published
`/detector/*` from the robot's pose and hand-placed object positions (field of view ±31°,
stop sign seen within 0.6 m, person 1 m, Rudolph 0.8 m).

- Exploration only: the whole city was mapped and `Finished exploring` printed after about 107 s,
  then the search phase ran and ended in NO_TARGET (no Rudolph placed). Map: `docs/gazebo_exploration.png`.
- Full mission: 3 stop-sign stops of 6.0 s at exactly zero speed (one on the way home), a
  pedestrian wait at zero speed, Rudolph found in the far corner, celebration, and the robot
  parked 9 cm from its start. Mission complete after 195 s. Path: `docs/gazebo_mission.png`.
- To repeat it: run the sim and our stack as in section 3, then in another terminal
  `python3 test/gazebo_fake_camera.py '{"stop_signs": [[0.4,-0.2],[-0.9,1.35]], "person": [-1.8,1.3,4], "reindeer": [-2.85,-1.3]}' --ros-args -p use_sim_time:=true`
  (positions in the map frame; the person leaves 4 s after being first seen).
- These runs found two real bugs that are now fixed: (1) when the robot ended up squeezed
  against a wall, A* failed for every goal and the robot thought it was done; (2) a goal that
  failed early hid a whole corner of the map from exploration, which is where Rudolph was.

### Re-tested in Gazebo Garden on Breno's Mac (Dec 4, 2026)

Course container (Ubuntu 22.04, ROS 2 Humble, Gazebo Garden, real `asl_tb3_sim` + SLAM),
`project_city`, same fake-camera scenario as above. Harness (on Breno's machine, not in this repo): `test_final_sim.command`
(records `/state`, ground-truth `/sim/pose`, `/cmd_vel`, `/mission_status`, the map at every goal).
Two bugs found and fixed:

1. **Goals at the edge of the free zone were refused.** A\* snaps the goal onto its own grid (through
   the robot, not the map cells), which can move it 2.5 cm into the wall zone. The explorer had checked
   the unsnapped point, so the same goal failed instantly again and again; the robot froze ~12 s in the
   narrow west street and only saw Rudolph from 0.73 m (detection range 0.8 m). Fix: `planning.py`
   uses the nearest free grid node within `goal_tolerance` = 8 cm (below the navigator's 10 cm
   `near_thresh`). Replaying the goals recorded in that run on the maps from the moment they were sent: all 6
   instant failures while exploring now plan (the home goals after the SLAM jump in bug 2 still fail, as they should).
   Test: `test_goal_at_edge_of_free_zone_is_still_reachable`.
2. **RETURN_HOME could retry forever.** In one run slam_toolbox jumped ~0.8 m on the long bottom
   street (localisation error vs. ground truth went from <0.1 m to 0.96 m) and drew a phantom wall
   across the street; every plan home failed and the mission never ended. Fix: explorer parameter
   `home_max_failures` (30): that many failed plans home while the robot stays put -> stop, state DONE,
   "No path home found". Test: `test_home_unreachable_ends_mission`. (The SLAM jump itself is the
   course's SLAM, not our code; it happened in 1 of 4 runs.)

After the fixes: full mission DONE in 229 s sim time; 5 stop-sign stops of 6.0-6.2 s at zero speed
(3 while exploring, 2 on the way home), pedestrian wait, Rudolph passed at 0.27 m (was 0.73 m),
parked 0.11 m from the start, no instant planner failures.

**What these tests can't check:** the real camera and network (torch could not be installed
where this was written), the real SLAM map and odometry noise, and the real robot's speed and
turning. Those are for Wednesday.
