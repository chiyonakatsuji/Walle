# How the code works (for the "Explanations" part, 15 points)

At the demo, the course staff ask each student how the code works. This file explains
each part in plain language, with the questions they will probably ask.
The code was written with help from AI (Claude); the course policy allows it.

---

## The big picture in 30 seconds

Three ROS2 nodes talk to each other through topics:

1. **perception.py (the eyes):** runs a neural network on the camera image and says, 5 times a
   second, whether it sees a STOP sign, a person, or Rudolph.
2. **explorer.py (the brain):** decides what to do. It picks where to go on the map and decides
   whether the robot drives, stops or spins.
3. **navigator.py (the legs):** receives a goal point, plans a path that doesn't hit anything (A*),
   smooths the path (spline) and controls the wheels to follow it.

The map comes from SLAM (slam_toolbox), which the course already provides. The robot's position
comes from the course's `state_publisher`, on the `/state` topic.

---

## 1. Navigation (navigator.py, planning.py, control_laws.py)

**What the course already gives us:** the `BaseNavigator` class, which has a state machine with four modes:
- **ALIGN:** turns in place until it points at the start of the path.
- **TRACK:** follows the path.
- **PARK:** near the goal, turns in place to the final angle.
- **IDLE:** stopped.

It also replans on its own if the robot drifts more than 0.3 m from the path, if the path's time
runs out, or if the new map shows an obstacle on the path.

**What we wrote:**

- **Heading control (ALIGN and PARK):** proportional control, ω = kp · (desired angle − current angle),
  with the error wrapped between −π and π so it always turns the short way. kp = 2.

- **Planning (A\*):** splits the space into a 5 cm grid. Each cell can move to its 8
  neighbors (diagonals included). The cost is the distance traveled and the heuristic is the
  straight line distance to the goal. Since the straight line is never longer than the real
  path, the heuristic is *admissible* and A\* finds the cheapest path.
  The search is limited to the map's bounds (outside the map, the course's grid counts as "free").
  A cell is "free" if the course's `StochOccupancyGrid2D` says so: it looks at a window
  around the cell (7×7 cells = 35 cm) and computes the chance that at least one is occupied. This
  "inflates" the walls, so the robot never drives right against them (hard limit).
  **Cost near walls:** with a bigger window (11×11 = 55 cm) we mark cells as "near a wall".
  Driving through them costs 5× more (distance × (1 + 4)). So A\* prefers the middle of the
  street, but still accepts a narrow street when there is no other option.
  *Why two sizes?* With a single big window (9×9 with 10 cm cells, the course default) the narrow
  streets of the Gazebo city came out "closed" and A\* failed. With a single small window the robot
  cut corners and scraped walls. Using both fixes both problems.
  Detail: we don't check whether the **start** is free, because near a wall the robot can look
  like it is "inside" the inflated obstacle and the planner would fail for no reason. For the same
  reason, cells within 20 cm of the start are accepted even if they look occupied, but at a high
  cost: the path first leaves the wall zone the short way and then continues normally.
  *This showed up in Gazebo:* the map changed while the robot was against a wall, every neighbor
  looked occupied, A\* failed for every goal and the robot thought it had finished exploring. As a
  safety net, the explorer also notices when 3 goals in a row fail immediately (the problem is
  where the robot is, not the goals): it "forgives" those goals and tries again 2 s later
  (at most 3 times).
  **Goal at the edge of the free zone (fixed Dec 4):** A\* snaps the goal onto its own grid, which
  passes through the robot's position, not the map cells, so the goal can move up to 2.5 cm. A
  frontier right at the edge of the free zone (they usually are) landed inside the wall zone and A\*
  refused it instantly, even though the explorer had checked it was free. In Gazebo this stuck the
  robot in the narrow west street, the one that leads to Rudolph. Now, if the snapped goal is not
  free, A\* uses the nearest free neighbour (at most 8 cm from the requested goal, less than the
  10 cm that `BaseNavigator` counts as "arrived").

- **Smoothing (cubic spline):** the A* path is full of corners. We give each point a time
  (driving at 0.15 m/s) and fit a cubic spline x(t) and y(t) with `scipy.splrep`
  (smoothing factor 0.05). This gives the desired position, velocity and acceleration at every instant.

- **Following the trajectory (TRACK):** a *differential flatness* controller.
  The robot model is the unicycle: x' = v·cos θ, y' = v·sin θ, θ' = ω.
  Differentiating again:
  ```
  [x'']   [cos θ   −v·sin θ] [a]
  [y''] = [sin θ    v·cos θ] [ω]
  ```
  We choose x'' and y'' as "desired acceleration + PD correction" (kp = kd = 2 on the position
  and velocity errors), solve this 2×2 system for a (acceleration) and ω, and integrate a to
  get v. At v = 0 the matrix has no inverse, so we use a minimum v of 0.001.
  We also cap v at 0.2 m/s (the robot's limit) so the integrator doesn't wind up.

- **Pause and spin:** the explorer sends `/mission_cmd` = "go", "stop" or "spin". On "stop" the
  navigator publishes zero velocity; on "spin" it turns in place. When it goes back to "go", it
  **replans** to the same goal, because the old trajectory's clock kept running while it was stopped.
  *Why this way?* Only one node publishes on `/cmd_vel`. If two nodes published, they would fight each other.

## 2. Frontier exploration (frontier.py, explorer.py)

A **frontier** is the border between the area the robot already knows is free and the unknown area.
Going there reveals new map. We use the classic rule (Yamauchi, 1997): a cell is a frontier
if it is **free and known** and touches (among its 8 neighbors) an **unknown** cell. Two filters
remove noise:
- small unknown regions (fewer than 20 cells of 5 cm, i.e. less than 0.05 m²) are ignored: they are
  SLAM holes or the inside of a block, and not worth the trip;
- frontier groups with fewer than 4 cells are ignored.

Regions and groups are found with connected component labeling (`scipy.ndimage.label`)
and "touches" with a 3×3 convolution.
*Why not the HW4 rule?* In HW4 a cell is a frontier if a 13×13 window around it has ≥ 20%
unknown, 0 occupied and ≥ 30% free. In the narrow streets of the Gazebo city almost every window
touches a wall, so that rule found no frontiers at all and the robot stopped too early.
The old rule is still in the file (`frontier_mask_window`) for comparison.

The robot goes to the **closest** frontier. Details that keep it from getting stuck:
- a frontier that failed (A* found no path, or it took more than 45 s) goes on a
  **blacklist** and is not tried again;
- every 2 s it checks whether the goal is still a frontier; if that part of the map has already
  been revealed, it picks another goal instead of driving there for nothing;
- frontiers less than 25 cm from the robot are ignored.

When no frontier is left, it still waits 3 s (SLAM only publishes the new map every so often)
and gives the blacklisted goals a second chance, because the map may have changed since they
failed (at most 2 times). Only then does it print **"Finished exploring"**.
*This also came from Gazebo:* a frontier that failed early "erased" a whole corner of the map,
and that is exactly where Rudolph was.

**Search phase (SEARCH/LOOK):** the lidar sees about 3.5 m, but the camera only recognizes
Rudolph up close. So the map can be complete before the robot has passed near him.
This really happened in our tests. In that case the robot visits free spots that were more than
0.8 m from every point it has already driven through, and at each one it does a full turn
so the camera sees all around.

## 3. Perception (perception.py)

Same network as the course's `detector.py`: **SSDLite320 with MobileNetV3**, trained on the
**COCO** dataset (80 classes). It returns boxes, classes and scores. Instead of looking for a
single class, we look for three:
- "stop sign" → `/detector/stop_sign`
- "person" → `/detector/person`
- "teddy bear" → `/detector/reindeer` (COCO has no reindeer; the plush Rudolph usually comes
  out as a teddy bear; the list can be changed with the `reindeer_classes` parameter)

A detection only counts if:
1. the score is above the threshold (0.5 for the sign and the person, 0.4 for Rudolph), and
2. the box is **big enough** (fraction of the image area: 2% for the sign, 1% for the person).
   Big box = close object. That is how the robot stops **at** the sign, not 3 meters before it.

The network runs at most 5 times a second so it doesn't freeze the laptop. The image with the
boxes goes out on `/detector_image` (green = close enough, orange = seen but too far).

## 4. The mission (mission.py, used by the explorer)

A state machine. States:

| State | What it does |
|---|---|
| EXPLORE | drives to frontiers |
| STOP_SIGN | stopped for at least 6 s (the rule asks for 5; we leave margin) |
| PEDESTRIAN | stopped until nobody is seen for 2 s in a row |
| SEARCH / LOOK | looks for Rudolph after the map is done |
| CELEBRATE | prints "RUDOLPH FOUND! Christmas is saved!" and does a full turn |
| RETURN_HOME | **extra feature:** takes Rudolph back to the starting point |
| DONE / NO_TARGET | mission over (with or without Rudolph) |

**Priority:** Rudolph > pedestrian > stop sign. If the robot is stopped at the sign and a person
shows up, when the 6 s are over it stays stopped until the person leaves.

**Why doesn't it stop forever at the same sign?** After stopping, it ignores signs for
10 s, enough time to drive past it.

**Why "must see it twice in 1 s"?** One bad image can give a false positive. Requiring two
detections in a row avoids stopping by mistake.

**The traffic rules also apply on the way home** (RETURN_HOME): it stops at the sign and
waits for the pedestrian the same way.

**What if it can't get back home?** If the planner fails 30 times in a row while the robot stays in
place (about 30 s), it stops and ends the mission (DONE) with "No path home found". This showed up in
Gazebo: SLAM "jumped" about 80 cm on a long straight street and drew a wall that isn't there across
the street; without this limit the robot kept retrying forever. Rudolph has already been found at
that point, so the main part of the demo is not affected.

---

## Likely questions from the staff, with short answers

- **Why A\* and not Dijkstra?** A\* is Dijkstra with a heuristic that guides the search toward the
  goal. With an admissible heuristic it finds the same optimal path while expanding fewer nodes.
- **Why smooth the path?** The controller needs continuous desired velocity and acceleration;
  the grid path has corners and the robot can't turn instantly.
- **What is differential flatness?** For the unicycle, x and y (the "flat outputs") determine
  everything else (θ, v, ω). So we plan only x(t), y(t) and invert the model to get v and ω.
- **What is the controller's singularity?** At v = 0 the matrix is not invertible. That is why
  there is a minimum v, and why the robot uses heading control (ALIGN) when it is stopped.
- **Why replan after stopping?** The trajectory is a function of time; while stopped, the
  "desired point" kept moving and the robot would end up far from it.
- **How do you detect frontiers?** A free cell that touches a large unknown region (classic rule),
  found with a 3×3 convolution and connected components. The HW4 rule (13×13 window) failed in
  the narrow streets because every window touched a wall.
- **How does the robot stay away from walls?** Two levels: walls are "inflated" about 17 cm on each
  side (35 cm window, not allowed to pass) and there is a band of about 27 cm (55 cm window) where
  driving costs 5× more in A\*, so it prefers the middle of the street.
- **How do you know exploring is finished?** When there is no valid frontier left
  (not blacklisted and reachable).
- **What if the detector is wrong?** Score threshold, minimum box size and two detections in 1 s.
- **What is the extra feature?** After finding Rudolph, the robot takes him back to the starting
  point, obeying signs and pedestrians on the way.
- **How did you test it?** Unit tests for each part, and a 2D simulator with a fake lidar and fake
  detections that runs the real navigator and explorer (`test/` folder), plus the course's Gazebo
  (`project_city` world, with SLAM). In Gazebo the full mission worked: 3 stops of 6 s at the
  signs, a wait for the pedestrian, Rudolph found in a corner, celebration and a return to 9 cm from
  the start (figure `docs/gazebo_mission.png`). Since Gazebo has no camera, a script published
  the detections from the robot's position.
