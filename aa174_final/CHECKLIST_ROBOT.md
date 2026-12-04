# Robot test checklist (one page)

**Before:** pull the Walle repo (it has `aa174_final` inside), stop any `autonomy_repo` launch, run `colcon build` and then `source install/setup.bash`.
Bring up the robot **with the camera**, the way the TAs show you. On the laptop:
```bash
ros2 launch aa174_final robot.launch.py
```
In RViz, add an *Image* display on the `/detector_image` topic.
- **Green box:** close enough to count.
- **Orange box:** seen, but too far.
- **Gray box:** an object the code ignores (only shows in the debug mode of step 1).

## 1. Rudolph's label (about 10 min)
- [ ] Turn on debug mode: `ros2 param set /aa174_perception show_all_classes true`
- [ ] Put Rudolph in front of the camera at 0.5 m, 1 m and 2 m. Write down the **label** and the **p** (score) for each.
- [ ] If the label is not `teddy bear`, add the label that showed up, for example:
  `ros2 param set /aa174_perception reindeer_classes "['teddy bear', 'dog']"`
- [ ] If the score p stays below 0.4, lower the minimum score: `ros2 param set /aa174_perception reindeer_threshold 0.3`
- [ ] Check that `ros2 topic echo /detector/reindeer` shows `true` with Rudolph in view and `false` without him.
- [ ] Write down the **largest distance at which he is always detected** (e.g. 1 m). The explorer's `search_radius` (0.8 m) must not be bigger than that: in Gazebo the robot found Rudolph from 0.71 m without getting closer. If it is smaller: `ros2 param set /frontier_explorer search_radius 0.5`
- [ ] Turn debug off: `... show_all_classes false`

## 2. Stopping distance at the stop sign
- [ ] Bring the sign slowly toward the camera and watch the `a=` number on the box: it is the fraction of the image the box covers.
- [ ] At the distance where the robot **should** stop, write down the `a=`. Use that value:
  `ros2 param set /aa174_perception stop_sign_min_area <value>`. A bigger number makes the robot stop closer.
- [ ] Let the robot drive up to the sign. The terminal should show `STOP_SIGN` and then `Stopped 6.0s`.
  The rule asks for at least 5 s stopped.
- [ ] Pedestrian: stand in front of the robot (it waits), then step away. It starts driving again about 2 s later.
  If it stops too far away, raise `person_min_area` (the default is 0.01).

## 3. Distance from walls
- [ ] Let the robot explore for 2 or 3 minutes and watch the corners and the narrow streets.
- [ ] **If it scrapes the walls,** raise both windows by 2 and make the explorer use the same window as the navigator:
  ```bash
  ros2 param set /navigator occupancy_window 9
  ros2 param set /navigator comfort_window 13
  ros2 param set /frontier_explorer occupancy_window 9
  ```
- [ ] **If it refuses to enter narrow streets** (`Giving up on ... goal` warnings), use 5 instead of 7 in both `occupancy_window`s.
- [ ] If it drives too fast in the turns, lower the speed: `ros2 param set /navigator v_desired 0.12`

## 4. What to write down (for Friday's demo and for the explanations grade)
- [ ] Rudolph's label and score at each distance, and the final value of `reindeer_classes`.
- [ ] The sign's `a=` at the stopping distance, and the final value of `stop_sign_min_area`.
- [ ] The final values of `occupancy_window` and `comfort_window`, and whether the robot touched any wall.
- [ ] The time until `Finished exploring` shows up and the time for the whole mission.
- [ ] A short video of one full run, if possible.
- [ ] **Make the changes permanent:** change the default value in the `p(...)` or `declare_parameter(...)` line
  of the script, in `scripts/perception.py`, `scripts/navigator.py` or `scripts/explorer.py`.
  `ros2 param set` only lasts until you close the program.
