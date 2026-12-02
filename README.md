# We Build Autonomous Robots

## Backup pipeline: `aa174_final/`

Our main code is `autonomy_repo`. The `aa174_final` folder is a separate, complete backup pipeline
(its own perception, explorer, mission and navigator) to use **only if the main pipeline fails**.
It builds alongside `autonomy_repo` but never runs unless launched. To switch, stop every
`autonomy_repo` launch first, then:

```bash
colcon build --symlink-install --packages-select aa174_final && source install/setup.bash
ros2 launch aa174_final robot.launch.py
```

Details in [aa174_final/README.md](aa174_final/README.md) and the robot checklist in
[aa174_final/CHECKLIST_ROBOT.md](aa174_final/CHECKLIST_ROBOT.md).
