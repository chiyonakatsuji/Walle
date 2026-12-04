#!/usr/bin/env bash
# Offline tests: no ROS, no Gazebo, no robot needed. Needs python3 with numpy + scipy.
# The end-to-end test also needs the course library: clone
#   https://github.com/StanfordASL/asl-tb3-utils  and set ASL_TB3_LIB=<that>/asl_tb3_lib
# (on the course VM it is usually ~/autonomy_ws/src/asl-tb3-utils/asl_tb3_lib).
set -e
cd "$(dirname "$0")"
python3 test/test_units.py
python3 test/test_perception_logic.py
python3 test/sim_e2e.py
