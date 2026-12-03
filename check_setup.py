"""
check_setup.py -- a quick self-test. Run it after installing, after changing a
scenario, or after adding a planner:

    python check_setup.py

It checks, and prints PASS / FAIL for each:
  1. the needed libraries can be imported (and tkinter, which the GUI needs)
  2. the robot file loads in PyBullet
  3. every scenario's start and goal poses are collision-free
  4. every registered planner finds a path in the empty scenario
Takes well under a minute.
"""

import sys
import platform

failures = 0


def warn(text):
    print("  WARN  " + text)


def report(ok, text):
    global failures
    print(("  PASS  " if ok else "  FAIL  ") + text)
    if not ok:
        failures += 1


print(f"Python {platform.python_version()} on {platform.platform()}\n")

print("1. Libraries")
missing = []
for name in ["numpy", "pybullet", "matplotlib"]:
    try:
        __import__(name)
        from importlib.metadata import version     # reads the installed version number
        report(True, f"{name} {version(name)}")
    except ImportError as error:
        report(False, f"{name} is missing ({error}) -> pip install -r requirements.txt")
        missing.append(name)
try:
    import tkinter
    report(True, f"tkinter {tkinter.TkVersion} (needed only for the GUI)")
except ImportError:
    warn("tkinter is missing - the benchmark and plots still work, but the GUI needs it.\n"
         "        Linux/Jetson: sudo apt install python3-tk   Windows: reinstall Python with 'tcl/tk' ticked")
if missing:                       # the remaining checks can't run without these
    sys.exit(1)

import numpy as np
from pathplanning.robot_world import RobotWorld
from pathplanning.scenarios import get_scenario, scenario_names
from pathplanning.planners import PLANNERS, make_planner

print("\n2. Robot")
world = RobotWorld(gui=False)
report(world.dof == 6, f"UR5e loaded with {world.dof} joints")

print("\n3. Scenarios (start and goal must not be in collision)")
for name in scenario_names():
    obstacles, start, goal = get_scenario(name)
    world.set_obstacles(obstacles)
    report(world.is_pose_free(start), f"{name}: start pose is collision-free")
    report(world.is_pose_free(goal), f"{name}: goal pose is collision-free")

print("\n4. Planners (each must solve the empty scenario within 10 s)")
obstacles, start, goal = get_scenario("empty")
world.set_obstacles(obstacles)
for name in PLANNERS:
    result = make_planner(name, world, time_limit=10, seed=0).plan(start, goal)
    ok = result.success and np.allclose(result.path[0], start) and np.allclose(result.path[-1], goal)
    report(ok, result.summary())
world.close()

print("\n" + ("ALL CHECKS PASSED" if failures == 0 else f"{failures} CHECK(S) FAILED - see above"))
sys.exit(1 if failures else 0)
