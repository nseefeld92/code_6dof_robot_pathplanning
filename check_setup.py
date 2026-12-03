"""
check_setup.py -- a quick self-test. Run it after installing, after changing a
scenario, or after adding a planner:

    python check_setup.py

It checks, and prints PASS / FAIL for each:
  1. the needed libraries can be imported (and tkinter, which the GUI needs)
  2. the robot file loads in PyBullet
  3. every scenario's start and goal poses are collision-free
  4. every registered planner finds a path in the empty scenario
  5. path smoothing returns a collision-free path that is not longer (also re-checked
     at 10x finer resolution, to catch collisions hidden between checked poses)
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
print("\n5. Path smoothing (smoothed path must be collision-free and not longer)")
from pathplanning.smoothing import smooth_path
obstacles, start, goal = get_scenario("single_box")
world.set_obstacles(obstacles)
raw = make_planner("rrt", world, time_limit=10, seed=0).plan(start, goal)
if raw.success:
    smoothed, info = smooth_path(world, raw.path, "shortcut+round")
    free = all(world.is_motion_free(a, b) for a, b in zip(smoothed[:-1], smoothed[1:]))
    # Re-check every move 10x finer (0.005 rad) for collisions hiding between checks.
    fine = RobotWorld(gui=False, edge_resolution=world.edge_resolution / 10)
    fine.set_obstacles(obstacles)
    free = free and all(fine.is_motion_free(a, b) for a, b in zip(smoothed[:-1], smoothed[1:]))
    fine.close()
    ends = np.allclose(smoothed[0], start) and np.allclose(smoothed[-1], goal)
    report(free and ends and info["cost"] <= info["raw_cost"] + 1e-9,
           f"RRT path {info['raw_cost']:.2f} rad -> smoothed {info['cost']:.2f} rad "
           f"({len(smoothed)} waypoints, {info['time_s'] * 1000:.0f} ms)")
else:
    report(False, "RRT found no path to smooth")
world.close()

print("\n" + ("ALL CHECKS PASSED" if failures == 0 else f"{failures} CHECK(S) FAILED - see above"))
sys.exit(1 if failures else 0)
