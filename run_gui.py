"""
run_gui.py -- start the interactive visualizer.

    python run_gui.py
    python run_gui.py --scenario shelf --planner astar --time-limit 60

Two windows open:
  * the PyBullet 3-D window (the robot), and
  * the Control Panel (all buttons, settings, results, the flat view and a help box).
Every control and keyboard shortcut is explained inside the Control Panel itself.
"""

import argparse

from pathplanning.scenarios import scenario_names
from pathplanning.planners import PLANNERS
from pathplanning.gui.app import PlannerApp


def main():
    ap = argparse.ArgumentParser(description="Interactive path-planning visualizer.")
    ap.add_argument("--scenario", default="single_box", choices=scenario_names())
    ap.add_argument("--planner", default="rrt_star", choices=list(PLANNERS))
    ap.add_argument("--time-limit", type=float, default=30.0)
    args = ap.parse_args()
    PlannerApp(args.scenario, args.planner, args.time_limit).run()


if __name__ == "__main__":
    main()
