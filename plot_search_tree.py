"""
plot_search_tree.py -- save a "flat view" picture of one planning run: the whole
search tree, the rejected tries and the final path, seen from the top and the side.

    python plot_search_tree.py                                   # RRT* on single_box
    python plot_search_tree.py --scenario shelf --planner rrt
    python plot_search_tree.py --scenario shelf --all            # every planner, one PNG each
    python plot_search_tree.py --planner astar --set step_size=0.3 --time-limit 20
    python plot_search_tree.py --no-rejected                     # hide the red x's
    python plot_search_tree.py --smoothing none                  # draw the raw path only

Pictures are saved to  results/trees/tree_<scenario>_<planner>.png
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathplanning.robot_world import RobotWorld, PROJECT_FOLDER
from pathplanning.scenarios import get_scenario, scenario_names
from pathplanning.planners import PLANNERS, make_planner
from pathplanning.search_replay import SearchReplay
from pathplanning.flat_view import FlatView
from pathplanning.smoothing import smooth_path, METHODS


def main():
    ap = argparse.ArgumentParser(description="Save the explored search tree as top/side images.")
    ap.add_argument("--scenario", default="single_box", choices=scenario_names())
    ap.add_argument("--planner", default="rrt_star", choices=list(PLANNERS))
    ap.add_argument("--all", action="store_true", help="make one picture for every planner")
    ap.add_argument("--time-limit", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", action="append", default=[], metavar="SETTING=VALUE",
                    help="planner setting, e.g. --set step_size=0.3")
    ap.add_argument("--no-rejected", action="store_true", help="don't draw rejected tries")
    ap.add_argument("--smoothing", default="shortcut+round", choices=METHODS,
                    help="also draw the smoothed path (raw path then shown dashed)")
    args = ap.parse_args()

    settings = dict(text.split("=", 1) for text in args.set)
    obstacles, start, goal = get_scenario(args.scenario)
    world = RobotWorld(gui=False)
    world.set_obstacles(obstacles)
    out_dir = os.path.join(PROJECT_FOLDER, "results", "trees")
    os.makedirs(out_dir, exist_ok=True)

    for name in (list(PLANNERS) if args.all else [args.planner]):
        planner = make_planner(name, world, time_limit=args.time_limit, seed=args.seed,
                               record_search=True, **(settings if not args.all else {}))
        result = planner.plan(start, goal)
        print(result.summary())

        replay = SearchReplay(result.search_log, world)
        replay.advance_to(replay.n_events)            # jump to the end of the search

        fig = plt.figure(figsize=(14, 6.2))
        view = FlatView(fig)
        view.set_obstacles(obstacles)
        view.set_start_goal(world.tool_position(start), world.tool_position(goal))
        view.set_tree(replay.all_segments())
        if not args.no_rejected:
            view.set_rejected(replay.rejected)
        outcome = f"NO PATH ({result.stop_reason})"
        if result.success:
            outcome = f"cost {result.path_cost:.2f} rad"
            if args.smoothing == "none":
                view.set_path(world.tool_path(result.path))
            else:
                smoothed, info = smooth_path(world, result.path, args.smoothing)
                view.set_raw_path(world.tool_path(result.path))
                view.set_path(world.tool_path(smoothed))
                outcome += f", smoothed {info['cost']:.2f} rad"
        view.set_title(f"{result.planner} on '{args.scenario}' - tool-tip positions of every explored pose "
                       f"({replay.n_nodes:,} nodes, {replay.n_rejects:,} rejected, "
                       f"{result.time_s:.2f} s, {outcome})")
        fig.tight_layout()
        path = os.path.join(out_dir, f"tree_{args.scenario}_{name}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print("saved", path)
    world.close()


if __name__ == "__main__":
    main()
