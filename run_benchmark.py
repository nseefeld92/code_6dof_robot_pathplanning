"""
run_benchmark.py -- run every planner on every scenario several times and save the numbers.

This is where the comparison data for the presentation comes from. It runs WITHOUT
a window (much faster) and without the GUI's search diary (so timing is fair).

EXAMPLES (type these in a terminal, in the project folder)
    python run_benchmark.py                          # default: all planners/scenarios, 5 trials, 30 s limit
    python run_benchmark.py --quick                  # tiny run (~1-2 min) to check everything works
    python run_benchmark.py --trials 10 --time-limit 60
    python run_benchmark.py --scenarios shelf --planners rrt rrt_star
    python run_benchmark.py --set astar.step_size=0.3 --set rrt_star.max_iterations=8000
    python run_benchmark.py --astar-sweep 0.15 0.2 0.3 0.4    # also test several A* step sizes
    python run_benchmark.py --memory                 # also measure peak memory (slower!)
    python run_benchmark.py --smoothing shortcut     # how found paths are smoothed afterwards

OUTPUT: a new folder  results/run_<date>_<time>/  containing
    runs.json      every single run, including the cost-vs-time and growth histories
    summary.csv    one row per (experiment, scenario, planner) with averages -- opens in Excel
    config.json    the exact options used (so you can say how the data was made)
Then run  `python make_plots.py`  to turn the newest results folder into graphs.

PATH SMOOTHING: after each successful run, the path is also smoothed (see
pathplanning/smoothing.py) OUTSIDE the planning stopwatch, and the smoothed cost,
smoothing time and smoothing collision checks are recorded next to the raw numbers.

WHAT "TRIALS" MEANS: RRT and RRT* use random numbers, so each trial uses a different
random seed (0, 1, 2, ...) and we report the average and spread. A* is deterministic
(it would give the identical answer every time), so it runs once per scenario.
"""

import argparse
import csv
import json
import os
import platform
import time

import numpy as np

from pathplanning.robot_world import RobotWorld, PROJECT_FOLDER
from pathplanning.scenarios import get_scenario, scenario_names
from pathplanning.planners import PLANNERS, make_planner
from pathplanning.smoothing import smooth_path, METHODS


def parse_settings(set_options):
    """Turn ["astar.step_size=0.3", ...] into {"astar": {"step_size": "0.3"}, ...}.
    (The planner converts the text to the right type itself.)"""
    result = {}
    for text in set_options:
        try:
            left, value = text.split("=", 1)
            planner_name, setting = left.split(".", 1)
        except ValueError:
            raise SystemExit(f"--set must look like planner.setting=value, got '{text}'")
        if planner_name not in PLANNERS:
            raise SystemExit(f"--set: unknown planner '{planner_name}' (known: {list(PLANNERS)})")
        result.setdefault(planner_name, {})[setting] = value
    return result


def run_one(world, planner_name, scenario, seed, time_limit, settings, experiment, measure_memory,
            smoothing="shortcut+round", smoothing_gap_cm=1.0):
    """Plan once and return a dictionary with every number we record."""
    obstacles, start, goal = get_scenario(scenario)
    planner = make_planner(planner_name, world, time_limit=time_limit, seed=seed, **settings)
    r = planner.plan(start, goal, measure_memory=measure_memory)
    # Tool-tip travel in meters: easier to picture than radians. Computed AFTER the
    # timer stopped, so it does not affect the planning time.
    tool_m = float("nan")
    smooth = {"method": smoothing, "cost": float("nan"), "time_s": float("nan"), "checks": 0}
    smoothed_waypoints = 0
    if r.success:
        pts = world.tool_path(r.path)
        tool_m = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        # Smoothing is post-processing: it runs after the planner's stopwatch stopped,
        # and has its own time and collision-check counts.
        smoothed_path, smooth = smooth_path(world, r.path, smoothing,
                                            clearance=smoothing_gap_cm / 100)
        smoothed_waypoints = len(smoothed_path)
    return {
        "experiment": experiment, "scenario": scenario,
        "planner": planner_name, "label": r.planner, "seed": seed,
        "success": r.success, "time_s": r.time_s, "first_solution_s": r.first_solution_s,
        "path_cost_rad": r.path_cost, "tool_path_m": tool_m, "waypoints": len(r.path),
        "collision_checks": r.collision_checks, "nodes_stored": r.nodes_stored,
        "iterations": r.iterations, "peak_memory_kb": r.peak_memory_kb,
        "smoothing": smooth["method"], "smoothing_gap_cm": smoothing_gap_cm,
        "smoothed_cost_rad": smooth["cost"],
        "smoothing_s": smooth["time_s"], "smoothing_checks": smooth["checks"],
        "smoothed_waypoints": smoothed_waypoints,
        "stop_reason": r.stop_reason, "time_limit": time_limit, "settings": r.settings,
        "cost_history": r.cost_history, "progress": r.progress,
    }


def summarize(runs):
    """Group runs by (experiment, scenario, planner, settings) and average them."""
    groups = {}
    for run in runs:
        key = (run["experiment"], run["scenario"], run["label"], json.dumps(run["settings"], sort_keys=True))
        groups.setdefault(key, []).append(run)

    def mean_std(values):
        values = [v for v in values if v == v]          # drop NaN (v == v is False only for NaN)
        if not values:
            return float("nan"), float("nan")
        return float(np.mean(values)), float(np.std(values))

    rows = []
    for (experiment, scenario, label, settings), group in groups.items():
        ok = [r for r in group if r["success"]]
        row = {"experiment": experiment, "scenario": scenario, "planner": label,
               "runs": len(group), "success_rate": len(ok) / len(group)}
        # Time and work are averaged over ALL runs (a failed run used its whole budget);
        # path quality is averaged over successful runs only.
        for name in ["time_s", "collision_checks", "nodes_stored", "iterations", "peak_memory_kb"]:
            row[name + "_mean"], row[name + "_std"] = mean_std([r[name] for r in group])
        for name in ["first_solution_s", "path_cost_rad", "tool_path_m", "waypoints",
                     "smoothed_cost_rad", "smoothing_s", "smoothing_checks"]:
            row[name + "_mean"], row[name + "_std"] = mean_std([r[name] for r in ok])
        row["settings"] = settings
        rows.append(row)
    return rows


def main():
    # argparse reads the options typed after "python run_benchmark.py".
    ap = argparse.ArgumentParser(description="Compare the planners on all scenarios.")
    ap.add_argument("--scenarios", nargs="+", default=scenario_names(), choices=scenario_names())
    ap.add_argument("--planners", nargs="+", default=list(PLANNERS), choices=list(PLANNERS))
    ap.add_argument("--trials", type=int, default=5, help="runs per randomized planner per scenario")
    ap.add_argument("--time-limit", type=float, default=30.0, help="seconds per planning run")
    ap.add_argument("--set", action="append", default=[], metavar="PLANNER.SETTING=VALUE",
                    help="change a planner setting, e.g. --set astar.step_size=0.3")
    ap.add_argument("--astar-sweep", nargs="*", type=float, default=None, metavar="STEP",
                    help="also run A* at these step sizes, with both heuristics")
    ap.add_argument("--memory", action="store_true", help="measure peak memory (makes runs slower)")
    ap.add_argument("--quick", action="store_true", help="tiny test run: 2 trials, 10 s limit")
    ap.add_argument("--smoothing", default="shortcut+round", choices=METHODS,
                    help="how each found path is smoothed afterwards (recorded separately)")
    ap.add_argument("--smoothing-gap", type=float, default=1.0, metavar="CM",
                    help="safety gap (cm) that new smoothed moves keep from obstacles "
                         "(see pathplanning/smoothing.py; 0 = off)")
    args = ap.parse_args()

    if args.quick:
        args.trials, args.time_limit = 2, 10.0
        if args.astar_sweep is None:
            args.astar_sweep = [0.3, 0.4]
    settings = parse_settings(args.set)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(PROJECT_FOLDER, "results", f"run_{stamp}")
    os.makedirs(out_dir, exist_ok=True)

    # The list of jobs: (experiment, planner, scenario, seed, settings)
    jobs = []
    for scenario in args.scenarios:
        for name in args.planners:
            trials = args.trials if PLANNERS[name].USES_RANDOMNESS else 1
            for seed in range(trials):
                jobs.append(("main", name, scenario, seed, settings.get(name, {})))
    if args.astar_sweep and "astar" in PLANNERS:
        for scenario in args.scenarios:
            for heuristic in ["manhattan", "euclidean"]:
                for step in args.astar_sweep:
                    s = dict(settings.get("astar", {}), step_size=step, heuristic=heuristic)
                    jobs.append(("astar_sweep", "astar", scenario, 0, s))

    print(f"Running {len(jobs)} planning jobs (time limit {args.time_limit:.0f} s each) ...")
    print(f"Results folder: {out_dir}\n")
    world = RobotWorld(gui=False)
    current_scenario = None
    runs = []
    t_start = time.time()
    for n, (experiment, name, scenario, seed, s) in enumerate(jobs, start=1):
        if scenario != current_scenario:                   # only rebuild obstacles when needed
            world.set_obstacles(get_scenario(scenario)[0])
            current_scenario = scenario
        run = run_one(world, name, scenario, seed, args.time_limit, s, experiment, args.memory,
                      args.smoothing, args.smoothing_gap)
        runs.append(run)
        extra = f" step={s['step_size']} {s['heuristic']}" if experiment == "astar_sweep" else f" seed={seed}"
        status = (f"cost {run['path_cost_rad']:.2f} rad -> smoothed {run['smoothed_cost_rad']:.2f}"
                  if run["success"] else f"FAILED ({run['stop_reason']})")
        print(f"[{n:3d}/{len(jobs)}] {scenario:11s} {run['label']:5s}{extra:22s} "
              f"{run['time_s']:7.2f} s  {status}")
    world.close()

    # ---- save ----
    with open(os.path.join(out_dir, "runs.json"), "w") as f:
        json.dump(runs, f)
    rows = summarize(runs)
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    config = vars(args).copy()
    config.update({"computer": platform.platform(), "python": platform.python_version(),
                   "processor": platform.processor() or platform.machine(),
                   "total_minutes": (time.time() - t_start) / 60})
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # ---- print a short table ----
    print("\nSUMMARY (main experiment)")
    print(f"{'scenario':11s} {'planner':6s} {'success':>7s} {'time [s]':>9s} {'1st path [s]':>12s} "
          f"{'cost [rad]':>10s} {'smoothed':>9s} {'checks':>9s} {'nodes':>8s}")
    for r in rows:
        if r["experiment"] != "main":
            continue
        print(f"{r['scenario']:11s} {r['planner']:6s} {r['success_rate']:7.0%} {r['time_s_mean']:9.2f} "
              f"{r['first_solution_s_mean']:12.2f} {r['path_cost_rad_mean']:10.2f} "
              f"{r['smoothed_cost_rad_mean']:9.2f} "
              f"{r['collision_checks_mean']:9.0f} {r['nodes_stored_mean']:8.0f}")
    print(f"\nSaved to {out_dir}\nNext: python make_plots.py")


# This "if" means: only run main() when this file is started directly
# (python run_benchmark.py), not when another file imports it.
if __name__ == "__main__":
    main()
