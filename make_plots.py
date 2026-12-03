"""
make_plots.py -- turn benchmark results into graphs for the presentation.

    python make_plots.py                         # uses the NEWEST results/run_... folder
    python make_plots.py --run results/run_20261203_101500

Graphs are saved into  <run folder>/plots/ :
    1_comparison_bars.png     success rate, time to first path, total time, path cost,
                              collision checks, nodes stored -- per scenario, per planner
    2_cost_vs_time.png        path cost vs. time: RRT* keeps improving ("anytime"),
                              RRT and A* are single points
    3_astar_step_sweep.png    A* time and memory vs. grid step size (curse of dimensionality)
                              -- only if the benchmark was run with --astar-sweep
    4_empirical_complexity.png  log-log growth of time and collision checks vs. nodes stored,
                              with the fitted slope (the "empirical big-O exponent")
    5_smoothing.png           path cost before (pale) and after (solid) path smoothing
    summary_table.md          a Markdown table you can paste into slides/notes

HOW TO READ THE COMPLEXITY PLOT: on a log-log plot, y = c * n^k is a straight line with
slope k. So a slope of ~1 means the work grows linearly with the tree size (O(n)),
a slope of ~2 means quadratic (O(n^2)), and so on.
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")                   # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np

from pathplanning.robot_world import PROJECT_FOLDER
from pathplanning.planners import PLANNERS

# One fixed color per planner, in registry order (A* blue, RRT orange, RRT* aqua,
# Informed RRT* violet, ...). Checked for color-blind separation with a palette validator.
# Colors follow the planner, never its rank, so they are the same in every graph.
PALETTE = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#f2a600", "#ee7fac", "#008a17", "#ec4647"]
PLANNER_ORDER = [cls.LABEL for cls in PLANNERS.values()]
TEXT = "#333333"
GRID = "#e5e5e5"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#888888", "axes.labelcolor": TEXT,
    "xtick.color": TEXT, "ytick.color": TEXT, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
})


def color_of(label):
    index = PLANNER_ORDER.index(label) if label in PLANNER_ORDER else len(PLANNER_ORDER)
    return PALETTE[index % len(PALETTE)]


def nanmean(values):
    values = [v for v in values if v == v]
    return float(np.mean(values)) if values else float("nan")


def nanstd(values):
    values = [v for v in values if v == v]
    return float(np.std(values)) if values else float("nan")


def style(ax):
    ax.grid(True, axis="y", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------- 1
def plot_bars(runs, out):
    main = [r for r in runs if r["experiment"] == "main"]
    scenarios = list(dict.fromkeys(r["scenario"] for r in main))     # keeps order, no duplicates
    planners = [p for p in PLANNER_ORDER if any(r["label"] == p for r in main)]
    time_limit = main[0]["time_limit"]

    # (title, how to get the value from a group of runs, log scale?, only successful runs?)
    metrics = [
        ("Success rate [%]", lambda g: [100.0 * np.mean([r["success"] for r in g])], False),
        ("Time to first path [s]", lambda g: [r["first_solution_s"] for r in g if r["success"]], True),
        (f"Total planning time [s]  (limit {time_limit:.0f} s)", lambda g: [r["time_s"] for r in g], True),
        ("Path cost [rad of joint motion]", lambda g: [r["path_cost_rad"] for r in g if r["success"]], False),
        ("Collision checks (work done)", lambda g: [r["collision_checks"] for r in g], True),
        ("Nodes stored (memory / space)", lambda g: [r["nodes_stored"] for r in g], True),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    width = 0.8 / len(planners)
    x = np.arange(len(scenarios))
    for ax, (title, getter, log) in zip(axes.flat, metrics):
        for k, planner in enumerate(planners):
            means, stds = [], []
            for sc in scenarios:
                group = [r for r in main if r["scenario"] == sc and r["label"] == planner]
                vals = getter(group) if group else []
                means.append(nanmean(vals))
                stds.append(nanstd(vals))
            pos = x - 0.4 + width * (k + 0.5)
            heights = np.nan_to_num(means, nan=0.0)
            ax.bar(pos, heights, width * 0.92, yerr=np.nan_to_num(stds), color=color_of(planner),
                   label=planner, capsize=3, error_kw={"elinewidth": 0.8, "ecolor": "#555555"})
            for px, m in zip(pos, means):
                if m != m:                                   # NaN: no successful run
                    ax.text(px, ax.get_ylim()[0] if log else 0, "no\npath", ha="center",
                            va="bottom", fontsize=7, color="#555555")
        ax.set_title(title, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios)
        if log:
            ax.set_yscale("log")
        style(ax)
    axes.flat[0].legend(title="planner", fontsize=9)
    fig.suptitle("Planner comparison per scenario (bars = mean, whiskers = std over trials; "
                 "log scale where values span decades)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------- 2
def plot_cost_vs_time(runs, out):
    main = [r for r in runs if r["experiment"] == "main"]
    scenarios = list(dict.fromkeys(r["scenario"] for r in main))
    fig, axes = plt.subplots(1, len(scenarios), figsize=(5.2 * len(scenarios), 5.0), squeeze=False)
    for ax, sc in zip(axes[0], scenarios):
        for planner in PLANNER_ORDER:
            group = [r for r in main if r["scenario"] == sc and r["label"] == planner and r["success"]]
            if not group:
                continue
            c = color_of(planner)
            # "Anytime" planners keep running after their first path (RRT*, Informed RRT*).
            anytime = np.mean([r["time_s"] for r in group]) > 1.5 * np.mean([r["first_solution_s"] for r in group]) + 0.05
            if anytime:
                # One thin step line per trial, then a thick median line on a common time grid.
                # The median starts only once EVERY successful trial has a path; otherwise
                # late-finishing trials joining the median would make it jump upward.
                t_end = max(r["time_s"] for r in group)
                t_all = max(r["first_solution_s"] for r in group)
                grid = np.linspace(t_all, t_end, 300)
                curves = []
                for r in group:
                    hist = r["cost_history"] + [[r["time_s"], r["cost_history"][-1][1]]]
                    t, cost = np.array(hist).T
                    ax.step(t, cost, where="post", color=c, alpha=0.25, linewidth=1)
                    # value of the step curve at each grid time (NaN before the first path)
                    idx = np.searchsorted(t, grid, side="right") - 1
                    curves.append(np.where(idx >= 0, cost[np.clip(idx, 0, None)], np.nan))
                median = np.median(np.array(curves), axis=0)
                # Alternate solid / dashed so overlapping medians stay visible.
                style = "-" if PLANNER_ORDER.index(planner) % 2 == 0 else "--"
                ax.plot(grid, median, style, color=c, linewidth=2.4, label=f"{planner} (median of {len(group)})")
            else:
                ts = [r["time_s"] for r in group]
                cs = [r["path_cost_rad"] for r in group]
                ax.scatter(ts, cs, color=c, s=40, edgecolors="white", linewidths=1, zorder=3,
                           label=f"{planner} ({len(group)} run{'s' if len(group) > 1 else ''})")
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set_title(sc)
        ax.set_xlabel("planning time [s]  (symlog scale)")
        ax.set_ylabel("best path cost so far [rad]")
        ax.grid(True, color=GRID, linewidth=0.7)
        # Legend below the plot so it never hides a data point.
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    fig.suptitle("Path cost vs. time - anytime planners (lines) keep searching after their first path; "
                 "A* and RRT (dots) stop at one answer",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------- 3
def plot_astar_sweep(runs, out):
    sweep = [r for r in runs if r["experiment"] == "astar_sweep"]
    if not sweep:
        return False
    scenarios = list(dict.fromkeys(r["scenario"] for r in sweep))
    styles = {"manhattan": ("-", "o", "#257de0"), "euclidean": ("--", "s", "#6a4ce2")}
    fig, axes = plt.subplots(2, len(scenarios), figsize=(5 * len(scenarios), 7.5), squeeze=False)
    time_limit = sweep[0]["time_limit"]
    for col, sc in enumerate(scenarios):
        for heuristic, (ls, marker, c) in styles.items():
            group = sorted([r for r in sweep if r["scenario"] == sc and r["settings"]["heuristic"] == heuristic],
                           key=lambda r: r["settings"]["step_size"])
            if not group:
                continue
            steps = [r["settings"]["step_size"] for r in group]
            for row, key in enumerate(["time_s", "nodes_stored"]):
                ax = axes[row][col]
                ax.plot(steps, [r[key] for r in group], ls, color=c, linewidth=1.8, label=f"{heuristic} heuristic")
                for r in group:              # filled marker = path found, hollow = failed
                    ax.scatter(r["settings"]["step_size"], r[key], marker=marker, s=50, zorder=3,
                               color=c if r["success"] else "white", edgecolors=c, linewidths=1.5)
        for row, (ylabel) in enumerate(["planning time [s]", "grid points stored"]):
            ax = axes[row][col]
            ax.set_yscale("log")
            ax.set_xlabel("A* step size [rad]  (smaller = finer grid)")
            ax.set_ylabel(ylabel)
            ax.grid(True, color=GRID, linewidth=0.7)
            if row == 0:
                ax.set_title(sc)
                ax.axhline(time_limit, color="#999999", linewidth=1, linestyle=":")
                ax.text(ax.get_xlim()[1], time_limit, " time limit", va="bottom", ha="right",
                        fontsize=8, color="#666666")
        axes[0][col].legend(fontsize=8, title="filled = path found\nhollow = failed", title_fontsize=7)
    fig.suptitle("A* vs. grid step size: the full 6-D grid has (2*pi / step)^6 points "
                 f"(step 0.2 -> {(2 * np.pi / 0.2) ** 6:.1e} points) - the curse of dimensionality",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------- 4
def plot_complexity(runs, out):
    main = [r for r in runs if r["experiment"] == "main"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, (key_idx, ylabel) in zip(axes, [(0, "elapsed time [s]"), (2, "collision checks so far")]):
        for planner in PLANNER_ORDER:
            xs, ys = [], []
            for r in main:
                if r["label"] != planner:
                    continue
                for sample in r["progress"]:           # (time, nodes, checks)
                    if sample[1] >= 20 and sample[key_idx] > 0:
                        xs.append(sample[1])
                        ys.append(sample[key_idx])
            if len(xs) < 5:
                continue
            c = color_of(planner)
            ax.scatter(xs, ys, s=6, color=c, alpha=0.35, linewidths=0)
            # Fit a straight line on the log-log plot: log y = a + k log n  ->  y ~ n^k
            k, a = np.polyfit(np.log10(xs), np.log10(ys), 1)
            xfit = np.logspace(np.log10(min(xs)), np.log10(max(xs)), 50)
            ax.plot(xfit, 10 ** a * xfit ** k, color=c, linewidth=2, label=f"{planner}: slope {k:.2f}  (~n^{k:.1f})")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("nodes stored n (tree / grid size)")
        ax.set_ylabel(ylabel)
        ax.grid(True, which="both", color=GRID, linewidth=0.6)
        ax.legend(fontsize=8)
    axes[0].set_title("Time vs. size: slope = empirical exponent")
    axes[1].set_title("Collision checks vs. size")
    fig.suptitle("Empirical complexity (all scenarios, sampled during every run). "
                 "Slope 1 = linear growth, slope 2 = quadratic.", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------- 5
def plot_smoothing(runs, out):
    main = [r for r in runs if r["experiment"] == "main" and r["success"] and "smoothed_cost_rad" in r]
    if not main:
        return False
    scenarios = list(dict.fromkeys(r["scenario"] for r in main))
    planners = [p for p in PLANNER_ORDER if any(r["label"] == p for r in main)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    width = 0.8 / len(planners)
    x = np.arange(len(scenarios))
    for k, planner in enumerate(planners):
        raw, smooth, cut, t_ms = [], [], [], []
        for sc in scenarios:
            g = [r for r in main if r["scenario"] == sc and r["label"] == planner]
            raw.append(nanmean([r["path_cost_rad"] for r in g]))
            smooth.append(nanmean([r["smoothed_cost_rad"] for r in g]))
            t_ms.append(1000 * nanmean([r["smoothing_s"] for r in g]))
        pos = x - 0.4 + width * (k + 0.5)
        c = color_of(planner)
        # pale bar = raw cost, solid bar in front = smoothed cost
        axes[0].bar(pos, np.nan_to_num(raw), width * 0.9, color=c, alpha=0.3, edgecolor=c, linewidth=1)
        axes[0].bar(pos, np.nan_to_num(smooth), width * 0.55, color=c, label=planner)
        axes[1].bar(pos, np.nan_to_num(t_ms), width * 0.9, color=c, label=planner)
    axes[0].set_title("Path cost: pale = raw planner path, solid = after smoothing")
    axes[0].set_ylabel("path cost [rad]")
    axes[1].set_title("Extra time spent smoothing (after planning)")
    axes[1].set_ylabel("milliseconds")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios)
        style(ax)
    axes[0].legend(title="planner", fontsize=9)
    method = main[0].get("smoothing", "")
    fig.suptitle(f"Path smoothing ({method}): shortcutting + corner rounding, collision-checked", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------- table
def write_table(runs, out):
    main = [r for r in runs if r["experiment"] == "main"]
    lines = ["| scenario | planner | success | time [s] | first path [s] | path cost [rad] | smoothed cost [rad] | tool path [m] | collision checks | nodes stored |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for sc in dict.fromkeys(r["scenario"] for r in main):
        for planner in PLANNER_ORDER:
            g = [r for r in main if r["scenario"] == sc and r["label"] == planner]
            if not g:
                continue
            ok = [r for r in g if r["success"]]
            f = lambda vals, fmt: fmt.format(nanmean(vals)) if ok or vals else "-"
            lines.append(
                f"| {sc} | {planner} | {len(ok)}/{len(g)} | {nanmean([r['time_s'] for r in g]):.2f} | "
                f"{nanmean([r['first_solution_s'] for r in ok]):.2f} | {nanmean([r['path_cost_rad'] for r in ok]):.2f} | "
                f"{nanmean([r.get('smoothed_cost_rad', float('nan')) for r in ok]):.2f} | "
                f"{nanmean([r['tool_path_m'] for r in ok]):.2f} | {nanmean([r['collision_checks'] for r in g]):,.0f} | "
                f"{nanmean([r['nodes_stored'] for r in g]):,.0f} |")
    text = "\n".join(lines).replace("nan", "-")
    with open(out, "w") as fh:
        fh.write(text + "\n\nTimes, checks and nodes are averaged over all runs (a failed run used "
                        "its whole time budget); path cost and first-path time over successful runs.\n")
    return text


def main():
    ap = argparse.ArgumentParser(description="Make comparison graphs from benchmark results.")
    ap.add_argument("--run", help="results folder (default: the newest results/run_*)")
    args = ap.parse_args()
    run_dir = args.run
    if run_dir is None:
        folders = sorted(glob.glob(os.path.join(PROJECT_FOLDER, "results", "run_*")))
        folders = [f for f in folders if os.path.exists(os.path.join(f, "runs.json"))]
        if not folders:
            raise SystemExit("No results yet - run  python run_benchmark.py  first.")
        run_dir = folders[-1]
    with open(os.path.join(run_dir, "runs.json")) as fh:
        runs = json.load(fh)
    plot_dir = os.path.join(run_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    plot_bars(runs, os.path.join(plot_dir, "1_comparison_bars.png"))
    plot_cost_vs_time(runs, os.path.join(plot_dir, "2_cost_vs_time.png"))
    made_sweep = plot_astar_sweep(runs, os.path.join(plot_dir, "3_astar_step_sweep.png"))
    plot_complexity(runs, os.path.join(plot_dir, "4_empirical_complexity.png"))
    plot_smoothing(runs, os.path.join(plot_dir, "5_smoothing.png"))
    print(write_table(runs, os.path.join(plot_dir, "summary_table.md")))
    if not made_sweep:
        print("(no A* sweep in this run - use  python run_benchmark.py --astar-sweep 0.15 0.2 0.3 0.4)")
    print(f"\nGraphs saved in {plot_dir}")


if __name__ == "__main__":
    main()
