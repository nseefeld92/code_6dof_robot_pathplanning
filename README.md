# 6-DOF Robot Path Planning: A\* vs. RRT vs. RRT\* (+ Informed RRT\*)

EECE 5650 graduate project, Marquette University. This project compares path-planning
algorithms on a simulated **UR5e** robot arm in **PyBullet**. It measures planning time,
time to the first path, path cost, collision checks (work done) and nodes stored
(memory), on three scenes from easy to hard. It also includes an interactive visualizer
that replays how each algorithm searches.

It runs on Windows, Linux and an NVIDIA **Jetson Orin Nano**. It is plain Python and
needs no ROS.

---

## 1. Quick start

```bash
pip install -r requirements.txt     # once (see section 2 for details)
python check_setup.py               # self-test (under 1 minute)
python run_gui.py                   # interactive visualizer
python run_benchmark.py             # the comparison data (about 15-25 min with defaults)
python make_plots.py                # graphs from the newest benchmark
```

## 2. Installing

### Windows (PowerShell, in VS Code's terminal)

```powershell
cd "C:\...\code_6dof_robot_pathplanning"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python check_setup.py
```

* **pybullet compiles from source when you install it** (PyPI has no ready-made Windows
  installer for it). That needs the free **Microsoft C++ Build Tools** with the
  "Desktop development with C++" workload. It takes a few minutes, but only once.
  Python 3.10 to 3.12 is safest.
* Tip: the `.venv` from the old `code` project already has pybullet. You can activate
  that one instead of building again.
* tkinter (needed by the GUI) comes with the python.org installer.

### Linux / Jetson Orin Nano (JetPack 5 or 6)

```bash
sudo apt install python3-venv python3-dev python3-tk build-essential
cd ~/code_6dof_robot_pathplanning
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt      # pybullet builds from source: about 10-30 min on a Jetson
python3 check_setup.py
```

* The benchmark and plots work with no screen (e.g. over SSH). The GUI needs the
  Jetson's desktop.
* For a **PC vs. Jetson comparison**, run the same command on both, e.g.
  `python run_benchmark.py --trials 5 --time-limit 30`. Each results folder saves the
  computer and Python version in `config.json`.
* The code works with Python 3.8 and newer.

---

## 3. What each program does

![What each program does](docs/program_flows.png)

| You run | It does | It saves |
|---|---|---|
| `python run_gui.py` | Opens the 3-D window and the control panel. You plan, replay the search and move the arm. | flat-view PNGs on request (`results/trees/`) |
| `python run_benchmark.py` | Runs every planner on every scenario, N trials each, with a time limit and no window, so timing is fair. | `results/run_<date>/runs.json`, `summary.csv`, `config.json` |
| `python make_plots.py` | Turns the newest benchmark into presentation graphs. | `results/run_<date>/plots/*.png`, `summary_table.md` |
| `python plot_search_tree.py` | Draws one search (tree, rejected tries, path) from the top and the side. | `results/trees/tree_<scene>_<planner>.png` |
| `python check_setup.py` | Self-test: libraries, robot, scenarios, planners. | nothing (prints PASS/FAIL) |

Every program explains its options with `--help`, e.g. `python run_benchmark.py --help`.

### Inside the engine (`pathplanning/`)

![Architecture](docs/architecture.png)

| File | Job |
|---|---|
| `robot_world.py` | The PyBullet world. `is_pose_free(q)` and `is_motion_free(q1, q2)` are the **only** way planners touch PyBullet, and every check is counted. This keeps the comparison fair. |
| `scenarios.py` | The scenes: obstacles plus start and goal poses (in degrees, to make them easy to read). |
| `planners/base.py` | Parent class: stopwatch, time limit, collision-check counting, first-path time, building the result. |
| `planners/astar.py`, `rrt.py`, `rrt_star.py`, `informed_rrt_star.py` | The algorithms. Each only writes `search(start, goal)`. |
| `planners/tree.py` | The tree shared by the RRT family (nearest, near, rewire). |
| `planners/__init__.py` | The **registry**: one line per planner. |
| `results.py` | `PlanResult` (the numbers) and `SearchLog` (the step-by-step diary the GUI replays). |
| `search_replay.py`, `flat_view.py` | Turn the diary into drawable tool-tip points; draw the top and side views. |
| `gui/app.py`, `gui/scene3d.py` | The control panel and the 3-D drawing. |
| `robots/ur5e_simplified.urdf` | UR5e with the real link lengths and simple cylinder shapes (fast collision checks). |

---

## 4. The algorithms

![How each planner works](docs/planner_flowcharts.png)

| | A\* | RRT | RRT\* | Informed RRT\* |
|---|---|---|---|---|
| Idea | grid over joint space, best-first search | random tree, stop at the first path | RRT + choose best parent + rewire, keep improving | RRT\*, but after the first path it samples only where a shorter path is possible |
| Complete? | resolution-complete (only on its grid) | probabilistically complete | probabilistically complete | probabilistically complete |
| Optimal? | optimal **on the grid** | no | asymptotically optimal | asymptotically optimal, and converges much faster |
| Time | O(b·N log N), where N = grid cells touched and b = 12 neighbors. The full grid has (2π/step)⁶ cells. | O(n²) with brute-force nearest neighbor (O(n log n) with a k-d tree) | O(n²) (O(n log n) with a k-d tree) | same as RRT\* |
| Space | O(N) | O(n) | O(n) | O(n) |
| Settings | `step_size` (grid spacing), `heuristic` (manhattan / euclidean), `heuristic_weight` | `step_size`, `goal_bias`, `goal_connect_distance`, `max_iterations` | + `gamma`, `max_radius`, `stop_at_first_solution` | same as RRT\* |

### Path smoothing (post-processing, works for every planner)

Raw planner paths are jagged: RRT zig-zags and A\* makes one-joint-at-a-time
"staircases". `pathplanning/smoothing.py` cleans up any planner's path after planning:

1. **Shortcut**: pull the string tight. From each point, jump to the farthest later
   point reachable in a straight, collision-free move.
2. **Round corners** (Chaikin corner cutting): cut each corner off with two points
   1/4 of the way along its neighbouring segments, if the new chord is collision-free.
   A few rounds turn the corners into curves made of many short segments.

Every new move is collision-checked, and the smoothed path is never longer than the raw one.

**Safety gap (default 1 cm).** The collision check only tests one pose every 0.05 rad,
so a move can clip the corner of a box *between* two tested poses for a split second.
Raw planner paths rarely do (they are short random steps), but shortcutting does: the
long, string-tight moves skim right past obstacle corners. So every pose tested *along* a
new smoothed move must stay at least the gap away from obstacles and the floor. Moves
that lie on the original path keep the normal test, and a move's end pose only has to be
collision-free (the shelf goal is ~2 mm from the shelf). In a tight spot the smoothed path
therefore just follows the raw path. Re-checking at 10× finer resolution (57 paths, all
scenarios and planners): no gap → 11 paths with a hidden collision; 1 cm → 0, for paths
only ~1% longer. This is a measured result, not a proof.

In the GUI, smoothing is a separate step after planning ("Smooth path" button, with a
"Safety gap" box), so you can review the raw path first. In the benchmark choose
`none`, `shortcut` or `shortcut+round` with `run_benchmark.py --smoothing ...` and the gap
with `--smoothing-gap CM`. The benchmark always records the raw cost *and* the smoothed
cost, plus the smoothing time and collision checks, separately from the planning time.

**All planners stop at a time limit** (`--time-limit`, or the GUI's "Time limit" box).
It is fine for A\* to fail or time out: that *is* the curse-of-dimensionality result.

**A\* step size:** change it in the GUI's `step_size` box, with
`--set astar.step_size=0.3`, or sweep several values with `--astar-sweep 0.15 0.2 0.3 0.4`.

**A\* heuristic:** each A\* move changes *one* joint by one step. So *Manhattan*
distance (the sum of the joint differences) guesses the remaining cost much better
than the straight-line *Euclidean* distance. It gave the same path costs with roughly
25× fewer expanded cells in testing, so Manhattan is the default. The sweep runs both,
which makes a nice "the heuristic matters" graph.

---

## 5. The GUI

```bash
python run_gui.py                                   # defaults: single_box, RRT*, 30 s
python run_gui.py --scenario shelf --planner astar --time-limit 60
```

Two windows open: the **PyBullet 3-D view** and the **Control Panel**. Every control
and shortcut is labeled inside the GUI itself. The control panel has three parts:

* **Path info** (top left, *always visible* whatever tab is open): planner and scene,
  planning time (and first-path time), raw → smoothed path cost and smoothing time,
  waypoints, search size (nodes, collision checks), stop reason, and where the arm
  is on the path (% and radians). The 3-D window's text label can drift off-screen
  when you turn the camera; this box always shows the same numbers.
* **Tabs** (left):
  * **Plan & watch**
    1. *Scenario and planner*: pick the scene and planner (radio buttons are built
       from the registry, so new planners appear automatically). Set the time limit
       and the planner's settings (hover over **(?)** for an explanation). Then
       **Plan** (Enter) or **Cancel** (Esc). Planning gives the **raw** path.
    2. *Watch the search*: **Play / Pause** (Space), **Restart** (R) and **Jump to
       end** (E) replay the search, showing the tree growing, rejected tries and
       better paths appearing. At 1× a whole search replays in about 10 s. The
       **Speed** slider (0.1× to 10×) is used by both replays.
    3. *Follow the path*: **Step back / forward** (B / N), **Play path** (P), **|<<**
       (back to the start), and the **Slide along path** slider. Drag it to put the
       arm anywhere on the path. The arm slides continuously along it. **Follow**
       (F) switches between the raw and the smoothed path (once there is one).
    4. *Smooth the path (after reviewing it)*: smoothing is a separate step. Review the
       raw path first, then choose a method and the safety gap (see section 4, "Path
       smoothing") and press **Smooth path** (S). The arm then
       follows the smoothed path (solid green) and the raw one is shown pale and dashed
       for comparison; switch **Follow** back to compare them. Pressing Smooth again
       (e.g. with another method) always starts from the raw path.

    If the window is too short for everything, this tab gets a scrollbar (the mouse
    wheel works too).
  * **Display**: toggle the search tree (T), rejected tries (X), the start/goal ghost
    arms (G), the path, the other (not followed) path and the 3-D text label. Also
    caps how many tree lines are drawn in 3-D. The flat view always shows everything.
  * **Manual control & poses**: **Manual mode** (M) makes the arm follow six joint
    sliders (degrees). The arm turns **red** when the pose collides. Buttons set
    START / GOAL from the sliders, take the arm's current pose as START (to plan
    onward after playing a path), show the START / GOAL pose, or reset to the
    scenario. The start and goal angles and tool positions are listed.
  * **Help / shortcuts**: all keys, camera controls and color meanings.
* **Flat view** (right): the top and side views of the tool-tip positions of every
  explored pose, updated live. **Save flat view as PNG** saves it for slides.

**Resize the two sides:** drag the grey divider bar between the controls and the
flat view. The flat view re-fits itself to whatever space it gets.

Colors: **blue** see-through arm and dot = START, **red** see-through arm and dot =
GOAL, orange = search tree, crimson = rejected tries, solid green = the path the arm
follows, pale dashed green = the other path (raw or smoothed) for comparison.
3-D camera: Ctrl + left-drag rotates, Ctrl + middle-drag pans, the wheel zooms.

> Planning runs in a background thread, so the windows never freeze. GUI timings can
> be somewhat slower than the benchmark's, because the GUI shares the computer and
> records a diary of the search. **Use `run_benchmark.py` numbers in the report.**

---

## 6. Benchmark and graphs

```bash
python run_benchmark.py --quick                         # ~2 min smoke test
python run_benchmark.py                                 # 5 trials, 30 s limit, all scenes and planners
python run_benchmark.py --astar-sweep 0.15 0.2 0.3 0.4  # + A* step-size x heuristic sweep
python run_benchmark.py --trials 10 --time-limit 60 --memory
python run_benchmark.py --scenarios shelf --planners rrt rrt_star --set rrt_star.max_iterations=10000
python make_plots.py                                    # or: --run results/run_<date>
```

What is measured per run:

| Metric | Meaning |
|---|---|
| success | did it find a path before the time limit? |
| time_s / first_solution_s | total planning time / time until the first path (they differ for RRT\* and Informed RRT\*) |
| path_cost_rad | sum of joint-space distances along the path (rad), i.e. how much the joints rotate |
| tool_path_m | distance the tool tip travels (meters), easier to picture |
| smoothed_cost_rad, smoothing_s, smoothing_checks | path cost after smoothing, and the extra time and collision checks smoothing took (not part of time_s) |
| smoothing_gap_cm | the safety gap smoothing kept (`--smoothing-gap`) |
| collision_checks | single-pose collision checks: the hardware-independent measure of **time** |
| nodes_stored | poses kept in memory: the measure of **space** |
| peak_memory_kb | measured peak memory (only with `--memory`, which slows Python down) |
| cost_history, progress | cost-vs-time and growth samples for the curve plots |

RRT-family planners use random numbers, so each **trial** uses a different seed
(0, 1, 2, …) and results show the mean ± standard deviation. A\* is deterministic, so
it runs once per scene.

Graphs made by `make_plots.py`:

1. `1_comparison_bars.png`: success, first-path time, total time, path cost, collision checks, nodes stored
2. `2_cost_vs_time.png`: the path cost of the anytime planners over time
3. `3_astar_step_sweep.png`: A\* time and memory vs. step size, for both heuristics
4. `4_empirical_complexity.png`: log-log growth of time and checks vs. nodes, with fitted slopes (the empirical big-O exponent)
5. `5_smoothing.png`: path cost before and after smoothing, and the time smoothing took
5. `summary_table.md`: a table to paste into slides

---

## 7. Adding things

### A new planner: one file + one line

1. Copy `pathplanning/planners/template_planner.py` to e.g. `my_planner.py`.
2. Rename the class, set `NAME`, `LABEL`, `DESCRIPTION`, `SETTINGS`, and write
   `search(self, start, goal)`. The template lists every helper you get for free
   (collision checks, time limit, counters, GUI diary).
3. Add one line to `REGISTER` in `pathplanning/planners/__init__.py`:
   `("my_planner", "MyPlanner"),`
4. Run `python check_setup.py`. The planner now appears in the GUI, the benchmark and
   the plots.

`informed_rrt_star.py` is a real example of this: it inherits RRT\* and replaces only
its `sample()` method.

### A new scenario

Copy an entry in `pathplanning/scenarios.py`, change the boxes, then find
collision-free start and goal poses with the GUI's manual mode (the panel shows the
angles in degrees). `check_setup.py` checks them.

---

## 8. Design decisions and simplifications (say these in the report)

* **Fair comparison:** planners touch PyBullet only through `is_pose_free` /
  `is_motion_free`, and every pose check is counted. Collision checks are the dominant
  cost and do not depend on the computer.
* **Joint space (C-space) planning**; path cost = joint-space length (rad).
* **Joint limits clamped to ±180°** (the real UR5e allows ±360°), so A\*'s grid is
  finite. The same limits are used for every planner.
* **Simplified robot geometry:** cylinders with the real UR5e link lengths. There is
  no gripper. The planners check collisions with zero safety margin (only smoothing
  adds a gap, see section 4, "Path smoothing").
* **Motion checking** tests one pose every 0.05 rad along a move, so very thin
  obstacles could be missed, or a corner clipped between two tested poses. This was
  measured: 0 of 57 raw paths did that at 10× finer resolution; smoothing needs its
  safety gap to get to 0 as well.
* **Brute-force nearest neighbor** (O(n) per query) for readability; a k-d tree would
  give O(log n).
* **RRT\* neighbor radius** follows r = γ(log n / n)^(1/6) but is capped at
  `max_radius` (0.5 rad). In 6-D the uncapped theoretical radius is larger than 1 rad,
  so the cap is what you actually get. Rewiring does update the costs of all
  descendants.
* **A\* moves** one joint at a time (12 neighbors). Diagonal moves would be
  3⁶ − 1 = 728 neighbors.
* **Path smoothing is post-processing**: planning time and path cost are measured on
  the raw planner output, and the smoothed numbers are reported separately.

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `pip install pybullet` fails on Windows | Install "Microsoft C++ Build Tools" → "Desktop development with C++", or reuse the old project's `.venv` |
| `No module named tkinter` | Linux/Jetson: `sudo apt install python3-tk`. Windows: re-run the Python installer and tick "tcl/tk". |
| GUI windows overlap | Drag them apart; the panel opens at the right edge of the screen |
| Flat view too small or too big | Drag the grey divider between the controls and the flat view |
| 3-D view is slow with a big tree | Lower "max tree lines in 3-D" in the Show box |
| A\* "time limit" | Expected in the hard scene. Try `step_size` 0.3 to 0.4, or a longer time limit. |
