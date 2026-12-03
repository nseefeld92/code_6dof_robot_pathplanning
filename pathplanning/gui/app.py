"""
app.py -- the interactive visualizer: a CONTROL PANEL window (tkinter) next to the
PyBullet 3-D window.

WHY TWO WINDOWS?
  PyBullet's built-in sliders/buttons are cramped and unlabeled. tkinter (it comes with
  Python) gives a proper panel with grouped buttons, text boxes, help text and the
  live 2-D "flat view" -- while PyBullet does what it is good at: the 3-D robot.

HOW THE PROGRAM RUNS (the "event loop")
  Interactive programs don't run top-to-bottom and stop. They:
      1. build the windows,
      2. then repeat forever:  read input -> update -> draw -> wait a moment.
  tkinter runs that loop for us (root.mainloop()). We ask it to call our tick()
  function every 30 ms; tick() advances the animations and reads PyBullet keys.

WHY A BACKGROUND THREAD FOR PLANNING?
  Planning can take up to the time limit (e.g. 30 s). If we planned inside tick(), the
  windows would freeze ("Not responding") until it finished. So the planner runs in a
  separate "thread" (a second line of work running at the same time) on its own
  invisible PyBullet world, and hands the result back through a queue (a thread-safe
  mailbox). Note: because the GUI shares the computer with the planner, timings shown
  here can be a little slower than run_benchmark.py's -- use the benchmark for the report.

THE TWO ANIMATIONS
  "Watch the search": replays the planner's diary (SearchLog) -- the tree growing,
      rejected tries, better paths appearing -- with play / pause / restart / speed.
  "Follow the path":  moves the arm along the path, continuously, and a slider lets
      you drag it to any point of the path.

SMOOTHING IS A SEPARATE STEP
  Planning gives the RAW path. Review it first (replay the search, follow the path),
  then press "Smooth path" to see the smoothed version (shortcuts + rounded corners,
  see smoothing.py). The "Follow" switch chooses which of the two the arm drives
  along; the followed path is drawn solid green and the other one pale and dashed.
"""

import os
import queue
import threading
import time
import traceback
import tkinter as tk
from tkinter import ttk

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from ..robot_world import RobotWorld, PROJECT_FOLDER
from ..scenarios import SCENARIOS, get_scenario, scenario_names
from ..planners import PLANNERS
from ..search_replay import SearchReplay
from ..smoothing import smooth_path, METHODS as SMOOTHING_METHODS
from ..flat_view import FlatView
from .scene3d import Scene3D

SEARCH_REPLAY_SECONDS = 10.0   # at speed 1x, a whole search replays in about this long
PATH_SPEED_RAD_S = 0.8         # at speed 1x, the arm moves this fast along the path (rad/s)

HELP_TEXT = """KEYBOARD (click the control panel or the 3-D window first)
  Enter  plan            Esc  cancel planning
  Space  play/pause search replay
  R  restart search      E  jump to end of search
  P  play/pause path     N / B  path step forward / back
  (or drag "Slide along path" to move the arm anywhere on it)
  S  smooth the path     F  follow raw / smoothed path
  M  manual mode         T  tree   X  rejected   G  ghosts
  1 2 3 ...  choose planner

3-D CAMERA (in the PyBullet window)
  rotate: Ctrl + left-drag (Alt + left-drag on some PCs)
  pan:    Ctrl + middle-drag      zoom: mouse wheel

LAYOUT
  Path info (top left) is always visible.
  Display tab: what is drawn (tree, paths, ghosts, ...).
  The Plan & watch tab scrolls (mouse wheel) if the
  window is too short to show all of it.
  Drag the grey bar between the controls and the flat view
  to give either side more room.

COLORS
  blue see-through arm / dot = START    red see-through arm / dot = GOAL
  solid arm turns RED = that pose is in collision
  orange = search tree   crimson dots = rejected tries
  solid green = the path the arm follows
  pale dashed green = the other path (raw or smoothed)"""


class ScrollableFrame(ttk.Frame):
    """A frame whose content can scroll up and down. Put widgets in `.inner`.

    The scrollbar only appears when the content is taller than the space available
    (e.g. on a small screen), and the mouse wheel scrolls it while the pointer is
    anywhere over it. (Tk has no built-in scrolling frame, so this is the standard
    trick: a Canvas that shows a Frame, plus a Scrollbar.)"""

    def __init__(self, parent):
        super().__init__(parent)
        self.canvas = tk.Canvas(self, highlightthickness=0, borderwidth=0)
        self.scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas, padding=4)
        self.window_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.scrollbar.grid(row=0, column=1, sticky="ns")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)
        self.inner.bind("<Configure>", self.update_scrolling)
        self.canvas.bind("<Configure>", self.update_scrolling)
        # Mouse wheel: Windows/macOS send <MouseWheel>, Linux sends buttons 4 and 5.
        self.bind_all("<MouseWheel>", self.on_wheel, add="+")
        self.bind_all("<Button-4>", self.on_wheel, add="+")
        self.bind_all("<Button-5>", self.on_wheel, add="+")

    def fit_to_content(self):
        """Ask for exactly the size of the content (used when the window is first sized)."""
        self.update_idletasks()
        self.canvas.configure(width=self.inner.winfo_reqwidth(), height=self.inner.winfo_reqheight())

    def update_scrolling(self, _event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        self.canvas.itemconfigure(self.window_id, width=self.canvas.winfo_width())
        if self.inner.winfo_reqheight() > self.canvas.winfo_height() + 1:
            self.scrollbar.grid()                    # content too tall: show the scrollbar
        else:
            self.scrollbar.grid_remove()             # everything fits: hide it
            self.canvas.yview_moveto(0)

    def on_wheel(self, event):
        # Only scroll if the pointer is over this frame (or something inside it).
        if not str(event.widget).startswith(str(self)) or not self.scrollbar.winfo_ismapped():
            return
        if getattr(event, "num", None) == 4 or getattr(event, "delta", 0) > 0:
            self.canvas.yview_scroll(-1, "units")
        else:
            self.canvas.yview_scroll(1, "units")


class Tooltip:
    """A small yellow box that appears while the mouse is over a widget."""

    def __init__(self, widget, text):
        self.widget, self.text, self.window = widget, text, None
        widget.bind("<Enter>", self.show)
        widget.bind("<Leave>", self.hide)

    def show(self, _event=None):
        x = self.widget.winfo_rootx() + 20
        y = self.widget.winfo_rooty() + 20
        self.window = tk.Toplevel(self.widget)
        self.window.wm_overrideredirect(True)          # no title bar
        self.window.wm_geometry(f"+{x}+{y}")
        tk.Label(self.window, text=self.text, background="#ffffe0", relief="solid", borderwidth=1,
                 wraplength=300, justify="left").pack()

    def hide(self, _event=None):
        if self.window is not None:
            self.window.destroy()
            self.window = None


class PlannerApp:
    def __init__(self, scenario="single_box", planner="rrt_star", time_limit=30.0):
        # ---------------- worlds ----------------
        self.scene = Scene3D()                        # visible 3-D world
        self.planning_world = RobotWorld(gui=False)   # invisible world used by the planner thread
        self.fk_world = RobotWorld(gui=False)         # invisible world for tool-tip positions

        # ---------------- state (all the "memory" of the app) ----------------
        self.scenario = scenario
        self.start = self.goal = None
        self.result = None              # last PlanResult
        self.replay = None              # SearchReplay of the last result
        self.search_pos = 0.0           # replay cursor (number of events, may be fractional)
        self.search_playing = False
        self.path = []                  # final path (list of poses)
        self.path_cum = np.zeros(1)     # cumulative joint distance at each waypoint
        self.path_pos = 0.0             # position along the path, in radians traveled
        self.path_playing = False
        self.planner_obj = None         # planner currently running (for Cancel)
        self.plan_thread = None
        self.plan_started = 0.0
        self.mailbox = queue.Queue()    # results from the planning thread arrive here
        self.flat_dirty = True          # does the flat view need redrawing?
        self.last_flat_draw = 0.0
        self.last_tick = time.time()
        self.last_manual = None

        # ---------------- window ----------------
        self.root = tk.Tk()
        self.root.title("6-DOF Path Planning - Control Panel")
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self.root.bind("<Key>", self.on_tk_key)
        style = ttk.Style(self.root)
        style.configure("Big.TButton", font=("TkDefaultFont", 10, "bold"))

        # Layout:
        #   +--------------------------+ || +--------------+
        #   | Path info (always shown) | || |              |
        #   |--------------------------| || |  Flat view   |
        #   | tabs: Plan & watch,      | || |              |
        #   | Display, Manual, Help    | || |              |
        #   +--------------------------+ || +--------------+
        # The "||" is a PanedWindow divider ("sash"): drag it left or right to give
        # the controls or the flat view more room.
        paned = tk.PanedWindow(self.root, orient="horizontal", sashwidth=10, sashrelief="raised",
                               background="#b9c2cc")
        paned.pack(fill="both", expand=True)
        left = ttk.Frame(paned, padding=4)
        right = ttk.Frame(paned, padding=4)
        paned.add(left, minsize=380, stretch="always")
        paned.add(right, minsize=260, stretch="always")
        self.left_pane, self.right_pane = left, right

        self.build_info_panel(left)                   # pinned above the tabs: always visible
        tabs = ttk.Notebook(left)
        tabs.pack(fill="both", expand=True)
        # The Plan & watch tab holds a lot, so it can scroll on small screens.
        self.plan_scroll = ScrollableFrame(tabs)
        plan_tab = self.plan_scroll.inner
        display_tab, manual_tab, help_tab = (ttk.Frame(tabs, padding=4) for _ in range(3))
        tabs.add(self.plan_scroll, text="  Plan & watch  ")
        tabs.add(display_tab, text="  Display  ")
        tabs.add(manual_tab, text="  Manual control & poses  ")
        tabs.add(help_tab, text="  Help / shortcuts  ")

        self.build_plan_box(plan_tab, planner, time_limit)
        self.build_search_box(plan_tab)
        self.build_path_box(plan_tab)
        self.build_smooth_box(plan_tab)
        self.build_show_box(display_tab)
        self.build_manual_box(manual_tab)
        self.build_help_box(help_tab)
        self.build_flat_view(right)

        self.load_scenario(scenario)
        # Size the window to fit the taller side (plus room for longer results), no
        # taller than the screen, and put it at the right edge of the screen so it
        # sits beside the 3-D window.
        self.plan_scroll.fit_to_content()
        self.root.update_idletasks()
        width = self.left_pane.winfo_reqwidth() + self.right_pane.winfo_reqwidth() + 14
        height = max(self.left_pane.winfo_reqheight(), self.right_pane.winfo_reqheight()) + 60
        height = min(height, self.root.winfo_screenheight() - 80)
        x = max(0, self.root.winfo_screenwidth() - width - 10)
        self.root.geometry(f"{width}x{height}+{x}+0")
        self.root.after(30, self.tick)

    # =====================================================================
    # Building the panel (each box is a ttk.LabelFrame = a frame with a title)
    # =====================================================================
    def build_plan_box(self, parent, planner, time_limit):
        box = ttk.LabelFrame(parent, text=" 1. Scenario and planner ", padding=6)
        box.pack(fill="x", pady=3)

        ttk.Label(box, text="Scenario:").grid(row=0, column=0, sticky="w")
        self.scenario_var = tk.StringVar(value=self.scenario)
        self.scenario_menu = ttk.Combobox(box, textvariable=self.scenario_var, values=scenario_names(),
                                          state="readonly", width=14)
        self.scenario_menu.grid(row=0, column=1, sticky="w")
        self.scenario_menu.bind("<<ComboboxSelected>>", lambda e: self.load_scenario(self.scenario_var.get()))
        self.scenario_desc = ttk.Label(box, text="", foreground="#555555", wraplength=330)
        self.scenario_desc.grid(row=1, column=0, columnspan=3, sticky="w", pady=(0, 4))

        ttk.Label(box, text="Planner:").grid(row=2, column=0, sticky="nw")
        self.planner_var = tk.StringVar(value=planner)
        buttons = ttk.Frame(box)
        buttons.grid(row=2, column=1, columnspan=2, sticky="w")
        for i, (name, cls) in enumerate(PLANNERS.items()):
            ttk.Radiobutton(buttons, text=f"{cls.LABEL}  [{i + 1}]", value=name, variable=self.planner_var,
                            command=self.on_planner_changed).pack(side="left", padx=(0, 8))
        self.planner_desc = ttk.Label(box, text="", foreground="#555555", wraplength=330)
        self.planner_desc.grid(row=3, column=0, columnspan=3, sticky="w")

        ttk.Label(box, text="Time limit [s]:").grid(row=4, column=0, sticky="w", pady=(4, 0))
        self.time_limit_var = tk.StringVar(value=str(time_limit))
        ttk.Entry(box, textvariable=self.time_limit_var, width=8).grid(row=4, column=1, sticky="w", pady=(4, 0))

        # Planner settings: one text box per entry in the planner's SETTINGS (built in
        # on_planner_changed, so a new planner's settings show up automatically).
        self.settings_frame = ttk.Frame(box)
        self.settings_frame.grid(row=6, column=0, columnspan=3, sticky="we", pady=(4, 0))
        self.setting_vars = {}        # {planner: {setting: tk variable}} remembers typed values

        row = ttk.Frame(box)
        row.grid(row=7, column=0, columnspan=3, sticky="we", pady=(6, 0))
        self.plan_button = ttk.Button(row, text="Plan  start -> goal   [Enter]", style="Big.TButton",
                                      command=self.start_planning)
        self.plan_button.pack(side="left")
        self.cancel_button = ttk.Button(row, text="Cancel [Esc]", command=self.cancel_planning, state="disabled")
        self.cancel_button.pack(side="left", padx=6)
        self.on_planner_changed()

    def build_info_panel(self, parent):
        """The 'Path info' box. It sits ABOVE the tabs, so it stays visible whatever tab
        is open and however the 3-D camera is turned."""
        box = ttk.LabelFrame(parent, text=" Path info (always visible) ", padding=6)
        box.pack(fill="x", pady=(0, 4))
        rows = [("planner", "Planner"), ("time", "Planning time"), ("cost", "Path cost"),
                ("waypoints", "Waypoints"), ("search", "Search size"), ("stop", "Stop reason"),
                ("arm", "Arm on path")]
        self.info_vars = {}
        for r, (key, label) in enumerate(rows):
            ttk.Label(box, text=label + ":", foreground="#555555").grid(row=r, column=0, sticky="nw", padx=(0, 8))
            var = tk.StringVar(value="-")
            ttk.Label(box, textvariable=var, wraplength=330, justify="left").grid(row=r, column=1, sticky="w")
            self.info_vars[key] = var
        box.columnconfigure(1, weight=1)
        self.status_label = ttk.Label(box, text="", wraplength=420, justify="left", foreground="#1f4fe0")
        self.status_label.grid(row=len(rows), column=0, columnspan=2, sticky="w", pady=(4, 0))

    def show_result_info(self):
        """Fill the Path info box from the last result (or with dashes)."""
        v = self.info_vars
        for var in v.values():
            var.set("-")
        r = self.result
        if r is None:
            v["planner"].set(f"{PLANNERS[self.planner_var.get()].LABEL} on '{self.scenario}' (press Plan)")
            return
        v["planner"].set(f"{r.planner} on '{self.scenario}'")
        first = ""
        if r.success and r.first_solution_s < 0.95 * r.time_s:
            first = f"  (first path at {r.first_solution_s:.2f} s)"
        v["time"].set(f"{r.time_s:.2f} s{first}")
        v["search"].set(f"{r.nodes_stored:,} nodes, {r.collision_checks:,} collision checks")
        v["stop"].set(r.stop_reason)
        if not r.success:
            v["cost"].set("no path found")
            return
        info = self.smooth_info
        if info is not None:
            v["cost"].set(f"{info['raw_cost']:.2f} raw -> {info['cost']:.2f} smoothed rad "
                          f"(+{info['time_s'] * 1000:.0f} ms)")
            v["waypoints"].set(f"{len(self.raw_path)} raw  ->  {len(self.smoothed_path)} smoothed")
        else:
            v["cost"].set(f"{r.path_cost:.2f} rad (raw, not smoothed yet)")
            v["waypoints"].set(f"{len(self.raw_path)}")

    def build_search_box(self, parent):
        box = ttk.LabelFrame(parent, text=" 2. Watch the search (replay) ", padding=6)
        box.pack(fill="x", pady=3)
        row = ttk.Frame(box)
        row.pack(anchor="w")
        ttk.Button(row, text="|<< Restart [R]", command=self.search_restart).pack(side="left")
        self.search_play_button = ttk.Button(row, text="> Play [Space]", command=self.search_toggle, width=16)
        self.search_play_button.pack(side="left", padx=4)
        ttk.Button(row, text=">>| End [E]", command=self.search_jump_end).pack(side="left")
        self.search_label = ttk.Label(box, text="no search yet", foreground="#555555", width=52)
        self.search_label.pack(anchor="w", pady=(4, 0))

        speed_row = ttk.Frame(box)
        speed_row.pack(anchor="w", pady=(6, 0), fill="x")
        ttk.Label(speed_row, text="Speed (search & path):").pack(side="left")
        # The slider goes from -1 to +1 and the speed is 10^value: 0.1x ... 1x ... 10x.
        self.speed_var = tk.DoubleVar(value=0.0)
        ttk.Scale(speed_row, from_=-1.0, to=1.0, variable=self.speed_var, length=120,
                  command=lambda v: self.speed_label.config(text=f"{self.speed():.2g}x")).pack(side="left", padx=4)
        self.speed_label = ttk.Label(speed_row, text="1x", width=5)
        self.speed_label.pack(side="left")

    def build_path_box(self, parent):
        box = ttk.LabelFrame(parent, text=" 3. Follow the path (arm motion) ", padding=6)
        box.pack(fill="x", pady=3)
        row = ttk.Frame(box)
        row.pack(anchor="w")
        ttk.Button(row, text="< Step [B]", command=lambda: self.path_step(-1)).pack(side="left")
        self.path_play_button = ttk.Button(row, text="> Play path [P]", command=self.path_toggle, width=17)
        self.path_play_button.pack(side="left", padx=4)
        ttk.Button(row, text="Step > [N]", command=lambda: self.path_step(+1)).pack(side="left")
        ttk.Button(row, text="|<<", width=4, command=self.path_restart).pack(side="left", padx=(4, 0))
        # Drag this slider to slide the arm to any point along the path (0% = start, 100% = goal).
        slide_row = ttk.Frame(box)
        slide_row.pack(anchor="w", pady=(6, 0), fill="x")
        ttk.Label(slide_row, text="Slide along path:").pack(side="left")
        self.path_slider_var = tk.DoubleVar(value=0.0)
        ttk.Scale(slide_row, from_=0.0, to=1.0, variable=self.path_slider_var, length=220,
                  command=self.on_path_slider).pack(side="left", padx=4)
        # Which path the arm follows: the planner's raw path, or the smoothed one.
        follow_row = ttk.Frame(box)
        follow_row.pack(anchor="w", pady=(4, 0))
        ttk.Label(follow_row, text="Follow [F]:").pack(side="left")
        self.follow_var = tk.StringVar(value="raw")
        ttk.Radiobutton(follow_row, text="raw path", value="raw", variable=self.follow_var,
                        command=lambda: self.set_followed(self.follow_var.get())).pack(side="left", padx=(4, 8))
        self.follow_smoothed_button = ttk.Radiobutton(
            follow_row, text="smoothed path", value="smoothed", variable=self.follow_var, state="disabled",
            command=lambda: self.set_followed(self.follow_var.get()))
        self.follow_smoothed_button.pack(side="left")
        self.path_label = ttk.Label(box, text="no path yet", foreground="#555555", width=52)
        self.path_label.pack(anchor="w", pady=(4, 0))

    def build_smooth_box(self, parent):
        """Smoothing is done on request, AFTER planning, so the raw path can be reviewed first."""
        box = ttk.LabelFrame(parent, text=" 4. Smooth the path (after reviewing it) ", padding=6)
        box.pack(fill="x", pady=3)
        row = ttk.Frame(box)
        row.pack(anchor="w")
        ttk.Label(row, text="Method:").pack(side="left")
        self.smoothing_var = tk.StringVar(value="shortcut+round")
        ttk.Combobox(row, textvariable=self.smoothing_var, values=[m for m in SMOOTHING_METHODS if m != "none"],
                     state="readonly", width=14).pack(side="left", padx=4)
        hint = ttk.Label(row, text="(?)", foreground="#1f4fe0", cursor="question_arrow")
        hint.pack(side="left")
        Tooltip(hint, "Post-processing of the planner's path (not part of the planning time). "
                      "shortcut = replace detours with straight collision-free moves; "
                      "shortcut+round = also round off the corners. Every move of the result is "
                      "collision-checked, and it is never longer than the raw path.")
        ttk.Button(row, text="Smooth path [S]", command=self.smooth_current_path).pack(side="left", padx=(8, 0))
        row = ttk.Frame(box)
        row.pack(anchor="w", pady=(4, 0))
        ttk.Label(row, text="Safety gap (cm):").pack(side="left")
        self.smooth_gap_var = tk.StringVar(value="1.0")
        ttk.Spinbox(row, from_=0.0, to=5.0, increment=0.5, textvariable=self.smooth_gap_var,
                    width=5).pack(side="left", padx=4)
        hint = ttk.Label(row, text="(?)", foreground="#1f4fe0", cursor="question_arrow")
        hint.pack(side="left")
        Tooltip(hint, "New smoothed moves must stay this far from obstacles and the floor. "
                      "The collision check only tests a pose every 0.05 rad, so a long straight "
                      "move that skims a corner can clip it BETWEEN two tested poses for a split "
                      "second. The gap prevents that. 0 = off (shorter path, but it may clip).")
        self.smooth_label = ttk.Label(box, text="plan a path first", foreground="#555555", wraplength=400,
                                      justify="left")
        self.smooth_label.pack(anchor="w", pady=(4, 0))

    def build_show_box(self, parent):
        box = ttk.LabelFrame(parent, text=" What to show ", padding=6)
        box.pack(fill="x", pady=3)
        self.show_tree = tk.BooleanVar(value=True)
        self.show_rejected = tk.BooleanVar(value=False)
        self.show_ghosts = tk.BooleanVar(value=True)
        self.show_path = tk.BooleanVar(value=True)
        self.show_raw = tk.BooleanVar(value=True)
        self.show_text = tk.BooleanVar(value=True)
        grid = ttk.Frame(box)
        grid.pack(anchor="w")
        for i, (text, var) in enumerate([("search tree [T]", self.show_tree), ("rejected tries [X]", self.show_rejected),
                                         ("start/goal ghosts [G]", self.show_ghosts), ("path", self.show_path),
                                         ("other path (pale)", self.show_raw),
                                         ("text label in 3-D view", self.show_text)]):
            ttk.Checkbutton(grid, text=text, variable=var, command=self.on_show_changed).grid(
                row=i // 2, column=i % 2, sticky="w", padx=(0, 10))   # two per row
        row = ttk.Frame(box)
        row.pack(anchor="w", pady=(4, 0))
        ttk.Label(row, text="max tree lines in 3-D:").pack(side="left")
        self.max_lines_var = tk.StringVar(value="1500")
        ttk.Spinbox(row, from_=100, to=20000, increment=500, textvariable=self.max_lines_var, width=7,
                    command=self.on_show_changed).pack(side="left", padx=4)
        ttk.Label(row, text="(flat view shows all)", foreground="#777777").pack(side="left", padx=4)

    def build_manual_box(self, parent):
        box = ttk.LabelFrame(parent, text=" 6. Manual control and start/goal poses ", padding=6)
        box.pack(fill="x", pady=3)
        self.manual_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(box, text="Manual mode [M]: the arm follows the sliders", variable=self.manual_var,
                        command=self.on_manual_toggled).pack(anchor="w")
        self.collision_label = ttk.Label(box, text="", font=("TkDefaultFont", 10, "bold"))
        self.collision_label.pack(anchor="w")

        names = ["shoulder pan", "shoulder lift", "elbow", "wrist 1", "wrist 2", "wrist 3"]
        self.slider_vars = []
        for i, name in enumerate(names):
            row = ttk.Frame(box)
            row.pack(fill="x")
            ttk.Label(row, text=f"q{i + 1} {name}", width=15).pack(side="left")
            var = tk.DoubleVar(value=0.0)
            # tk.Scale (not ttk) because it shows the value and supports a resolution.
            tk.Scale(row, from_=-180, to=180, resolution=1, orient="horizontal", variable=var,
                     length=170, showvalue=True, sliderlength=14).pack(side="left")
            ttk.Label(row, text="deg").pack(side="left")
            self.slider_vars.append(var)

        buttons = [("Sliders <- arm", self.sliders_from_arm), ("START = sliders", lambda: self.set_endpoint("start")),
                   ("GOAL = sliders", lambda: self.set_endpoint("goal")), ("START = arm now", self.start_from_arm),
                   ("Show START", lambda: self.show_endpoint("start")), ("Show GOAL", lambda: self.show_endpoint("goal")),
                   ("Reset to scenario", lambda: self.load_scenario(self.scenario))]
        grid = ttk.Frame(box)
        grid.pack(anchor="w", pady=(4, 0))
        for i, (text, cmd) in enumerate(buttons):
            ttk.Button(grid, text=text, command=cmd, width=17).grid(row=i // 2, column=i % 2, padx=1, pady=1)
        self.endpoint_label = ttk.Label(box, text="", font=("Courier", 9), justify="left")
        self.endpoint_label.pack(anchor="w", pady=(4, 0))

    def build_help_box(self, parent):
        box = ttk.LabelFrame(parent, text=" Help ", padding=6)
        box.pack(fill="both", expand=True, pady=3)
        ttk.Label(box, text=HELP_TEXT, font=("Courier", 9), justify="left").pack(anchor="w")

    def build_flat_view(self, parent):
        box = ttk.LabelFrame(parent, text=" Flat view (tool-tip positions) ", padding=4)
        box.pack(fill="both", expand=True)
        self.flat_box = box
        # Pack the button first (at the bottom) so it never gets squeezed out.
        ttk.Button(box, text="Save flat view as PNG", command=self.save_flat_view).pack(side="bottom", anchor="e")
        self.figure = Figure(figsize=(4.6, 7.6), dpi=90)
        self.flat = FlatView(self.figure, stacked=True, other_label="other path (not followed)")
        self.canvas = FigureCanvasTkAgg(self.figure, master=box)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        # (When the divider is dragged the figure resizes and re-fits itself:
        # FlatView uses matplotlib's "constrained" layout.)

    # =====================================================================
    # Scenario, start and goal
    # =====================================================================
    def load_scenario(self, name):
        if self.is_planning():
            self.set_status("Wait for planning to finish (or Cancel) before changing the scenario.")
            self.scenario_var.set(self.scenario)
            return
        self.scenario = name
        obstacles, start, goal = get_scenario(name)
        self.obstacles = obstacles
        self.scene.world.set_obstacles(obstacles)
        self.planning_world.set_obstacles(obstacles)
        self.scenario_desc.config(text=SCENARIOS[name]["description"])
        self.flat.set_obstacles(obstacles)
        self.start, self.goal = start, goal
        self.clear_result()
        self.update_endpoints()
        self.set_sliders(goal)
        self.scene.show_arm(start)
        self.set_status(f"Scenario '{name}' loaded. Press Plan.")

    def update_endpoints(self):
        """Refresh ghosts, markers, flat-view dots and the text readout of start/goal."""
        sx, gx = self.fk_world.tool_position(self.start), self.fk_world.tool_position(self.goal)
        self.scene.set_start_goal(self.start, self.goal, sx, gx, self.show_ghosts.get())
        self.flat.set_start_goal(sx, gx)
        fmt = lambda q: "[" + ", ".join(f"{d:5.0f}" for d in np.degrees(q)) + "]"
        start_free = "free" if self.planning_world.is_pose_free(self.start) else "IN COLLISION"
        goal_free = "free" if self.planning_world.is_pose_free(self.goal) else "IN COLLISION"
        self.endpoint_label.config(text=(
            f"START deg {fmt(self.start)}\n  tool ({sx[0]:.2f}, {sx[1]:.2f}, {sx[2]:.2f}) m  {start_free}\n"
            f"GOAL  deg {fmt(self.goal)}\n  tool ({gx[0]:.2f}, {gx[1]:.2f}, {gx[2]:.2f}) m  {goal_free}"))
        self.flat_dirty = True

    def set_endpoint(self, which):
        if self.is_planning():
            return
        q = self.slider_pose()
        if which == "start":
            self.start = q
        else:
            self.goal = q
        self.clear_result()
        self.update_endpoints()
        self.set_status(f"{which.upper()} set from the sliders. Press Plan.")

    def start_from_arm(self):
        """Use wherever the arm is right now (e.g. end of a played path) as the new start."""
        if self.is_planning():
            return
        self.start = self.current_arm_pose()
        self.clear_result()
        self.update_endpoints()
        self.set_status("START set to the arm's current pose.")

    def show_endpoint(self, which):
        self.stop_animations()
        self.manual_var.set(False)
        q = self.start if which == "start" else self.goal
        free = self.scene.show_arm(q)
        self.set_sliders(q)
        self.set_status(f"Showing the {which.upper()} pose ({'free' if free else 'IN COLLISION'}).")

    # =====================================================================
    # Planning (runs in a background thread)
    # =====================================================================
    def on_planner_changed(self):
        """Rebuild the settings boxes for the selected planner."""
        name = self.planner_var.get()
        cls = PLANNERS[name]
        self.planner_desc.config(text=cls.DESCRIPTION)
        if hasattr(self, "info_vars") and self.result is None:
            self.show_result_info()
        for child in self.settings_frame.winfo_children():
            child.destroy()
        vars_ = self.setting_vars.setdefault(name, {})
        for row, (setting, (default, help_text)) in enumerate(cls.SETTINGS.items()):
            if setting not in vars_:
                vars_[setting] = tk.BooleanVar(value=default) if isinstance(default, bool) \
                    else tk.StringVar(value=str(default))
            ttk.Label(self.settings_frame, text=setting + ":").grid(row=row, column=0, sticky="w")
            if isinstance(default, bool):
                ttk.Checkbutton(self.settings_frame, variable=vars_[setting]).grid(row=row, column=1, sticky="w")
            else:
                ttk.Entry(self.settings_frame, textvariable=vars_[setting], width=10).grid(row=row, column=1, sticky="w")
            hint = ttk.Label(self.settings_frame, text="(?)", foreground="#1f4fe0", cursor="question_arrow")
            hint.grid(row=row, column=2, sticky="w", padx=4)
            Tooltip(hint, help_text)                 # the explanation pops up on mouse-over

    def is_planning(self):
        return self.plan_thread is not None and self.plan_thread.is_alive()

    def start_planning(self):
        if self.is_planning():
            return
        name = self.planner_var.get()
        try:
            time_limit = float(self.time_limit_var.get())
            settings = {k: v.get() for k, v in self.setting_vars.get(name, {}).items()}
            planner = PLANNERS[name](self.planning_world, time_limit=time_limit,
                                     seed=int(time.time()) % 100000, record_search=True, **settings)
        except (ValueError, TypeError) as error:
            self.set_status(f"Bad setting: {error}")
            return
        self.manual_var.set(False)
        self.clear_result()
        self.scene.show_arm(self.start)
        self.planner_obj = planner
        start, goal = self.start.copy(), self.goal.copy()
        def work():
            """This function runs in the background thread."""
            try:
                result = planner.plan(start, goal)
                self.mailbox.put(("preparing", None))
                replay = SearchReplay(result.search_log, self.planning_world)
                raw_xyz = self.planning_world.tool_path(result.path) if result.success else np.zeros((0, 3))
                self.mailbox.put(("done", {"result": result, "replay": replay, "raw_xyz": raw_xyz}))
            except Exception:
                self.mailbox.put(("error", traceback.format_exc()))

        self.update_labels()                       # show the cleared state right away
        self.redraw_flat_view()
        self.plan_thread = threading.Thread(target=work, daemon=True)   # daemon: dies with the app
        self.plan_started = time.time()
        self.plan_thread.start()
        self.plan_button.config(state="disabled")
        self.cancel_button.config(state="normal")
        self.scenario_menu.config(state="disabled")
        self.scene.set_text(f"planning with {planner.LABEL} ... (3-D view paused)")
        # Freeze the 3-D view while planning: drawing frames costs CPU time the planner
        # could use, and would make the planning time look worse than it is.
        self.scene.pause_rendering(True)

    def cancel_planning(self):
        if self.is_planning() and self.planner_obj is not None:
            self.planner_obj.cancel_requested = True

    def check_mailbox(self):
        """Called every tick: did the planning thread send anything?"""
        if self.is_planning():
            self.set_status(f"Planning with {self.planner_obj.LABEL} ... {time.time() - self.plan_started:.1f} s "
                            f"(limit {self.planner_obj.time_limit:.0f} s)")
        try:
            kind, payload = self.mailbox.get_nowait()
        except queue.Empty:
            return
        if kind == "preparing":
            self.set_status("Planning finished - preparing the replay ...")
            return
        self.plan_button.config(state="normal")
        self.cancel_button.config(state="disabled")
        self.scenario_menu.config(state="readonly")
        self.scene.pause_rendering(False)           # un-freeze the 3-D view
        if kind == "error":
            self.set_status("The planner crashed - see the terminal for details.")
            print(payload)
            return
        self.result, self.replay = payload["result"], payload["replay"]
        self.raw_path, self.raw_xyz = self.result.path, payload["raw_xyz"]
        self.set_followed("raw")                     # the arm follows the raw path first
        self.smooth_label.config(text="ready: review the raw path, then press Smooth path"
                                 if self.result.success else "no path to smooth")
        self.update_3d_text()
        self.set_status("Done. The search replay is playing - or press E to jump to the end.")
        self.search_restart()
        self.search_playing = True

    def clear_result(self):
        self.stop_animations()
        self.result = self.replay = None
        self.path, self.path_xyz = [], np.zeros((0, 3))
        self.raw_path, self.raw_xyz = [], np.zeros((0, 3))
        self.smoothed_path, self.smoothed_xyz, self.smooth_info = [], np.zeros((0, 3)), None
        self.follow_var.set("raw")
        self.follow_smoothed_button.config(state="disabled")
        self.smooth_label.config(text="plan a path first")
        self.path_pos = 0.0
        self.search_pos = 0.0
        self.scene.text = ""
        self.scene.clear_drawings()
        self.show_result_info()
        self.flat_dirty = True

    # =====================================================================
    # Search replay
    # =====================================================================
    def speed(self):
        return 10 ** self.speed_var.get()

    def search_toggle(self):
        if self.replay is None:
            return
        if self.search_pos >= self.replay.n_events:      # at the end -> start over
            self.search_restart()
        self.search_playing = not self.search_playing
        self.path_playing = False

    def search_restart(self):
        if self.replay is None:
            return
        self.search_pos = 0.0
        self.redraw_search(0)

    def search_jump_end(self):
        if self.replay is None:
            return
        self.search_playing = False
        self.redraw_search(self.replay.n_events)
        self.set_status("Showing the finished search. Press P to move the arm along the path.")

    def redraw_search(self, k):
        """Clear the 3-D drawings and draw the search state after k events from scratch."""
        self.search_pos = float(k)
        self.replay.reset()
        self.scene.clear_drawings()
        self.scene.pause_rendering(True)
        try:
            self.apply_search_changes(self.replay.advance_to(k))
            if self.search_pos >= self.replay.n_events:
                self.draw_final_paths()
        finally:
            self.scene.pause_rendering(False)
        self.scene.show_arm(self.start)
        self.flat_dirty = True

    def apply_search_changes(self, changes):
        """Draw what changed in the replay since the last frame."""
        max_lines = self.max_lines()
        if self.show_tree.get():
            for node in changes["nodes"]:
                self.scene.draw_tree_node(node, self.replay.segment(node), max_lines)
        if self.show_rejected.get():
            self.scene.draw_rejects(changes["rejects"])
        if changes["path_changed"] and self.show_path.get():
            self.scene.draw_path(self.replay.path_xyz)
        if changes["nodes"] or changes["rejects"] or changes["path_changed"]:
            self.flat_dirty = True

    def other_path_xyz(self):
        """Tool points of the path the arm is NOT following (empty if there is none)."""
        if self.smooth_info is None:
            return np.zeros((0, 3))
        return self.raw_xyz if self.follow_var.get() == "smoothed" else self.smoothed_xyz

    def draw_final_paths(self):
        """When the search replay is finished: the followed path solid green, the other
        one (raw or smoothed) pale and dashed behind it."""
        # Pause rendering while adding the lines: otherwise every line waits for a
        # screen frame (~17 ms each, i.e. seconds for a long path).
        self.scene.pause_rendering(True)
        try:
            self.scene.draw_path(self.path_xyz if self.show_path.get() else [])
            self.scene.draw_path(self.other_path_xyz() if self.show_raw.get() else [], pale=True)
        finally:
            self.scene.pause_rendering(False)
        self.flat_dirty = True

    # =====================================================================
    # Smoothing (a separate step after planning)
    # =====================================================================
    def smooth_current_path(self):
        """Smooth the planner's raw path with the chosen method and follow the result."""
        if self.is_planning() or not self.raw_path:
            self.set_status("Plan a path first, then smooth it.")
            return
        method = self.smoothing_var.get()
        # The planner thread is finished, so its world is free for collision checks.
        # Smoothing takes only milliseconds, so it runs right here.
        try:
            gap_cm = max(0.0, float(self.smooth_gap_var.get()))
        except ValueError:
            gap_cm = 1.0
            self.smooth_gap_var.set("1.0")
        path, info = smooth_path(self.planning_world, self.raw_path, method, clearance=gap_cm / 100)
        self.smoothed_path, self.smooth_info = path, info
        self.smoothed_xyz = self.planning_world.tool_path(path)
        self.follow_smoothed_button.config(state="normal")
        self.smooth_label.config(text=f"{info['raw_cost']:.2f} -> {info['cost']:.2f} rad "
                                      f"({100 * (1 - info['cost'] / info['raw_cost']):.0f}% shorter), "
                                      f"{len(self.raw_path)} -> {len(path)} waypoints, "
                                      f"{info['time_s'] * 1000:.0f} ms, {gap_cm:g} cm gap")
        if self.replay is not None and self.search_pos < self.replay.n_events:
            self.search_jump_end()                   # show the finished search behind it
        self.set_followed("smoothed")
        self.update_3d_text()
        self.set_status("Smoothed. Press P to follow it, or switch Follow back to the raw path to compare.")

    def set_followed(self, which):
        """Make the arm follow the 'raw' or the 'smoothed' path."""
        if which == "smoothed" and self.smooth_info is None:
            which = "raw"
        self.follow_var.set(which)
        self.path_playing = False
        if which == "smoothed":
            self.path, self.path_xyz = self.smoothed_path, self.smoothed_xyz
        else:
            self.path, self.path_xyz = self.raw_path, self.raw_xyz
        if self.path:
            steps = [np.linalg.norm(b - a) for a, b in zip(self.path[:-1], self.path[1:])]
            self.path_cum = np.concatenate([[0.0], np.cumsum(steps)])
            self.path_pos = 0.0
            self.scene.show_arm(self.path[0])
        if self.replay is not None and self.search_pos >= self.replay.n_events:
            self.draw_final_paths()
        self.show_result_info()
        self.flat_dirty = True

    def toggle_follow(self):
        self.set_followed("raw" if self.follow_var.get() == "smoothed" else "smoothed")

    def update_3d_text(self):
        r = self.result
        if r is None:
            return
        if not r.success:
            self.scene.set_text(f"{r.planner}: no path ({r.stop_reason})")
            return
        text = f"{r.planner}: {r.time_s:.2f} s, cost {r.path_cost:.2f} rad"
        if self.smooth_info is not None:
            text += f" (smoothed {self.smooth_info['cost']:.2f} rad)"
        self.scene.set_text(text)

    def max_lines(self):
        try:
            return max(1, int(float(self.max_lines_var.get())))
        except ValueError:
            return 1500

    def on_show_changed(self):
        self.scene.set_ghosts_visible(self.show_ghosts.get())
        self.scene.text_visible = self.show_text.get()
        self.scene.set_text(self.scene.text)
        if self.replay is not None:
            self.redraw_search(int(self.search_pos))
        self.flat_dirty = True

    # =====================================================================
    # Path playback
    # =====================================================================
    def path_toggle(self):
        if not self.path:
            return
        self.manual_var.set(False)
        self.search_playing = False
        if self.replay is not None and self.search_pos < self.replay.n_events:
            self.search_jump_end()                       # show the finished search first
        if self.path_pos >= self.path_cum[-1] - 1e-9:
            self.path_pos = 0.0
        self.path_playing = not self.path_playing
        self.set_status("Moving the arm along the path." if self.path_playing else "Path paused.")

    def path_restart(self):
        self.path_playing = False
        self.path_pos = 0.0
        if self.path:
            self.scene.show_arm(self.pose_on_path(0.0))

    def path_step(self, direction):
        """Jump to the next (+1) or previous (-1) waypoint."""
        if not self.path:
            return
        self.manual_var.set(False)
        self.path_playing = False
        i = self.waypoint_index()
        if direction > 0:
            target = self.path_cum[min(i + 1, len(self.path) - 1)]
        else:
            on_waypoint = abs(self.path_pos - self.path_cum[i]) < 1e-9
            target = self.path_cum[max(i - 1, 0)] if on_waypoint else self.path_cum[i]
        self.path_pos = float(target)
        self.scene.show_arm(self.pose_on_path(self.path_pos))

    def on_path_slider(self, value):
        """The user dragged the 'slide along path' slider: move the arm there."""
        if not self.path:
            return
        self.manual_var.set(False)
        self.path_playing = False
        if self.replay is not None and self.search_pos < self.replay.n_events:
            self.search_jump_end()
        self.path_pos = float(value) * self.path_cum[-1]
        self.scene.show_arm(self.pose_on_path(self.path_pos))

    def waypoint_index(self):
        """Index of the last waypoint at or before the current path position."""
        return int(np.searchsorted(self.path_cum, self.path_pos + 1e-9, side="right") - 1)

    def pose_on_path(self, s):
        """The pose after traveling s radians along the path (straight lines between waypoints)."""
        i = min(int(np.searchsorted(self.path_cum, s, side="right") - 1), len(self.path) - 2)
        i = max(i, 0)
        seg = self.path_cum[i + 1] - self.path_cum[i]
        t = 0.0 if seg <= 0 else (s - self.path_cum[i]) / seg
        return self.path[i] + min(max(t, 0.0), 1.0) * (self.path[i + 1] - self.path[i])

    def stop_animations(self):
        self.search_playing = False
        self.path_playing = False

    # =====================================================================
    # Manual mode
    # =====================================================================
    def slider_pose(self):
        return np.radians([v.get() for v in self.slider_vars])

    def set_sliders(self, q):
        for var, angle in zip(self.slider_vars, np.degrees(q)):
            var.set(round(float(angle)))

    def current_arm_pose(self):
        import pybullet as p
        w = self.scene.world
        return np.array([p.getJointState(w.robot, j, physicsClientId=w.client)[0] for j in w.joint_ids])

    def sliders_from_arm(self):
        self.set_sliders(self.current_arm_pose())

    def on_manual_toggled(self):
        self.stop_animations()
        self.last_manual = None
        if not self.manual_var.get():
            self.collision_label.config(text="")
            self.scene.show_arm(self.start)

    def update_manual(self):
        q = self.slider_pose()
        if self.last_manual is not None and np.allclose(q, self.last_manual):
            return                                       # sliders didn't move
        self.last_manual = q
        free = self.scene.show_arm(q)
        self.collision_label.config(text="pose is collision-free" if free else "pose is IN COLLISION",
                                    foreground="#118a2b" if free else "#d62728")

    # =====================================================================
    # Keyboard
    # =====================================================================
    def on_tk_key(self, event):
        # Ignore keys typed into text boxes.
        if isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Spinbox, ttk.Combobox)):
            return
        key = event.keysym.lower()
        names = {"return": "enter", "escape": "esc", "space": "space"}
        self.handle_key(names.get(key, key))

    def handle_key(self, key):
        actions = {
            "enter": self.start_planning, "esc": self.cancel_planning,
            "space": self.search_toggle, "r": self.search_restart, "e": self.search_jump_end,
            "p": self.path_toggle, "n": lambda: self.path_step(+1), "b": lambda: self.path_step(-1),
            "m": lambda: (self.manual_var.set(not self.manual_var.get()), self.on_manual_toggled()),
            "t": lambda: (self.show_tree.set(not self.show_tree.get()), self.on_show_changed()),
            "x": lambda: (self.show_rejected.set(not self.show_rejected.get()), self.on_show_changed()),
            "g": lambda: (self.show_ghosts.set(not self.show_ghosts.get()), self.on_show_changed()),
            "s": self.smooth_current_path, "f": self.toggle_follow,
        }
        planner_names = list(PLANNERS)
        if key.isdigit() and 1 <= int(key) <= len(planner_names):
            self.planner_var.set(planner_names[int(key) - 1])
            self.on_planner_changed()
        elif key in actions:
            actions[key]()

    def poll_pybullet_keys(self):
        import pybullet as p
        for code in self.scene.keyboard_events():
            if code in (p.B3G_RETURN, 13):
                self.handle_key("enter")
            elif code == 27:
                self.handle_key("esc")
            elif code == 32:
                self.handle_key("space")
            elif 0 < code < 256:
                self.handle_key(chr(code).lower())

    # =====================================================================
    # The tick: runs every 30 ms
    # =====================================================================
    def tick(self):
        if self.is_planning():
            # While the planner thread runs, do as little as possible here: Python lets
            # only one thread run Python code at a time, so every PyBullet call made here
            # would slow the planner down (and make its timing less fair).
            self.check_mailbox()
            self.root.after(150, self.tick)
            return
        if not self.scene.connected():                   # the 3-D window was closed
            self.quit()
            return
        now = time.time()
        dt = min(now - self.last_tick, 0.1)
        self.last_tick = now
        self.scene.pause_rendering(True)        # batch all 3-D changes of this tick (much faster)
        try:
            self.poll_pybullet_keys()
            self.check_mailbox()

            if self.search_playing and self.replay is not None:
                rate = max(self.replay.n_events, 1) / SEARCH_REPLAY_SECONDS * self.speed()
                self.search_pos = min(self.search_pos + rate * dt, self.replay.n_events)
                self.apply_search_changes(self.replay.advance_to(int(self.search_pos)))
                if self.search_pos >= self.replay.n_events:
                    self.search_playing = False
                    self.draw_final_paths()
                    self.set_status("Search replay finished. Press P to move the arm along the path.")

            if self.path_playing and self.path:
                self.path_pos = min(self.path_pos + PATH_SPEED_RAD_S * self.speed() * dt, self.path_cum[-1])
                self.scene.show_arm(self.pose_on_path(self.path_pos))
                if self.path_pos >= self.path_cum[-1]:
                    self.path_playing = False

            if self.manual_var.get():
                self.update_manual()

            self.update_labels()
            if self.flat_dirty and now - self.last_flat_draw > (0.25 if self.search_playing else 0.05):
                self.redraw_flat_view()
                self.last_flat_draw = now
        except Exception:
            traceback.print_exc()
        finally:
            self.scene.pause_rendering(False)       # draw one frame with everything
        self.root.after(30, self.tick)

    def update_labels(self):
        self.search_play_button.config(text="|| Pause [Space]" if self.search_playing else "> Play [Space]")
        self.path_play_button.config(text="|| Pause path [P]" if self.path_playing else "> Play path [P]")
        if self.replay is not None:
            r = self.replay
            self.search_label.config(text=f"event {int(self.search_pos):,}/{r.n_events:,}  |  "
                                          f"nodes {r.nodes_shown:,}/{r.n_nodes:,}  |  rejected {len(r.rejected):,}")
        else:
            self.search_label.config(text="no search yet")
        if self.path:
            total = self.path_cum[-1]
            self.path_label.config(text=f"waypoint {self.waypoint_index() + 1} / {len(self.path)}   "
                                        f"{self.path_pos:.2f} / {total:.2f} rad traveled")
            self.path_slider_var.set(self.path_pos / total if total > 0 else 0.0)
            percent = 100.0 * self.path_pos / total if total > 0 else 0.0
            self.info_vars["arm"].set(f"{percent:.0f}% of {self.follow_var.get()} path  "
                                      f"({self.path_pos:.2f} / {total:.2f} rad)")
        else:
            self.path_label.config(text="no path yet")

    def redraw_flat_view(self):
        r = self.replay
        self.flat.set_tree(r.all_segments() if (r is not None and self.show_tree.get()) else [])
        self.flat.set_rejected(r.rejected if (r is not None and self.show_rejected.get()) else [])
        if r is not None and self.show_path.get():
            done = self.search_pos >= r.n_events
            self.flat.set_path(self.path_xyz if done else r.path_xyz)
            self.flat.set_other_path(self.other_path_xyz() if (done and self.show_raw.get()) else [])
        else:
            self.flat.set_path([])
            self.flat.set_other_path([])
        title = f"{self.result.planner} on '{self.scenario}'" if self.result else f"'{self.scenario}'"
        self.flat_box.config(text=f" Flat view (tool-tip positions): {title} ")
        self.canvas.draw_idle()
        self.flat_dirty = False

    def save_flat_view(self):
        folder = os.path.join(PROJECT_FOLDER, "results", "trees")
        os.makedirs(folder, exist_ok=True)
        label = self.result.planner.replace("*", "_star") if self.result else "none"
        path = os.path.join(folder, f"gui_{self.scenario}_{label}_{time.strftime('%H%M%S')}.png")
        self.figure.savefig(path, dpi=150)
        self.set_status(f"Saved {path}")

    def set_status(self, text):
        """Show a short message under the result (what just happened / what to do next)."""
        self.status_label.config(text=text)

    def quit(self):
        self.cancel_planning()
        if self.plan_thread is not None:
            self.plan_thread.join(timeout=2)
        try:
            self.root.destroy()
        except tk.TclError:
            pass
        for world in (self.planning_world, self.fk_world, self.scene):
            try:
                world.close()
            except Exception:
                pass

    def run(self):
        self.root.mainloop()
