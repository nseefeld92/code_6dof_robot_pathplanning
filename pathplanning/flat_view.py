"""
flat_view.py -- the 2-D "flat view" of a search: a TOP view (x-y) and a SIDE view (x-z).

The planners search in 6-D joint space, which can't be drawn. So for every pose the
planner explored we compute where the robot's TOOL TIP would be (x, y, z in meters)
and draw that instead:
    orange lines/dots : the search tree (a line from each node's parent to the node)
    red x's           : rejected tries (poses or moves that collided)
    green line        : the path of the tool tip
    pale dashed line  : a second path for comparison (e.g. the raw path before smoothing)
    blue / red dots   : start / goal tool positions
    grey rectangles   : obstacles seen from above / from the side
    grey square       : the robot base at (0, 0)

The same class is used by
    - the GUI (embedded live in the control panel, updated while the search replays)
    - plot_search_tree.py (saves a PNG for the presentation)
"""

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle

TREE_COLOR = "#e8a33d"
NODE_COLOR = "#b8770b"
REJECT_COLOR = "#d62728"
PATH_COLOR = "#118a2b"
RAW_PATH_COLOR = "#8cc79a"
START_COLOR = "#1f4fe0"
GOAL_COLOR = "#e0201f"
OBSTACLE_COLOR = "#9a9a9a"

# Which coordinates each panel shows: (horizontal axis, vertical axis) as indices
# into (x, y, z) = (0, 1, 2).
PANELS = [("Top view (looking down)", 0, 1, "X [m]", "Y [m]", (-1.0, 1.0)),
          ("Side view (looking along +Y)", 0, 2, "X [m]", "Z [m]", (-0.1, 1.3))]


class FlatView:
    def __init__(self, figure, stacked=False, other_label="raw path (before smoothing)"):
        """Create the two panels on a matplotlib Figure.
        stacked=False puts them side by side; True puts the side view under the top view.
        other_label is the legend text for the pale dashed comparison path."""
        self.fig = figure
        # "Constrained" layout keeps titles and labels from overlapping and re-fits the
        # panels automatically whenever the figure is resized (e.g. the GUI's divider).
        try:
            figure.set_layout_engine("constrained")       # matplotlib 3.6 and newer
        except AttributeError:
            figure.set_constrained_layout(True)          # older matplotlib
        rows, cols = (2, 1) if stacked else (1, 2)
        self.axes = [figure.add_subplot(rows, cols, k + 1) for k in range(2)]
        self.tree_lines, self.node_dots, self.reject_dots = [], [], []
        self.path_lines, self.start_dots, self.goal_dots = [], [], []
        self.raw_path_lines = []
        self.obstacle_patches = []

        for ax, (title, h, v, xlabel, ylabel, vlim) in zip(self.axes, PANELS):
            ax.set_title(title, fontsize=10)
            ax.set_xlabel(xlabel, fontsize=9)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.set_xlim(-1.0, 1.0)
            ax.set_ylim(*vlim)
            ax.set_aspect("equal")
            ax.grid(True, color="#e6e6e6", linewidth=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=8)
            # Robot base: a small grey square at the origin.
            ax.add_patch(Rectangle((-0.03, -0.03), 0.06, 0.06,
                                   color="#7a7a7a", zorder=3, label="robot base"))
            # Empty drawing objects we fill in later (much faster than re-creating them).
            lines = LineCollection([], colors=TREE_COLOR, linewidths=0.6, zorder=2)
            ax.add_collection(lines)
            self.tree_lines.append(lines)
            self.node_dots.append(ax.scatter([], [], s=4, color=NODE_COLOR, zorder=2))
            self.reject_dots.append(ax.scatter([], [], s=10, marker="x", linewidths=0.7,
                                               color=REJECT_COLOR, zorder=2, label="rejected try"))
            self.raw_path_lines.append(ax.plot([], [], "--", color=RAW_PATH_COLOR, linewidth=1.8,
                                               zorder=4, label=other_label)[0])
            self.path_lines.append(ax.plot([], [], color=PATH_COLOR, linewidth=2.5,
                                           zorder=4, label="final path")[0])
            self.start_dots.append(ax.scatter([], [], s=90, color=START_COLOR, edgecolors="white",
                                              linewidths=1.2, zorder=5, label="start"))
            self.goal_dots.append(ax.scatter([], [], s=90, color=GOAL_COLOR, edgecolors="white",
                                             linewidths=1.2, zorder=5, label="goal"))
        self.axes[0].legend(loc="lower left", fontsize=7, framealpha=0.9)

    # The helpers below take arrays of (x, y, z) points and give each panel its two columns.
    def set_obstacles(self, boxes):
        """boxes = scenario obstacle list ({"center":..., "size":...})."""
        for patch in self.obstacle_patches:
            patch.remove()
        self.obstacle_patches = []
        for ax, (_t, h, v, _x, _y, _l) in zip(self.axes, PANELS):
            for b in boxes:
                c, s = b["center"], b["size"]
                patch = Rectangle((c[h] - s[h] / 2, c[v] - s[v] / 2), s[h], s[v],
                                  facecolor=OBSTACLE_COLOR, edgecolor="#5a5a5a", alpha=0.75, zorder=1)
                ax.add_patch(patch)
                self.obstacle_patches.append(patch)

    def set_start_goal(self, start_xyz, goal_xyz):
        for k, (_t, h, v, _x, _y, _l) in enumerate(PANELS):
            self.start_dots[k].set_offsets([[start_xyz[h], start_xyz[v]]])
            self.goal_dots[k].set_offsets([[goal_xyz[h], goal_xyz[v]]])

    def set_tree(self, segments):
        """segments = array of shape (N, 2, 3): N lines, each from a parent point to a child point."""
        segments = np.asarray(segments, dtype=float).reshape(-1, 2, 3)
        for k, (_t, h, v, _x, _y, _l) in enumerate(PANELS):
            self.tree_lines[k].set_segments(segments[:, :, [h, v]])
            self.node_dots[k].set_offsets(segments[:, 1, [h, v]] if len(segments) else np.zeros((0, 2)))

    def set_rejected(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        for k, (_t, h, v, _x, _y, _l) in enumerate(PANELS):
            self.reject_dots[k].set_offsets(points[:, [h, v]] if len(points) else np.zeros((0, 2)))

    def set_path(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        for k, (_t, h, v, _x, _y, _l) in enumerate(PANELS):
            self.path_lines[k].set_data(points[:, h], points[:, v])

    def set_other_path(self, points):
        """A comparison path, drawn pale and dashed behind the main one."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        for k, (_t, h, v, _x, _y, _l) in enumerate(PANELS):
            self.raw_path_lines[k].set_data(points[:, h], points[:, v])

    def set_title(self, text):
        self.fig.suptitle(text, fontsize=10)
