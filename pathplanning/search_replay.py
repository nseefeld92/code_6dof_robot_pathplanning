"""
search_replay.py -- turns a planner's SearchLog (its diary) into something drawable,
and lets the GUI "play" the search forward and backward.

WHAT IT DOES
  1. Converts every pose in the diary into a TOOL-TIP position (x, y, z) once, up front
     (forward kinematics), so drawing later is fast.
  2. Keeps a "cursor": how many diary events have been applied so far. advance_to(k)
     applies events until k events are done. Going backwards (restart) simply resets
     and re-applies from the beginning.
  3. Reports WHAT CHANGED in each step, so the 3-D view only has to draw the new lines
     instead of redrawing thousands every frame.
"""

import numpy as np


class SearchReplay:
    def __init__(self, log, world):
        """log = SearchLog from a planner (planner made with record_search=True),
        world = a RobotWorld used only for forward kinematics."""
        self.events = []
        self.node_xyz = np.array([world.tool_position(q) for q in log.nodes]).reshape(-1, 3)
        # Pre-convert the events so each one already holds tool-tip coordinates.
        for event in log.events:
            kind = event[0]
            if kind == "node":                       # ("node", child, parent)
                self.events.append(event)
            elif kind == "rewire":                   # ("rewire", child, new_parent)
                self.events.append(event)
            elif kind == "reject":                   # ("reject", pose) -> ("reject", xyz)
                self.events.append(("reject", world.tool_position(event[1])))
            elif kind == "path":                     # ("path", poses, cost) -> ("path", xyz_list, cost)
                self.events.append(("path", world.tool_path(event[1]), event[2]))
        self.n_events = len(self.events)
        self.n_nodes = len(self.node_xyz)
        self.n_rejects = sum(1 for e in self.events if e[0] == "reject")
        self.reset()

    def reset(self):
        """Go back to 'nothing has happened yet'."""
        self.cursor = 0                              # number of events applied
        self.parent = np.full(self.n_nodes, -2)      # -2 = node not visible yet, -1 = root
        self.rejected = []                           # tool positions of rejected tries
        self.path_xyz = np.zeros((0, 3))             # best path so far (tool positions)
        self.path_cost = float("nan")
        self.nodes_shown = 0

    def advance_to(self, k):
        """Apply events until `k` events are done. Returns a dictionary of what changed:
            "reset"        : True if we had to start over (going backwards)
            "nodes"        : node numbers that appeared or got a new parent (redraw their line)
            "rejects"      : new rejected tool positions
            "path_changed" : True if a new best path appeared
        """
        k = int(max(0, min(k, self.n_events)))
        changes = {"reset": False, "nodes": [], "rejects": [], "path_changed": False}
        if k < self.cursor:                          # going backwards -> start over
            self.reset()
            changes["reset"] = True
        while self.cursor < k:
            event = self.events[self.cursor]
            kind = event[0]
            if kind == "node":
                _, child, parent = event
                self.parent[child] = parent
                self.nodes_shown += 1
                changes["nodes"].append(child)
            elif kind == "rewire":
                _, child, new_parent = event
                self.parent[child] = new_parent
                changes["nodes"].append(child)
            elif kind == "reject":
                self.rejected.append(event[1])
                changes["rejects"].append(event[1])
            elif kind == "path":
                self.path_xyz, self.path_cost = event[1], event[2]
                changes["path_changed"] = True
            self.cursor += 1
        return changes

    def segment(self, node):
        """(parent_xyz, child_xyz) for one visible node, or None for the root/hidden nodes."""
        parent = self.parent[node]
        if parent < 0:
            return None
        return self.node_xyz[parent], self.node_xyz[node]

    def all_segments(self):
        """Every visible tree line as an array of shape (N, 2, 3)."""
        children = np.flatnonzero(self.parent >= 0)
        if len(children) == 0:
            return np.zeros((0, 2, 3))
        return np.stack([self.node_xyz[self.parent[children]], self.node_xyz[children]], axis=1)
