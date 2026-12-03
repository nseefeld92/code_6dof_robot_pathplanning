"""
tree.py -- the search tree shared by RRT and RRT*.

A tree is a set of poses ("nodes") where every node except the first (the start)
points to one "parent" node. Following the parents from any node always leads
back to the start, which is how we read out a path.

HOW IT IS STORED (simple parallel lists, indexed by node number)
    poses[i]    : the 6 joint angles of node i (rows of a numpy array, for fast math)
    parent[i]   : the node number of node i's parent (-1 for the start)
    cost[i]     : path length from the start to node i through the tree ("cost-to-come")
    children[i] : list of node numbers whose parent is i (RRT* needs this to update
                  costs after rewiring)

NEAREST-NEIGHBOR SEARCH
    nearest() and near() compare the new pose against EVERY node ("brute force"), so
    one call takes O(n) time for a tree of n nodes, and growing a tree of n nodes takes
    O(n^2) total. A k-d tree would make this O(log n) per call; brute force is kept on
    purpose because it is easy to read and its cost shows up nicely in the complexity
    graphs. (numpy does the O(n) loop in fast C code, so it is still quick.)
"""

import numpy as np


class Tree:
    def __init__(self, root_pose, capacity=1024):
        dof = len(root_pose)
        # Pre-allocate room for `capacity` poses; we double it when it fills up.
        # (Growing a numpy array one row at a time would be very slow.)
        self.poses = np.zeros((capacity, dof))
        self.poses[0] = root_pose
        self.parent = [-1]
        self.cost = [0.0]
        self.children = [[]]
        self.size = 1                          # how many nodes are in use

    def add(self, pose, parent_index):
        """Add a node and return its number."""
        if self.size == len(self.poses):       # full -> make the array twice as big
            self.poses = np.vstack([self.poses, np.zeros_like(self.poses)])
        i = self.size
        self.poses[i] = pose
        self.parent.append(parent_index)
        self.cost.append(self.cost[parent_index] + float(np.linalg.norm(pose - self.poses[parent_index])))
        self.children.append([])
        self.children[parent_index].append(i)
        self.size += 1
        return i

    def distances_to(self, pose):
        """Distance from `pose` to every node, as one numpy array (O(n))."""
        return np.linalg.norm(self.poses[:self.size] - pose, axis=1)

    def nearest(self, pose):
        """Number of the node closest to `pose`."""
        return int(np.argmin(self.distances_to(pose)))

    def near(self, pose, radius):
        """Numbers of all nodes within `radius` of `pose`, plus their distances."""
        d = self.distances_to(pose)
        idx = np.flatnonzero(d <= radius)      # positions where the condition is True
        return idx, d[idx]

    def change_parent(self, i, new_parent):
        """RRT* rewiring: give node i a new (cheaper) parent, then fix the stored cost
        of node i AND of everything below it in the tree (its descendants), because
        their route to the start just got shorter too."""
        self.children[self.parent[i]].remove(i)
        self.children[new_parent].append(i)
        self.parent[i] = new_parent
        new_cost = self.cost[new_parent] + float(np.linalg.norm(self.poses[i] - self.poses[new_parent]))
        saving = self.cost[i] - new_cost
        # Walk down the subtree with a "to do" list (a stack) and subtract the saving.
        todo = [i]
        while todo:
            k = todo.pop()
            self.cost[k] -= saving
            todo.extend(self.children[k])

    def path_to(self, i):
        """Poses from the start to node i (follow parents backwards, then reverse)."""
        path = []
        while i != -1:
            path.append(self.poses[i].copy())
            i = self.parent[i]
        return path[::-1]                      # [::-1] reverses a list
