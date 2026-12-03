"""
planners/__init__.py -- the list of planners the project knows about (the "registry").

The GUI buttons, the benchmark and the plots are all built from PLANNERS below,
so a planner that is registered here shows up everywhere automatically.

=====================  HOW TO ADD A NEW PLANNER  =====================
  1. Copy  planners/template_planner.py  to e.g.  planners/my_planner.py
     and write your algorithm in its search() method (the template explains how).
  2. Add ONE line to the REGISTER list below, e.g.
         ("my_planner", "MyPlanner"),
     = (file name without .py, class name inside that file)
  That's it -- run `python check_setup.py` to test it.
======================================================================
"""

import importlib

REGISTER = [
    ("astar", "AStar"),
    ("rrt", "RRT"),
    ("rrt_star", "RRTStar"),
    ("informed_rrt_star", "InformedRRTStar"),   # added the "one line" way - delete to remove
    # ("template_planner", "StraightLine"),   # <- un-comment to try the example planner
]

# Build the dictionary  {"astar": AStar, "rrt": RRT, "rrt_star": RRTStar}.
# importlib.import_module loads a file by its name (like writing `from . import astar`),
# and getattr(module, "AStar") fetches the class called "AStar" out of it.
PLANNERS = {}
for file_name, class_name in REGISTER:
    module = importlib.import_module("." + file_name, package=__name__)
    planner_class = getattr(module, class_name)
    PLANNERS[planner_class.NAME] = planner_class


def make_planner(name, world, **options):
    """Create a planner by its NAME, e.g. make_planner("rrt_star", world, time_limit=10)."""
    if name not in PLANNERS:
        raise ValueError(f"unknown planner '{name}'. Known planners: {list(PLANNERS)}")
    return PLANNERS[name](world, **options)
