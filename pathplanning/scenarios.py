"""
scenarios.py -- the test problems ("scenes") the planners are compared on.

Each scenario is a dictionary with:
  description : one line shown in the GUI
  obstacles   : list of boxes, each {"center": (x, y, z), "size": (sx, sy, sz)} in meters.
                The robot base is at (0, 0, 0), +z is up, and the arm reaches ~0.85 m.
  start       : the 6 joint angles the arm starts at (DEGREES here, because degrees
                are easier for people to read; get_scenario() converts to radians)
  goal        : the 6 joint angles the arm must reach (degrees)

Joint order: [shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3]
  shoulder_pan  = turn the whole arm left/right
  shoulder_lift = raise/lower the upper arm   (-90 deg points it straight up)
  elbow         = bend the elbow
  wrist_1..3    = the three wrist joints

HOW TO ADD A SCENARIO
  1. Copy one entry below and give it a new name.
  2. Change the boxes.
  3. Open the GUI (python run_gui.py), pick your scenario, turn on "Manual mode" and
     drag the joint sliders to find a start and a goal pose that are NOT red
     (red = in collision). The panel shows the slider angles in degrees -- type them in.
  4. Run `python check_setup.py`; it tells you if a start or goal pose is in collision.
"""

import numpy as np

SCENARIOS = {
    # No obstacles at all: measures the "baseline" cost of each algorithm.
    "empty": {
        "description": "Empty world - a plain move from A to B (easiest)",
        "obstacles": [],
        "start": [0, -90, 0, -90, 0, 0],
        "goal": [90, -45, 45, -90, 0, 0],
    },

    # One tall post in front of the robot; the arm has to swing over or around it.
    "single_box": {
        "description": "One tall box between start and goal (medium)",
        "obstacles": [
            {"center": (0.45, 0.25, 0.30), "size": (0.16, 0.16, 0.60)},
        ],
        "start": [0, -45, 45, -90, 0, 0],
        "goal": [90, -45, 45, -90, 0, 0],
    },

    # A shelf: bottom board, top board and a back wall. The tool must end up in the
    # slot between the two boards (the hardest scene: a narrow passage).
    "shelf": {
        "description": "Reach into the gap between two shelf boards (hardest)",
        "obstacles": [
            {"center": (0.50, 0.0, 0.20), "size": (0.30, 0.60, 0.04)},   # bottom board
            {"center": (0.50, 0.0, 0.55), "size": (0.30, 0.60, 0.04)},   # top board
            {"center": (0.67, 0.0, 0.38), "size": (0.04, 0.60, 0.36)},   # back wall
        ],
        "start": [-90, -90, 0, -90, 0, 0],
        "goal": [-15.5, -58.4, 100.3, -154.1, -113.4, 0],
    },
}


def scenario_names():
    """List of all scenario names, e.g. ['empty', 'single_box', 'shelf']."""
    return list(SCENARIOS.keys())


def get_scenario(name):
    """Return (obstacles, start, goal) for a scenario, with start/goal in RADIANS
    as numpy arrays (the planners do math on them, e.g. goal - start).

    Use it like:   obstacles, start, goal = get_scenario("shelf")
    """
    s = SCENARIOS[name]
    start = np.radians(np.array(s["start"], dtype=float))
    goal = np.radians(np.array(s["goal"], dtype=float))
    return s["obstacles"], start, goal
