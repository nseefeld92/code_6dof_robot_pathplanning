"""
pathplanning -- the code behind run_gui.py, run_benchmark.py and make_plots.py.

    robot_world.py   the PyBullet world: robot + obstacles + collision checks
    scenarios.py     the test scenes (empty, single_box, shelf)
    results.py       PlanResult (the measured numbers) and SearchLog (for the animation)
    planners/        A*, RRT, RRT* and the registry for adding new ones
    flat_view.py     the 2-D top/side "flat view" drawing (used by the GUI and the plots)
    gui/             the interactive visualizer

(A folder with an __init__.py file is a Python "package": you can import from it,
e.g.  from pathplanning.scenarios import get_scenario )
"""
