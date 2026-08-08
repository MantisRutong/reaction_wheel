"""
run_live.py -- START HERE.

In VS Code: open this file and press the Run button (or F5). A window opens with
the platform animating on the left, live traces on the right, and sliders at the
bottom that take effect immediately.

Drag "target [deg]" (or type an exact number in the box beside it) to command
a new angle while the simulation is running.

    python run_live.py            # 90 deg target
    python run_live.py 45         # start at a 45 deg target
"""

import sys

import matplotlib


def _select_gui_backend() -> bool:
    """Try to get an interactive window. Returns True if we got one."""
    if matplotlib.get_backend().lower() not in ("agg", "template"):
        return True
    for backend in ("macosx", "qtagg", "tkagg"):
        try:
            matplotlib.use(backend, force=True)
            return True
        except Exception:
            continue
    return False


def main() -> int:
    target_deg = float(sys.argv[1]) if len(sys.argv) > 1 else 90.0

    if not _select_gui_backend():
        print("No interactive matplotlib backend available.\n"
              "Install one (pip install PyQt5) or use run_batch.py instead.")
        return 1

    from reaction_wheel.live_view import launch
    from reaction_wheel.simulator import ReactionWheelSimulator

    launch(initial_target_deg=target_deg, simulator=ReactionWheelSimulator())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
