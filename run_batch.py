"""
run_batch.py -- headless run: no window, just numbers and a PNG.

    python run_batch.py               # 90 deg slew, 25 s
    python run_batch.py 45 15         # 45 deg slew, 15 s
"""

import sys

import matplotlib
matplotlib.use("Agg")

from reaction_wheel.plots import plot_run, summarize
from reaction_wheel.simulator import ReactionWheelSimulator


def main() -> int:
    target_deg = float(sys.argv[1]) if len(sys.argv) > 1 else 90.0
    t_end = float(sys.argv[2]) if len(sys.argv) > 2 else 25.0

    sim = ReactionWheelSimulator()
    log = sim.run_batch(t_end=t_end, target_deg=target_deg)

    print(summarize(log, sim.plant))
    filename = plot_run(log, sim.plant,
                        title=f"Single-axis reaction wheel: {target_deg:g} deg slew")
    print("saved:", filename)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
