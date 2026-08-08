# Reaction wheel simulation

Single-axis reaction wheel attitude control: platform on a low-friction bearing,
one wheel, motor torque limits, wheel speed saturation, bearing friction, sensor
noise, a discrete PD controller and a complementary filter.

## Run it

```bash
pip install numpy matplotlib
python run_live.py        # interactive window
python run_batch.py       # headless, writes reaction_wheel_run.png
```

In VS Code, open `run_live.py` and hit Run. A window opens; drag the sliders
while it runs.

## Controls in the live view

| Control | What it does |
|---|---|
| `target [deg]` slider | commanded platform angle, −180…180 |
| `exact` text box | type a precise target and press Enter |
| `wn [rad/s]` | closed-loop natural frequency (higher = faster, more torque) |
| `zeta [-]` | damping ratio (below ~0.7 starts overshooting) |
| `slew [rad/s]` | reference ramp rate; low values keep you out of saturation |
| `tau_max [mN m]` | motor torque limit |
| `disturbance [mN m]` | constant external torque on the platform |
| `speed x` | sim time per wall-clock second |
| Pause / Reset | freeze, or restart from zero keeping the current target |

Red dashed lines on the wheel-speed and torque plots are the saturation limits;
a red `TORQUE SAT` / `WHEEL SAT` flag appears bottom-right when you hit them.

## File layout

```
run_live.py                  entry point - interactive window
run_batch.py                 entry point - headless run + PNG
reaction_wheel/
    __init__.py              package exports
    config.py                all tunable parameters, nothing else
    dynamics.py              equations of motion, saturation, RK4 integrator
    estimator.py             sensor noise model + complementary filter
    controller.py            PD controller + reference ramp + gain mapping
    simulator.py             steps the loop, logs telemetry
    live_view.py             the interactive UI
    plots.py                 static plots + text summary
archive/
    original_monolithic_sim.py   the single-file version this came from
```

Each module has one job. Change the rig? Edit `config.py` only. Change the
control law? `controller.py` only. Change how it looks? `live_view.py` only.

## Model notes

Momentum about the axis is `H = J_b·w + J_w·w_w`. The motor applies `+tau` to
the wheel and `−tau` to the platform:

```
J_b · dw/dt   = −tau + tau_friction + tau_dist
J_w · dw_w/dt = +tau
```

Gains are specified as a closed-loop shape rather than raw numbers:
`Kp = J_b·wn²`, `Kd = 2·zeta·sqrt(Kp·J_b)`. Pick `wn` and `zeta`, never tune blind.

The default parameters in `config.py` are placeholders. Measure your real
inertias, friction and torque limit and replace them.

The residual steady-state error (~2.6° at defaults) is real, not a bug: PD has no
integral term, so Coulomb friction and gyro bias leave an offset. Add an integral
term in `controller.py` if you want it gone.
