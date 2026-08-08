"""
live_view.py -- interactive real-time view of the simulation.

Left  : top-down animation of the platform and the wheel.
Right : scrolling angle / wheel-speed / torque traces.
Bottom: sliders and buttons you can move WHILE it runs.

The one you probably came for is the "target [deg]" slider (or the text box
next to it, if you want an exact number).
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, Slider, TextBox

from .simulator import ReactionWheelSimulator

RAD_S_TO_RPM = 60.0 / (2.0 * np.pi)

# Colours kept in one place so the whole view restyles from here.
COLOR_TRUE = "#1f77b4"
COLOR_EST = "#ff7f0e"
COLOR_REF = "#444444"
COLOR_TARGET = "#d62728"
COLOR_WHEEL = "#2ca02c"
COLOR_PLATFORM = "#3b6ea5"


class LiveSimulationView:
    """Owns the figure, the widgets and the animation timer."""

    FRAME_INTERVAL_MS = 25          # wall-clock time between redraws
    PLOT_WINDOW_S = 20.0            # width of the scrolling time axis
    PLOT_DECIMATION = 20            # keep every Nth telemetry sample when plotting

    def __init__(self, simulator: ReactionWheelSimulator = None,
                 initial_target_deg: float = 90.0):
        self.sim = simulator or ReactionWheelSimulator()
        self.sim.set_target_deg(initial_target_deg)

        self.running = True
        self.time_scale = 1.0       # 1.0 = real time

        self.fig = plt.figure(figsize=(14.5, 8.6))
        self.fig.canvas.manager.set_window_title("Reaction wheel - live simulation")

        self._build_animation_axis()
        self._build_trace_axes()
        self._build_controls(initial_target_deg)

        self.animation = FuncAnimation(
            self.fig, self._on_frame, interval=self.FRAME_INTERVAL_MS,
            blit=False, cache_frame_data=False)

    # ------------------------------------------------------------------
    # layout
    # ------------------------------------------------------------------
    def _build_animation_axis(self):
        ax = self.fig.add_axes([0.03, 0.34, 0.36, 0.60])
        ax.set_aspect("equal")
        ax.set_xlim(-1.35, 1.35)
        ax.set_ylim(-1.35, 1.35)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("platform, viewed from above", fontsize=10)

        # static compass rings
        ax.add_patch(plt.Circle((0, 0), 1.15, fill=False, color="#cccccc", lw=1))
        for deg in range(0, 360, 30):
            a = np.deg2rad(deg)
            ax.plot([1.15 * np.cos(a), 1.25 * np.cos(a)],
                    [1.15 * np.sin(a), 1.25 * np.sin(a)],
                    color="#cccccc", lw=1)

        # target and reference directions
        self.target_line, = ax.plot([], [], color=COLOR_TARGET, ls="--", lw=1.6,
                                    label="target")
        self.reference_line, = ax.plot([], [], color=COLOR_REF, ls=":", lw=1.4,
                                       label="reference")
        # platform body
        self.platform_patch = plt.Polygon(np.zeros((4, 2)), closed=True,
                                          facecolor=COLOR_PLATFORM, alpha=0.35,
                                          edgecolor=COLOR_PLATFORM, lw=2)
        ax.add_patch(self.platform_patch)
        self.platform_arrow, = ax.plot([], [], color=COLOR_PLATFORM, lw=3,
                                       label="platform")

        # reaction wheel at the centre
        ax.add_patch(plt.Circle((0, 0), 0.30, facecolor="white",
                                edgecolor=COLOR_WHEEL, lw=2))
        self.wheel_spokes = [ax.plot([], [], color=COLOR_WHEEL, lw=2)[0]
                             for _ in range(3)]

        self.readout = ax.text(-1.30, -1.28, "", fontsize=9, family="monospace",
                               va="bottom")
        ax.legend(loc="upper left", fontsize=8, framealpha=0.85)
        self.ax_view = ax

    def _build_trace_axes(self):
        self.ax_angle = self.fig.add_axes([0.50, 0.755, 0.46, 0.185])
        self.ax_wheel = self.fig.add_axes([0.50, 0.555, 0.46, 0.165],
                                          sharex=self.ax_angle)
        self.ax_torque = self.fig.add_axes([0.50, 0.355, 0.46, 0.165],
                                           sharex=self.ax_angle)

        self.line_target, = self.ax_angle.plot([], [], color=COLOR_TARGET,
                                               ls="--", lw=1, label="target")
        self.line_ref, = self.ax_angle.plot([], [], color=COLOR_REF,
                                            ls=":", lw=1, label="reference")
        self.line_theta, = self.ax_angle.plot([], [], color=COLOR_TRUE,
                                              lw=1.6, label="true")
        self.line_theta_est, = self.ax_angle.plot([], [], color=COLOR_EST,
                                                  lw=1, alpha=0.8, label="estimated")
        self.ax_angle.set_ylabel("angle [deg]")
        self.ax_angle.legend(fontsize=7, ncol=4, loc="upper right")

        self.line_wheel, = self.ax_wheel.plot([], [], color=COLOR_WHEEL, lw=1.4)
        self.ax_wheel.set_ylabel("wheel [rpm]")

        self.line_torque, = self.ax_torque.plot([], [], color="#8c564b", lw=1.2)
        self.ax_torque.set_ylabel("torque [mN m]")
        self.ax_torque.set_xlabel("time [s]")

        for ax in (self.ax_angle, self.ax_wheel, self.ax_torque):
            ax.grid(alpha=0.3)
        for ax in (self.ax_angle, self.ax_wheel):
            plt.setp(ax.get_xticklabels(), visible=False)

        self._draw_limit_lines()

    def _draw_limit_lines(self):
        """Red dashed saturation limits; redrawn when the limits change."""
        for artist in getattr(self, "_limit_artists", []):
            artist.remove()
        p = self.sim.plant
        self._limit_artists = [
            self.ax_wheel.axhline(p.w_max_rpm, color="r", ls="--", lw=1),
            self.ax_wheel.axhline(-p.w_max_rpm, color="r", ls="--", lw=1),
            self.ax_torque.axhline(p.tau_max * 1e3, color="r", ls="--", lw=1),
            self.ax_torque.axhline(-p.tau_max * 1e3, color="r", ls="--", lw=1),
        ]

    def _build_controls(self, initial_target_deg):
        def slider_axis(y):
            return self.fig.add_axes([0.13, y, 0.50, 0.026])

        c = self.sim.config.controller
        p = self.sim.plant

        self.slider_target = Slider(slider_axis(0.255), "target [deg]",
                                    -180.0, 180.0, valinit=initial_target_deg,
                                    valstep=1.0, color=COLOR_TARGET)
        self.slider_wn = Slider(slider_axis(0.210), "wn [rad/s]",
                                0.05, 3.0, valinit=c.wn)
        self.slider_zeta = Slider(slider_axis(0.165), "zeta [-]",
                                  0.1, 2.0, valinit=c.zeta)
        self.slider_slew = Slider(slider_axis(0.120), "slew [rad/s]",
                                  0.02, 2.0, valinit=c.max_slew_rate)
        self.slider_torque = Slider(slider_axis(0.075), "tau_max [mN m]",
                                    1.0, 100.0, valinit=p.tau_max * 1e3)
        self.slider_disturb = Slider(slider_axis(0.030), "disturbance [mN m]",
                                     -10.0, 10.0, valinit=p.tau_dist * 1e3)

        self.slider_target.on_changed(self._on_target_slider)
        self.slider_wn.on_changed(self._on_gain_slider)
        self.slider_zeta.on_changed(self._on_gain_slider)
        self.slider_slew.on_changed(self._on_slew_slider)
        self.slider_torque.on_changed(self._on_torque_slider)
        self.slider_disturb.on_changed(self._on_disturbance_slider)

        self.textbox_target = TextBox(
            self.fig.add_axes([0.755, 0.248, 0.075, 0.042]),
            "exact ", initial=f"{initial_target_deg:g}")
        self.textbox_target.on_submit(self._on_target_text)

        self.button_pause = Button(
            self.fig.add_axes([0.755, 0.175, 0.10, 0.050]), "Pause")
        self.button_pause.on_clicked(self._on_pause)

        self.button_reset = Button(
            self.fig.add_axes([0.870, 0.175, 0.10, 0.050]), "Reset")
        self.button_reset.on_clicked(self._on_reset)

        self.slider_speed = Slider(
            self.fig.add_axes([0.800, 0.075, 0.17, 0.026]), "speed x",
            0.25, 10.0, valinit=1.0)
        self.slider_speed.on_changed(self._on_speed)

        self.status_text = self.fig.text(0.755, 0.020, "", fontsize=9,
                                         family="monospace")

    # ------------------------------------------------------------------
    # widget callbacks
    # ------------------------------------------------------------------
    def _on_target_slider(self, value):
        self.sim.set_target_deg(value)
        self.textbox_target.set_val(f"{value:g}")

    def _on_target_text(self, text):
        try:
            value = float(text)
        except ValueError:
            return
        value = float(np.clip(value, -180.0, 180.0))
        self.sim.set_target_deg(value)
        self.slider_target.set_val(value)

    def _on_gain_slider(self, _value):
        self.sim.controller.retune(wn=self.slider_wn.val, zeta=self.slider_zeta.val)

    def _on_slew_slider(self, value):
        self.sim.config.controller.max_slew_rate = value

    def _on_torque_slider(self, value):
        self.sim.plant.tau_max = value * 1e-3
        self._draw_limit_lines()

    def _on_disturbance_slider(self, value):
        self.sim.plant.tau_dist = value * 1e-3

    def _on_speed(self, value):
        self.time_scale = value

    def _on_pause(self, _event):
        self.running = not self.running
        self.button_pause.label.set_text("Run" if not self.running else "Pause")

    def _on_reset(self, _event):
        self.sim.reset(keep_target=True)

    # ------------------------------------------------------------------
    # animation
    # ------------------------------------------------------------------
    def _on_frame(self, _frame):
        if self.running:
            self.sim.advance(self.FRAME_INTERVAL_MS * 1e-3 * self.time_scale)
        self._update_animation_axis()
        self._update_traces()
        self._update_status()
        return ()

    def _update_animation_axis(self):
        snap = self.sim.snapshot()

        theta = np.deg2rad(snap["theta_deg"])
        ref = np.deg2rad(snap["reference_deg"])
        target = np.deg2rad(snap["target_deg"])

        # platform body: a slender rectangle through the origin
        half_len, half_wid = 1.05, 0.16
        corners = np.array([[-half_len, -half_wid], [half_len, -half_wid],
                            [half_len, half_wid], [-half_len, half_wid]])
        rot = np.array([[np.cos(theta), -np.sin(theta)],
                        [np.sin(theta), np.cos(theta)]])
        self.platform_patch.set_xy(corners @ rot.T)
        self.platform_arrow.set_data([0, half_len * np.cos(theta)],
                                     [0, half_len * np.sin(theta)])

        self.target_line.set_data([0, 1.25 * np.cos(target)],
                                  [0, 1.25 * np.sin(target)])
        self.reference_line.set_data([0, 1.2 * np.cos(ref)],
                                     [0, 1.2 * np.sin(ref)])

        wheel_angle = snap["wheel_angle_rad"] % (2.0 * np.pi)
        for k, spoke in enumerate(self.wheel_spokes):
            a = wheel_angle + k * 2.0 * np.pi / 3.0
            spoke.set_data([0, 0.28 * np.cos(a)], [0, 0.28 * np.sin(a)])

        self.readout.set_text(
            f"t {snap['t']:6.1f} s   angle {snap['theta_deg']:7.2f} deg   "
            f"err {snap['error_deg']:+7.2f} deg\n"
            f"wheel {snap['wheel_rpm']:7.0f} rpm   torque {snap['tau_mNm']:+6.2f} mN m")

    def _update_traces(self):
        log = self.sim.telemetry()
        n = self.PLOT_DECIMATION
        t = log["t"][::n]
        if t.size < 2:
            return

        target_deg = np.rad2deg(self.sim.controller.target)
        theta_deg = np.rad2deg(log["theta"][::n])
        wheel_rpm = log["w_wheel"][::n] * RAD_S_TO_RPM
        torque_mNm = log["tau"][::n] * 1e3

        self.line_theta.set_data(t, theta_deg)
        self.line_theta_est.set_data(t, np.rad2deg(log["theta_est"][::n]))
        self.line_ref.set_data(t, np.rad2deg(log["reference"][::n]))
        self.line_target.set_data([t[0], t[-1]], [target_deg] * 2)
        self.line_wheel.set_data(t, wheel_rpm)
        self.line_torque.set_data(t, torque_mNm)

        t_end = max(t[-1], self.PLOT_WINDOW_S)
        self.ax_angle.set_xlim(t_end - self.PLOT_WINDOW_S, t_end)

        self._autoscale_y(self.ax_angle, [theta_deg, [target_deg]], pad=10)
        self._autoscale_y(self.ax_wheel, [wheel_rpm], pad=200)
        self._autoscale_y(self.ax_torque, [torque_mNm], pad=2)

    @staticmethod
    def _autoscale_y(ax, series_list, pad):
        values = np.concatenate([np.atleast_1d(np.asarray(s, dtype=float))
                                 for s in series_list])
        lo, hi = float(np.min(values)), float(np.max(values))
        if hi - lo < pad:
            mid = 0.5 * (lo + hi)
            lo, hi = mid - pad, mid + pad
        ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))

    def _update_status(self):
        snap = self.sim.snapshot()
        flags = []
        if snap["saturated"]:
            flags.append("TORQUE SAT")
        if snap["wheel_saturated"]:
            flags.append("WHEEL SAT")
        state = "running" if self.running else "PAUSED"
        self.status_text.set_text(f"{state}   {'  '.join(flags)}")
        self.status_text.set_color("red" if flags else "#333333")

    # ------------------------------------------------------------------
    def show(self):
        plt.show()


def launch(initial_target_deg: float = 90.0, simulator=None) -> LiveSimulationView:
    """Create and display the live view. Returns it so callers can poke at it."""
    view = LiveSimulationView(simulator=simulator,
                              initial_target_deg=initial_target_deg)
    view.show()
    return view
