"""Live visualisation using matplotlib animation.

The renderer is decoupled from the simulation stepping – it receives a
:class:`Simulator` and drives the time-loop itself via
:class:`matplotlib.animation.FuncAnimation`.
"""

from __future__ import annotations

import abc
import math
from typing import Any

import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from usv_sim.models import Vessel
from usv_sim.simulator import Simulator


class Renderer(abc.ABC):
    """Abstract renderer interface.

    Implement :meth:`run` to provide an alternative visualisation backend
    (e.g. pygame).
    """

    @abc.abstractmethod
    def run(self, simulator: Simulator) -> None:
        """Run the simulation with live visualisation."""


class MatplotlibRenderer(Renderer):
    """Render the simulation using matplotlib animation.

    The renderer creates a figure, sets up the artists, and drives the
    simulation forward inside the animation callback.
    """

    def __init__(self, interval_ms: int = 50, trail_length: int = 500) -> None:
        self.interval_ms = interval_ms
        self.trail_length = trail_length

    def run(self, simulator: Simulator) -> None:
        """Open a matplotlib window and animate the simulation."""
        self._sim = simulator
        world = simulator.world

        # ---- figure setup ------------------------------------------------- #
        self._fig, self._ax = plt.subplots(figsize=(10, 8))
        ax = self._ax
        ax.set_aspect("equal")
        ax.set_xlabel("East (m)")
        ax.set_ylabel("North (m)")
        ax.set_title("USV Simulator")
        ax.grid(True, alpha=0.3)

        # Determine axis limits from waypoints + obstacle positions
        all_x: list[float] = [world.ego.pose.x]
        all_y: list[float] = [world.ego.pose.y]
        for wp in simulator.ego_tracker.waypoints:
            all_x.append(wp[0])
            all_y.append(wp[1])
        for obs in world.obstacles:
            all_x.append(obs.pose.x)
            all_y.append(obs.pose.y)

        margin = 80
        if world.bounds:
            ax.set_xlim(world.bounds[0] - margin, world.bounds[1] + margin)
            ax.set_ylim(world.bounds[2] - margin, world.bounds[3] + margin)
        else:
            ax.set_xlim(min(all_x) - margin, max(all_x) + margin)
            ax.set_ylim(min(all_y) - margin, max(all_y) + margin)

        # ---- planned path ------------------------------------------------- #
        path_x = [wp[0] for wp in simulator.ego_tracker.waypoints]
        path_y = [wp[1] for wp in simulator.ego_tracker.waypoints]
        ax.plot(path_x, path_y, "b--", alpha=0.4, linewidth=1.5, label="Planned path")

        # ---- artists ------------------------------------------------------ #
        # Ego breadcrumb trail
        (self._trail_line,) = ax.plot([], [], "b-", alpha=0.3, linewidth=1)

        # Ego vessel triangle
        self._ego_patch = _make_vessel_patch(world.ego, color="dodgerblue")
        ax.add_patch(self._ego_patch)

        # Obstacle patches
        self._obs_patches: list[patches.Polygon] = []
        self._obs_labels: list[plt.Text] = []
        colors = ["red", "orange", "green", "purple", "brown", "magenta"]
        for i, obs in enumerate(world.obstacles):
            c = colors[i % len(colors)]
            p = _make_vessel_patch(obs, color=c)
            ax.add_patch(p)
            self._obs_patches.append(p)
            lbl = ax.text(
                obs.pose.x,
                obs.pose.y + obs.radius + 3,
                obs.vessel_id,
                ha="center",
                va="bottom",
                fontsize=8,
                color=c,
                fontweight="bold",
            )
            self._obs_labels.append(lbl)

        # HUD text
        self._hud = ax.text(
            0.02,
            0.98,
            "",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
        )

        # Collision warning text
        self._collision_text = ax.text(
            0.5,
            0.02,
            "",
            transform=ax.transAxes,
            va="bottom",
            ha="center",
            fontsize=11,
            color="red",
            fontweight="bold",
        )

        ax.legend(loc="upper right", fontsize=8)

        # ---- animation ---------------------------------------------------- #
        num_steps = int(simulator.config.duration / simulator.config.dt)
        self._anim = FuncAnimation(
            self._fig,
            self._update_frame,
            frames=num_steps,
            interval=self.interval_ms,
            repeat=False,
            blit=False,
        )
        plt.show()

    # ------------------------------------------------------------------ #

    def _update_frame(self, frame: int) -> list[Any]:
        """Advance simulation by one step and update artists."""
        sim = self._sim
        record = sim.step()

        # Ego patch
        _update_vessel_patch(self._ego_patch, sim.world.ego)

        # Trail
        trail = sim.trajectory[-self.trail_length :]
        if trail:
            self._trail_line.set_data([p[0] for p in trail], [p[1] for p in trail])

        # Obstacles
        for i, obs in enumerate(sim.world.obstacles):
            _update_vessel_patch(self._obs_patches[i], obs)
            self._obs_labels[i].set_position((obs.pose.x, obs.pose.y + obs.radius + 3))

        # HUD
        self._hud.set_text(
            f"t = {record.time:7.1f} s\n"
            f"speed = {record.ego_speed:5.2f} m/s\n"
            f"collisions = {len(sim.world.collision_events)}"
        )

        # Collision flash
        if record.collision_events:
            names = ", ".join(f"{c['vessel_a']}↔{c['vessel_b']}" for c in record.collision_events)
            self._collision_text.set_text(f"⚠ COLLISION: {names}")
        else:
            self._collision_text.set_text("")

        return []


# ------------------------------------------------------------------ #
# helper functions
# ------------------------------------------------------------------ #

_VESSEL_SCALE = 6.0  # half-length of the triangle in metres


def _triangle_verts(vessel: Vessel) -> list[tuple[float, float]]:
    """Return three vertices of an isoceles triangle centred on the vessel."""
    s = max(_VESSEL_SCALE, vessel.radius)
    yaw = vessel.pose.yaw
    cx, cy = vessel.pose.x, vessel.pose.y
    # tip, left, right
    tip = (cx + s * math.cos(yaw), cy + s * math.sin(yaw))
    left = (
        cx + s * 0.5 * math.cos(yaw + 2.5),
        cy + s * 0.5 * math.sin(yaw + 2.5),
    )
    right = (
        cx + s * 0.5 * math.cos(yaw - 2.5),
        cy + s * 0.5 * math.sin(yaw - 2.5),
    )
    return [tip, left, right]


def _make_vessel_patch(vessel: Vessel, color: str = "blue") -> patches.Polygon:
    """Create a triangle Polygon patch for a vessel."""
    verts = _triangle_verts(vessel)
    return patches.Polygon(verts, closed=True, fc=color, ec="black", lw=1, alpha=0.8)


def _update_vessel_patch(patch: patches.Polygon, vessel: Vessel) -> None:
    """Move an existing patch to the vessel's current pose."""
    verts = _triangle_verts(vessel)
    patch.set_xy(verts)
