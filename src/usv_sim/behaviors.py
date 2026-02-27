"""Obstacle behavior strategies.

Each behavior controls how an obstacle vessel's speed and turn-rate are
updated every simulation step.  Implement the :class:`Behavior` interface
to create custom obstacle logic.
"""

from __future__ import annotations

import abc
import math
from typing import Any

from usv_sim.models import Vessel


class Behavior(abc.ABC):
    """Abstract base class for obstacle-vessel behaviors.

    Subclass and override :meth:`update` to implement custom logic.
    """

    @abc.abstractmethod
    def update(self, vessel: Vessel, t: float, dt: float) -> None:
        """Mutate *vessel* in-place for the current time-step.

        Args:
            vessel: The vessel whose speed / turn_rate / pose to update.
            t: Current simulation time in seconds.
            dt: Simulation time-step in seconds.
        """


class ConstantVelocityBehavior(Behavior):
    """Move in a straight line at constant speed and heading.

    The vessel's ``speed`` and ``yaw`` are set once on the first call and
    never changed.
    """

    def __init__(self, speed: float, heading: float) -> None:
        self.speed = speed
        self.heading = heading
        self._initialized = False

    def update(self, vessel: Vessel, t: float, dt: float) -> None:
        if not self._initialized:
            vessel.speed = self.speed
            vessel.pose.yaw = self.heading
            self._initialized = True
        vessel.step_kinematics(dt)


class WaypointBehavior(Behavior):
    """Steer toward successive waypoints using a simple pursuit algorithm.

    Parameters:
        waypoints: Sequence of ``(x, y)`` target positions.
        speed: Desired forward speed in m/s.
        acceptance_radius: Distance within which a waypoint is considered
            reached (metres). Defaults to 5.0.
    """

    def __init__(
        self,
        waypoints: list[tuple[float, float]],
        speed: float,
        acceptance_radius: float = 5.0,
    ) -> None:
        self.waypoints = list(waypoints)
        self.speed = speed
        self.acceptance_radius = acceptance_radius
        self._wp_index = 0

    @property
    def finished(self) -> bool:
        """True when the last waypoint has been reached."""
        return self._wp_index >= len(self.waypoints)

    def update(self, vessel: Vessel, t: float, dt: float) -> None:
        if self.finished:
            vessel.speed = 0.0
            vessel.turn_rate = 0.0
            return

        tx, ty = self.waypoints[self._wp_index]
        dx = tx - vessel.pose.x
        dy = ty - vessel.pose.y
        dist = math.hypot(dx, dy)

        if dist < self.acceptance_radius:
            self._wp_index += 1
            if self.finished:
                vessel.speed = 0.0
                vessel.turn_rate = 0.0
                return
            tx, ty = self.waypoints[self._wp_index]
            dx = tx - vessel.pose.x
            dy = ty - vessel.pose.y
            dist = math.hypot(dx, dy)

        desired_yaw = math.atan2(dy, dx)
        yaw_error = _wrap_angle(desired_yaw - vessel.pose.yaw)

        # Proportional steering
        max_turn = 1.0  # rad/s
        vessel.turn_rate = max(-max_turn, min(max_turn, 2.0 * yaw_error))
        vessel.speed = self.speed
        vessel.step_kinematics(dt)


class ScriptedBehavior(Behavior):
    """Follow a time-indexed position script.

    Parameters:
        keyframes: Sequence of ``(t, x, y, yaw)`` tuples sorted by *t*.
            Between keyframes the vessel pose is linearly interpolated.
    """

    def __init__(self, keyframes: list[tuple[float, float, float, float]]) -> None:
        if len(keyframes) < 2:
            raise ValueError("ScriptedBehavior requires at least 2 keyframes")
        self.keyframes = sorted(keyframes, key=lambda k: k[0])

    def update(self, vessel: Vessel, t: float, dt: float) -> None:
        # Clamp to keyframe range
        if t <= self.keyframes[0][0]:
            _, x, y, yaw = self.keyframes[0]
        elif t >= self.keyframes[-1][0]:
            _, x, y, yaw = self.keyframes[-1]
        else:
            # Find bracketing keyframes
            for i in range(len(self.keyframes) - 1):
                t0, x0, y0, yaw0 = self.keyframes[i]
                t1, x1, y1, yaw1 = self.keyframes[i + 1]
                if t0 <= t <= t1:
                    alpha = (t - t0) / (t1 - t0) if t1 != t0 else 0.0
                    x = x0 + alpha * (x1 - x0)
                    y = y0 + alpha * (y1 - y0)
                    yaw = yaw0 + alpha * _wrap_angle(yaw1 - yaw0)
                    break
            else:
                _, x, y, yaw = self.keyframes[-1]

        vessel.pose.x = x
        vessel.pose.y = y
        vessel.pose.yaw = yaw
        vessel.speed = 0.0
        vessel.turn_rate = 0.0


def _wrap_angle(a: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def create_behavior(spec: dict[str, Any]) -> Behavior:
    """Factory: create a :class:`Behavior` from a config dictionary.

    Supported ``type`` values: ``"constant_velocity"``, ``"waypoint"``,
    ``"scripted"``.
    """
    btype = spec["type"]
    if btype == "constant_velocity":
        return ConstantVelocityBehavior(
            speed=float(spec["speed"]),
            heading=float(spec.get("heading", 0.0)),
        )
    elif btype == "waypoint":
        wps = [tuple(wp) for wp in spec["waypoints"]]
        return WaypointBehavior(
            waypoints=wps,
            speed=float(spec["speed"]),
            acceptance_radius=float(spec.get("acceptance_radius", 5.0)),
        )
    elif btype == "scripted":
        kfs = [tuple(kf) for kf in spec["keyframes"]]
        return ScriptedBehavior(keyframes=kfs)
    else:
        raise ValueError(f"Unknown behavior type: {btype!r}")
