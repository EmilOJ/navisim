"""Path-planner interface and built-in implementations.

A *path planner* provides a sequence of waypoints for the ego vessel.
The simulator calls :meth:`PathPlanner.get_path` once per step so the
planner may update the path online.
"""

from __future__ import annotations

import abc
import math

from usv_sim.models import Vessel


class PathPlanner(abc.ABC):
    """Interface that navigation algorithms should implement.

    Subclass and override :meth:`get_path` to supply waypoints.
    """

    @abc.abstractmethod
    def get_path(
        self,
        ego: Vessel,
        t: float,
        dt: float,
    ) -> list[tuple[float, float]]:
        """Return the current desired path as a list of ``(x, y)`` waypoints.

        The list may be modified between calls.  The simulator's ego path
        tracker will steer toward these waypoints in order.

        Args:
            ego: The ego vessel (read its pose, speed, etc.).
            t: Current simulation time.
            dt: Simulation time-step.

        Returns:
            Ordered list of ``(x, y)`` waypoints.
        """


class StaticPathPlanner(PathPlanner):
    """Return a fixed list of waypoints every step.

    This is the simplest planner – it just returns the waypoints defined in
    the scenario file.
    """

    def __init__(self, waypoints: list[tuple[float, float]]) -> None:
        self.waypoints = list(waypoints)

    def get_path(
        self,
        ego: Vessel,
        t: float,
        dt: float,
    ) -> list[tuple[float, float]]:
        return self.waypoints


class EgoPathTracker:
    """Steer the ego vessel along a waypoint path (pure-pursuit style).

    The tracker advances through waypoints when the vessel is within
    ``acceptance_radius`` of the current target.  Steering is computed as a
    proportional yaw-rate command.

    Parameters:
        waypoints: Initial waypoint list.
        speed: Desired forward speed.
        acceptance_radius: Distance to consider a waypoint reached.
        lookahead: Lookahead distance for pure-pursuit (metres).
    """

    def __init__(
        self,
        waypoints: list[tuple[float, float]],
        speed: float,
        acceptance_radius: float = 5.0,
        lookahead: float = 15.0,
    ) -> None:
        self.waypoints = list(waypoints)
        self.speed = speed
        self.acceptance_radius = acceptance_radius
        self.lookahead = lookahead
        self._wp_index = 0

    @property
    def finished(self) -> bool:
        """True when the ego has passed the last waypoint."""
        return self._wp_index >= len(self.waypoints)

    @property
    def current_target(self) -> tuple[float, float] | None:
        """Current target waypoint, or ``None`` if finished."""
        if self.finished:
            return None
        return self.waypoints[self._wp_index]

    def set_waypoints(self, waypoints: list[tuple[float, float]]) -> None:
        """Replace the waypoint list (used when the planner updates the path)."""
        self.waypoints = list(waypoints)
        # Keep index valid
        if self._wp_index >= len(self.waypoints):
            self._wp_index = max(0, len(self.waypoints) - 1)

    def update(self, vessel: Vessel, dt: float) -> None:
        """Advance the ego vessel one step along the path."""
        if self.finished:
            vessel.speed = 0.0
            vessel.turn_rate = 0.0
            return

        # Advance waypoint index while within acceptance radius
        while self._wp_index < len(self.waypoints):
            tx, ty = self.waypoints[self._wp_index]
            dist = math.hypot(tx - vessel.pose.x, ty - vessel.pose.y)
            if dist < self.acceptance_radius:
                self._wp_index += 1
            else:
                break

        if self.finished:
            vessel.speed = 0.0
            vessel.turn_rate = 0.0
            return

        # Pure-pursuit lookahead point
        lx, ly = self._lookahead_point(vessel)
        dx = lx - vessel.pose.x
        dy = ly - vessel.pose.y
        desired_yaw = math.atan2(dy, dx)
        yaw_error = _wrap_angle(desired_yaw - vessel.pose.yaw)

        max_turn = 1.0  # rad/s
        vessel.turn_rate = max(-max_turn, min(max_turn, 2.0 * yaw_error))
        vessel.speed = self.speed
        vessel.step_kinematics(dt)

    def _lookahead_point(self, vessel: Vessel) -> tuple[float, float]:
        """Compute a lookahead point along the remaining path."""
        # Walk along segments from current wp until lookahead distance is covered
        remaining = self.lookahead
        px, py = vessel.pose.x, vessel.pose.y

        for i in range(self._wp_index, len(self.waypoints)):
            wx, wy = self.waypoints[i]
            seg_len = math.hypot(wx - px, wy - py)
            if seg_len >= remaining:
                ratio = remaining / seg_len if seg_len > 0 else 0.0
                return (px + ratio * (wx - px), py + ratio * (wy - py))
            remaining -= seg_len
            px, py = wx, wy

        # If path is shorter than lookahead, return last waypoint
        return self.waypoints[-1]


def _wrap_angle(a: float) -> float:
    """Wrap angle to ``[-pi, pi]``."""
    return (a + math.pi) % (2 * math.pi) - math.pi
