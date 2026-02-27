"""Tests for behaviors."""

from __future__ import annotations

from usv_sim.behaviors import (
    ConstantVelocityBehavior,
    ScriptedBehavior,
    WaypointBehavior,
    create_behavior,
)
from usv_sim.models import Pose, Vessel


class TestConstantVelocityBehavior:
    def test_moves_straight(self) -> None:
        v = Vessel("v", Pose(0, 0, 0))
        beh = ConstantVelocityBehavior(speed=5.0, heading=0.0)
        for _ in range(10):
            beh.update(v, t=0, dt=0.1)
        assert v.pose.x > 4.0  # should have moved ~5 m
        assert abs(v.pose.y) < 1e-6


class TestWaypointBehavior:
    def test_reaches_waypoint(self) -> None:
        """Vessel should eventually reach the final waypoint."""
        v = Vessel("v", Pose(0, 0, 0))
        wps = [(50, 0), (100, 0)]
        beh = WaypointBehavior(wps, speed=5.0, acceptance_radius=5.0)
        for i in range(500):
            beh.update(v, t=i * 0.1, dt=0.1)
        # Should be near (100, 0)
        assert abs(v.pose.x - 100) < 6.0
        assert beh.finished

    def test_finished_property(self) -> None:
        v = Vessel("v", Pose(100, 0, 0))
        beh = WaypointBehavior([(100, 0)], speed=5.0, acceptance_radius=10.0)
        beh.update(v, 0, 0.1)
        assert beh.finished


class TestScriptedBehavior:
    def test_interpolation(self) -> None:
        kf = [(0, 0, 0, 0), (10, 100, 0, 0)]
        beh = ScriptedBehavior(keyframes=kf)
        v = Vessel("v", Pose(0, 0, 0))
        beh.update(v, t=5.0, dt=0.1)
        assert abs(v.pose.x - 50.0) < 1e-6

    def test_clamp_before_first(self) -> None:
        kf = [(5, 10, 20, 0), (10, 50, 20, 0)]
        beh = ScriptedBehavior(keyframes=kf)
        v = Vessel("v")
        beh.update(v, t=0, dt=0.1)
        assert abs(v.pose.x - 10.0) < 1e-6


class TestCreateBehavior:
    def test_constant_velocity(self) -> None:
        beh = create_behavior({"type": "constant_velocity", "speed": 3.0, "heading": 1.0})
        assert isinstance(beh, ConstantVelocityBehavior)

    def test_waypoint(self) -> None:
        beh = create_behavior(
            {
                "type": "waypoint",
                "speed": 2.0,
                "waypoints": [[0, 0], [10, 10]],
            }
        )
        assert isinstance(beh, WaypointBehavior)

    def test_scripted(self) -> None:
        beh = create_behavior(
            {
                "type": "scripted",
                "keyframes": [[0, 0, 0, 0], [10, 10, 0, 0]],
            }
        )
        assert isinstance(beh, ScriptedBehavior)
