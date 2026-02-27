"""Tests for the path planner and ego path tracker."""

from __future__ import annotations

from usv_sim.models import Pose, Vessel
from usv_sim.path_planner import EgoPathTracker, StaticPathPlanner


class TestStaticPathPlanner:
    def test_returns_same_waypoints(self) -> None:
        wps = [(0, 0), (10, 10)]
        planner = StaticPathPlanner(wps)
        ego = Vessel("ego")
        result = planner.get_path(ego, 0, 0.1)
        assert result == wps


class TestEgoPathTracker:
    def test_reaches_final_waypoint(self) -> None:
        """Ego should reach the final waypoint within tolerance."""
        ego = Vessel("ego", Pose(0, 0, 0), max_speed=5.0)
        tracker = EgoPathTracker(
            waypoints=[(50, 0), (100, 0)],
            speed=5.0,
            acceptance_radius=5.0,
            lookahead=15.0,
        )
        for _ in range(500):
            tracker.update(ego, dt=0.1)

        assert tracker.finished
        assert abs(ego.pose.x - 100) < 8.0

    def test_finished_when_close(self) -> None:
        ego = Vessel("ego", Pose(99, 0, 0))
        tracker = EgoPathTracker([(100, 0)], speed=5.0, acceptance_radius=5.0)
        tracker.update(ego, 0.1)
        assert tracker.finished

    def test_set_waypoints(self) -> None:
        tracker = EgoPathTracker([(10, 0)], speed=5.0)
        tracker.set_waypoints([(20, 0), (30, 0)])
        assert len(tracker.waypoints) == 2
