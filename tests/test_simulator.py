"""Tests for the simulation loop and determinism."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

from usv_sim.behaviors import ConstantVelocityBehavior
from usv_sim.models import Pose, Vessel, World
from usv_sim.path_planner import EgoPathTracker, StaticPathPlanner
from usv_sim.simulator import SimulationConfig, Simulator


def _make_sim(
    dt: float = 0.1,
    duration: float = 5.0,
) -> Simulator:
    """Helper to create a simple simulator instance."""
    ego = Vessel("ego", Pose(0, 0, 0), radius=5.0, max_speed=4.0)
    obs = Vessel("obs", Pose(50, 30, -1.57), radius=5.0)

    world = World(ego=ego, obstacles=[obs])
    waypoints = [(30, 0), (60, 0), (90, 0)]
    tracker = EgoPathTracker(waypoints, speed=4.0, acceptance_radius=5.0)
    planner = StaticPathPlanner(waypoints)
    behaviors = {"obs": ConstantVelocityBehavior(speed=3.0, heading=-1.57)}

    config = SimulationConfig(dt=dt, duration=duration, seed=42)
    return Simulator(config, world, tracker, planner, behaviors)


class TestDeterministicStepping:
    def test_two_runs_produce_identical_results(self) -> None:
        """Running the same config twice should yield bit-identical poses."""
        records_a = list(_make_sim().run())
        records_b = list(_make_sim().run())

        assert len(records_a) == len(records_b)
        for ra, rb in zip(records_a, records_b, strict=True):
            assert ra.ego_x == rb.ego_x
            assert ra.ego_y == rb.ego_y
            assert ra.ego_yaw == rb.ego_yaw

    def test_step_count(self) -> None:
        sim = _make_sim(dt=0.1, duration=1.0)
        records = list(sim.run())
        assert len(records) == 10


class TestCollisionDetection:
    def test_collision_triggers(self) -> None:
        """Ego and obstacle on collision course should produce events."""
        ego = Vessel("ego", Pose(0, 0, 0), radius=5.0, max_speed=5.0)
        obs = Vessel("obs", Pose(30, 0, math.pi), radius=5.0)
        world = World(ego=ego, obstacles=[obs])

        # They head toward each other
        waypoints = [(50, 0)]
        tracker = EgoPathTracker(waypoints, speed=5.0, acceptance_radius=3.0)
        planner = StaticPathPlanner(waypoints)
        behaviors = {"obs": ConstantVelocityBehavior(speed=5.0, heading=math.pi)}

        config = SimulationConfig(dt=0.1, duration=10.0)
        sim = Simulator(config, world, tracker, planner, behaviors)
        list(sim.run())

        assert len(world.collision_events) > 0


class TestOutputWriting:
    def test_csv_output(self) -> None:
        sim = _make_sim(duration=1.0)
        list(sim.run())

        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as f:
            path = Path(f.name)
        sim.write_csv(path)

        text = path.read_text()
        lines = text.strip().split("\n")
        assert len(lines) == 11  # header + 10 rows
        assert "ego_x" in lines[0]
        path.unlink()

    def test_json_output(self) -> None:
        import json

        sim = _make_sim(duration=1.0)
        list(sim.run())

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = Path(f.name)
        sim.write_json(path)

        data = json.loads(path.read_text())
        assert len(data) == 10
        assert "ego" in data[0]
        path.unlink()
