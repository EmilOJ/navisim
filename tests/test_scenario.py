"""Tests for scenario loading."""

from __future__ import annotations

from pathlib import Path

from usv_sim.scenario import (
    build_behaviors,
    build_ego_tracker,
    build_path_planner,
    build_world,
    load_scenario,
)

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


class TestScenarioLoading:
    def test_load_scenario_a(self) -> None:
        scenario = load_scenario(EXAMPLES_DIR / "scenario_a.yaml")
        assert "ego" in scenario
        assert "obstacles" in scenario

    def test_build_world_scenario_a(self) -> None:
        scenario = load_scenario(EXAMPLES_DIR / "scenario_a.yaml")
        world = build_world(scenario)
        assert world.ego.vessel_id == "ego"
        assert len(world.obstacles) == 2

    def test_build_ego_tracker(self) -> None:
        scenario = load_scenario(EXAMPLES_DIR / "scenario_a.yaml")
        tracker = build_ego_tracker(scenario)
        assert len(tracker.waypoints) == 8

    def test_build_path_planner(self) -> None:
        scenario = load_scenario(EXAMPLES_DIR / "scenario_a.yaml")
        planner = build_path_planner(scenario)
        from usv_sim.path_planner import StaticPathPlanner

        assert isinstance(planner, StaticPathPlanner)

    def test_build_behaviors(self) -> None:
        scenario = load_scenario(EXAMPLES_DIR / "scenario_a.yaml")
        behaviors = build_behaviors(scenario)
        assert "obs_1" in behaviors
        assert "obs_2" in behaviors

    def test_load_scenario_b(self) -> None:
        scenario = load_scenario(EXAMPLES_DIR / "scenario_b.yaml")
        world = build_world(scenario)
        assert len(world.obstacles) == 1
