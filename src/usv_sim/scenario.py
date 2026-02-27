"""Scenario loader – parse YAML scenario files into simulation objects."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import yaml

from usv_sim.behaviors import Behavior, create_behavior
from usv_sim.models import Pose, Vessel, World
from usv_sim.path_planner import EgoPathTracker, PathPlanner, StaticPathPlanner


def load_scenario(path: str | Path) -> dict[str, Any]:
    """Load and return the raw scenario dictionary from a YAML file.

    Args:
        path: Filesystem path to the YAML scenario file.

    Returns:
        Parsed dictionary with keys ``global``, ``ego``, ``obstacles``.
    """
    with open(path) as f:
        return yaml.safe_load(f)


def build_world(scenario: dict[str, Any]) -> World:
    """Construct a :class:`World` from a parsed scenario dictionary.

    Returns:
        Fully configured ``World`` with ego and obstacle vessels.
    """
    ego_cfg = scenario["ego"]
    ego_pose = Pose(
        x=float(ego_cfg["pose"]["x"]),
        y=float(ego_cfg["pose"]["y"]),
        yaw=float(ego_cfg["pose"].get("yaw", 0.0)),
    )
    ego = Vessel(
        vessel_id="ego",
        pose=ego_pose,
        radius=float(ego_cfg.get("radius", 5.0)),
        max_speed=float(ego_cfg.get("max_speed", 5.0)),
    )

    obstacles: list[Vessel] = []
    for obs_cfg in scenario.get("obstacles", []):
        pose = Pose(
            x=float(obs_cfg["pose"]["x"]),
            y=float(obs_cfg["pose"]["y"]),
            yaw=float(obs_cfg["pose"].get("yaw", 0.0)),
        )
        v = Vessel(
            vessel_id=str(obs_cfg["id"]),
            pose=pose,
            radius=float(obs_cfg.get("radius", 5.0)),
            max_speed=float(obs_cfg.get("max_speed", 5.0)),
        )
        obstacles.append(v)

    bounds = None
    global_cfg = scenario.get("global", {})
    if "bounds" in global_cfg:
        b = global_cfg["bounds"]
        bounds = (float(b["x_min"]), float(b["x_max"]), float(b["y_min"]), float(b["y_max"]))

    return World(ego=ego, obstacles=obstacles, bounds=bounds)


def build_ego_tracker(scenario: dict[str, Any]) -> EgoPathTracker:
    """Create the ego path tracker from the scenario config."""
    ego_cfg = scenario["ego"]
    waypoints = [tuple(wp) for wp in ego_cfg["path"]["waypoints"]]
    speed = float(ego_cfg.get("max_speed", 5.0))
    acceptance = float(ego_cfg["path"].get("acceptance_radius", 5.0))
    lookahead = float(ego_cfg["path"].get("lookahead", 15.0))
    return EgoPathTracker(
        waypoints=waypoints,
        speed=speed,
        acceptance_radius=acceptance,
        lookahead=lookahead,
    )


def build_path_planner(scenario: dict[str, Any]) -> PathPlanner:
    """Create the path planner for the ego vessel.

    If the scenario specifies a ``planner_plugin``, import and instantiate it.
    Otherwise fall back to :class:`StaticPathPlanner` using the waypoints in
    the scenario file.
    """
    ego_cfg = scenario["ego"]
    if "planner_plugin" in ego_cfg:
        plugin_cfg = ego_cfg["planner_plugin"]
        module_name = plugin_cfg["module"]
        class_name = plugin_cfg["class"]
        kwargs = plugin_cfg.get("params", {})
        mod = importlib.import_module(module_name)
        cls = getattr(mod, class_name)
        return cls(**kwargs)

    waypoints = [tuple(wp) for wp in ego_cfg["path"]["waypoints"]]
    return StaticPathPlanner(waypoints)


def build_behaviors(scenario: dict[str, Any]) -> dict[str, Behavior]:
    """Create a mapping of ``vessel_id → Behavior`` for all obstacles."""
    behaviors: dict[str, Behavior] = {}
    for obs_cfg in scenario.get("obstacles", []):
        vid = str(obs_cfg["id"])
        behaviors[vid] = create_behavior(obs_cfg["behavior"])
    return behaviors
