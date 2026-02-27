"""Main simulation loop."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from usv_sim.behaviors import Behavior
from usv_sim.models import World
from usv_sim.path_planner import EgoPathTracker, PathPlanner


@dataclass
class SimulationConfig:
    """Parameters controlling a simulation run.

    Attributes:
        dt: Fixed time-step in seconds.
        duration: Total simulation duration in seconds.
        seed: Random seed (reserved for future stochastic extensions).
        realtime: If ``True``, pace the loop to wall-clock time.
    """

    dt: float = 0.1
    duration: float = 60.0
    seed: int = 42
    realtime: bool = False


@dataclass
class StepRecord:
    """Snapshot of the world at one time-step, used for logging."""

    time: float
    ego_x: float
    ego_y: float
    ego_yaw: float
    ego_speed: float
    obstacles: list[dict[str, float]]
    collision_events: list[dict[str, Any]]


class Simulator:
    """Deterministic fixed-timestep simulation driver.

    Usage::

        sim = Simulator(config, world, ego_tracker, planner, behaviors)
        for record in sim.run():
            ...  # render / log

    Args:
        config: Simulation parameters.
        world: The world model containing ego and obstacles.
        ego_tracker: Path tracker for the ego vessel.
        planner: Path planner providing waypoints.
        behaviors: Mapping ``vessel_id → Behavior`` for each obstacle.
    """

    def __init__(
        self,
        config: SimulationConfig,
        world: World,
        ego_tracker: EgoPathTracker,
        planner: PathPlanner,
        behaviors: dict[str, Behavior],
    ) -> None:
        self.config = config
        self.world = world
        self.ego_tracker = ego_tracker
        self.planner = planner
        self.behaviors = behaviors
        self.time: float = 0.0
        self.trajectory: list[tuple[float, float]] = []
        self._records: list[StepRecord] = []

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #

    def step(self) -> StepRecord:
        """Advance the simulation by one time-step and return a record."""
        dt = self.config.dt

        # 1) Let planner provide / update path
        path = self.planner.get_path(self.world.ego, self.time, dt)
        self.ego_tracker.set_waypoints(path)

        # 2) Update ego
        self.ego_tracker.update(self.world.ego, dt)
        self.trajectory.append((self.world.ego.pose.x, self.world.ego.pose.y))

        # 3) Update obstacles
        for obs in self.world.obstacles:
            beh = self.behaviors.get(obs.vessel_id)
            if beh is not None:
                beh.update(obs, self.time, dt)

        # 4) Collision check
        new_collisions = self.world.check_collisions(self.time)

        # 5) Build record
        record = StepRecord(
            time=round(self.time, 6),
            ego_x=self.world.ego.pose.x,
            ego_y=self.world.ego.pose.y,
            ego_yaw=self.world.ego.pose.yaw,
            ego_speed=self.world.ego.speed,
            obstacles=[
                {
                    "id": obs.vessel_id,
                    "x": obs.pose.x,
                    "y": obs.pose.y,
                    "yaw": obs.pose.yaw,
                    "speed": obs.speed,
                }
                for obs in self.world.obstacles
            ],
            collision_events=[
                {
                    "vessel_a": c.vessel_a,
                    "vessel_b": c.vessel_b,
                    "distance": c.distance,
                }
                for c in new_collisions
            ],
        )
        self._records.append(record)

        self.time += dt
        return record

    def run(self):
        """Generator that yields a :class:`StepRecord` each step until done."""
        num_steps = int(self.config.duration / self.config.dt)
        for _ in range(num_steps):
            yield self.step()

    # ------------------------------------------------------------------ #
    # output helpers
    # ------------------------------------------------------------------ #

    def write_csv(self, path: str | Path) -> None:
        """Write all accumulated records to a CSV file.

        Columns: time, ego_x, ego_y, ego_yaw, ego_speed, then for each
        obstacle ``<id>_x``, ``<id>_y``, ``<id>_yaw``, ``<id>_speed``,
        plus a ``collision_events`` column (JSON array string).
        """
        if not self._records:
            return

        obs_ids = [o["id"] for o in self._records[0].obstacles]
        fieldnames = ["time", "ego_x", "ego_y", "ego_yaw", "ego_speed"]
        for oid in obs_ids:
            fieldnames.extend([f"{oid}_x", f"{oid}_y", f"{oid}_yaw", f"{oid}_speed"])
        fieldnames.append("collision_events")

        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rec in self._records:
                row: dict[str, Any] = {
                    "time": rec.time,
                    "ego_x": rec.ego_x,
                    "ego_y": rec.ego_y,
                    "ego_yaw": rec.ego_yaw,
                    "ego_speed": rec.ego_speed,
                }
                for obs in rec.obstacles:
                    oid = obs["id"]
                    row[f"{oid}_x"] = obs["x"]
                    row[f"{oid}_y"] = obs["y"]
                    row[f"{oid}_yaw"] = obs["yaw"]
                    row[f"{oid}_speed"] = obs["speed"]
                row["collision_events"] = (
                    json.dumps(rec.collision_events) if rec.collision_events else ""
                )
                writer.writerow(row)

    def write_json(self, path: str | Path) -> None:
        """Write all accumulated records as a JSON array to *path*."""
        data = []
        for rec in self._records:
            data.append(
                {
                    "time": rec.time,
                    "ego": {
                        "x": rec.ego_x,
                        "y": rec.ego_y,
                        "yaw": rec.ego_yaw,
                        "speed": rec.ego_speed,
                    },
                    "obstacles": rec.obstacles,
                    "collision_events": rec.collision_events,
                }
            )
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
