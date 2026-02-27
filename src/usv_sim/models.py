"""Core data models: Vessel and World."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Pose:
    """2-D pose in a North-East coordinate frame.

    Attributes:
        x: Position along the East axis (metres).
        y: Position along the North axis (metres).
        yaw: Heading angle in radians, measured counter-clockwise from East.
    """

    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0

    def distance_to(self, other: Pose) -> float:
        """Euclidean distance to another pose."""
        return math.hypot(self.x - other.x, self.y - other.y)

    def copy(self) -> Pose:
        """Return a shallow copy."""
        return Pose(self.x, self.y, self.yaw)


@dataclass
class Vessel:
    """A surface vessel with circular collision footprint.

    Attributes:
        vessel_id: Unique string identifier.
        pose: Current 2-D pose.
        speed: Forward speed in m/s.
        turn_rate: Yaw rate in rad/s (positive = counter-clockwise).
        radius: Collision-checking radius in metres.
        max_speed: Maximum allowable forward speed in m/s.
    """

    vessel_id: str
    pose: Pose = field(default_factory=Pose)
    speed: float = 0.0
    turn_rate: float = 0.0
    radius: float = 5.0
    max_speed: float = 5.0

    def step_kinematics(self, dt: float) -> None:
        """Advance the vessel by *dt* seconds using simple unicycle kinematics.

        Updates yaw first, then translates along the new heading.
        """
        self.pose.yaw += self.turn_rate * dt
        self.pose.x += self.speed * math.cos(self.pose.yaw) * dt
        self.pose.y += self.speed * math.sin(self.pose.yaw) * dt


@dataclass
class CollisionEvent:
    """Record of a collision between two vessels at a given simulation time.

    Attributes:
        time: Simulation time (seconds) when the collision was detected.
        vessel_a: ID of the first vessel.
        vessel_b: ID of the second vessel.
        distance: Distance between vessel centres at the moment of detection.
    """

    time: float
    vessel_a: str
    vessel_b: str
    distance: float


@dataclass
class World:
    """Container for the simulated world.

    Attributes:
        ego: The ego (own-ship) vessel.
        obstacles: List of obstacle / target vessels.
        bounds: Optional ``(x_min, x_max, y_min, y_max)`` world bounds.
        collision_events: Accumulated collision events.
    """

    ego: Vessel
    obstacles: list[Vessel] = field(default_factory=list)
    bounds: tuple[float, float, float, float] | None = None
    collision_events: list[CollisionEvent] = field(default_factory=list)

    # ---- helpers ---------------------------------------------------------- #

    def all_vessels(self) -> list[Vessel]:
        """Return a list containing the ego vessel followed by all obstacles."""
        return [self.ego] + self.obstacles

    def check_collisions(self, time: float) -> list[CollisionEvent]:
        """Check for pair-wise collisions and record any new events.

        A collision is detected when the distance between two vessel centres is
        less than the sum of their radii.

        Returns:
            List of *new* collision events detected during this call.
        """
        new_events: list[CollisionEvent] = []
        vessels = self.all_vessels()
        for i in range(len(vessels)):
            for j in range(i + 1, len(vessels)):
                va, vb = vessels[i], vessels[j]
                dist = va.pose.distance_to(vb.pose)
                if dist < va.radius + vb.radius:
                    evt = CollisionEvent(
                        time=time,
                        vessel_a=va.vessel_id,
                        vessel_b=vb.vessel_id,
                        distance=dist,
                    )
                    new_events.append(evt)
                    self.collision_events.append(evt)
        return new_events

    def get_obstacle(self, vessel_id: str) -> Vessel | None:
        """Look up an obstacle by its ID."""
        for v in self.obstacles:
            if v.vessel_id == vessel_id:
                return v
        return None
