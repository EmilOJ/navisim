"""Tests for core models."""

from __future__ import annotations

import math

from usv_sim.models import Pose, Vessel, World


class TestPose:
    def test_distance_to(self) -> None:
        a = Pose(0, 0)
        b = Pose(3, 4)
        assert abs(a.distance_to(b) - 5.0) < 1e-9

    def test_copy(self) -> None:
        p = Pose(1.0, 2.0, 0.5)
        c = p.copy()
        assert c.x == p.x and c.y == p.y and c.yaw == p.yaw
        c.x = 99
        assert p.x == 1.0  # original unchanged


class TestVessel:
    def test_step_kinematics_straight(self) -> None:
        """Vessel at yaw=0 moves purely in the +x direction."""
        v = Vessel("v1", Pose(0, 0, 0), speed=10.0, turn_rate=0.0)
        v.step_kinematics(1.0)
        assert abs(v.pose.x - 10.0) < 1e-9
        assert abs(v.pose.y) < 1e-9

    def test_step_kinematics_turn(self) -> None:
        """Non-zero turn rate changes heading before translating."""
        v = Vessel("v1", Pose(0, 0, 0), speed=0.0, turn_rate=math.pi)
        v.step_kinematics(0.5)
        # After 0.5 s at pi rad/s → yaw = pi/2
        assert abs(v.pose.yaw - math.pi / 2) < 1e-9


class TestWorld:
    def test_all_vessels(self) -> None:
        ego = Vessel("ego")
        obs = [Vessel("o1"), Vessel("o2")]
        world = World(ego=ego, obstacles=obs)
        assert len(world.all_vessels()) == 3

    def test_collision_detection_triggered(self) -> None:
        """Two overlapping vessels should trigger a collision event."""
        v1 = Vessel("ego", Pose(0, 0), radius=5.0)
        v2 = Vessel("obs", Pose(8, 0), radius=5.0)  # distance=8 < 5+5=10
        world = World(ego=v1, obstacles=[v2])
        events = world.check_collisions(time=1.0)
        assert len(events) == 1
        assert events[0].vessel_a == "ego"
        assert events[0].vessel_b == "obs"

    def test_collision_detection_no_collision(self) -> None:
        """Vessels that don't overlap should produce no events."""
        v1 = Vessel("ego", Pose(0, 0), radius=5.0)
        v2 = Vessel("obs", Pose(20, 0), radius=5.0)  # distance=20 > 10
        world = World(ego=v1, obstacles=[v2])
        events = world.check_collisions(time=1.0)
        assert len(events) == 0

    def test_get_obstacle(self) -> None:
        ego = Vessel("ego")
        obs = Vessel("target")
        world = World(ego=ego, obstacles=[obs])
        assert world.get_obstacle("target") is obs
        assert world.get_obstacle("missing") is None
