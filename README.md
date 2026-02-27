# USV Simulator (usv-sim)

A deterministic 2-D surface-vessel simulator for developing and testing
navigation algorithms for Uncrewed Surface Vessels (USVs).

**Visualisation** uses **matplotlib** – chosen over pygame because it is
already a standard scientific-Python dependency, requires no extra windowing
libraries, and makes it trivial to produce publication-ready plots alongside
the live animation.

---

## Quick start

```bash
# Clone & install (editable mode)
git clone <repo-url> && cd navisim
python -m pip install -e ".[dev]"

# Run a scenario with live animation
python -m usv_sim run examples/scenario_a.yaml --realtime

# Run headless and write a CSV log
python -m usv_sim run examples/scenario_a.yaml --headless --output out.csv
```

### CLI reference

```
python -m usv_sim run <scenario.yaml> [OPTIONS]

Options:
  --realtime      Pace to wall-clock time
  --headless      No GUI – run as fast as possible
  --output / -o   Write log to .csv or .json file
  --dt FLOAT      Override time-step (seconds)
  --duration FLOAT Override total duration (seconds)
  --seed INT      Override random seed
  --fast          Explicitly request max-speed (default when not --realtime)
```

---

## Architecture

```
src/usv_sim/
├── __init__.py        # Public API re-exports
├── __main__.py        # python -m usv_sim entry-point
├── cli.py             # Argument parsing & command dispatch
├── models.py          # Pose, Vessel, World, CollisionEvent
├── behaviors.py       # Obstacle behavior strategies (ABC + built-ins)
├── path_planner.py    # PathPlanner interface + EgoPathTracker
├── renderer.py        # Matplotlib live renderer (Renderer ABC)
├── scenario.py        # YAML scenario loader & object builders
└── simulator.py       # Deterministic fixed-step simulation loop
```

### Key classes

| Class | Purpose |
|---|---|
| `Simulator` | Drives the fixed-timestep loop; yields `StepRecord` per step |
| `World` | Holds ego + obstacle vessels; performs collision checks |
| `Vessel` | Pose, speed, turn-rate, radius; unicycle kinematics |
| `Behavior` (ABC) | Controls an obstacle's motion each step |
| `PathPlanner` (ABC) | Supplies waypoints to the ego path tracker |
| `EgoPathTracker` | Pure-pursuit waypoint follower for the ego vessel |
| `Renderer` (ABC) | Visualises the simulation (matplotlib impl provided) |

---

## Defining scenarios

Scenarios are YAML files with three top-level sections:

```yaml
global:
  dt: 0.1            # time-step (seconds)
  duration: 90       # total sim time (seconds)
  seed: 42           # random seed (reserved)
  bounds:            # optional world bounds
    x_min: -50
    x_max: 600
    y_min: -100
    y_max: 250

ego:
  pose:
    x: 0
    y: 75
    yaw: 0.0         # radians, 0 = East
  radius: 5          # collision radius (m)
  max_speed: 4.0     # m/s
  path:
    acceptance_radius: 8
    lookahead: 20
    waypoints:
      - [50, 85]
      - [120, 120]
      # ... more waypoints
  # OR use a plugin instead of static waypoints:
  # planner_plugin:
  #   module: my_package.my_planner
  #   class: MyPlanner
  #   params:
  #     key: value

obstacles:
  - id: obs_1
    pose: { x: 200, y: 220, yaw: -1.57 }
    radius: 6
    max_speed: 3.5
    behavior:
      type: waypoint          # or "constant_velocity" or "scripted"
      speed: 3.5
      acceptance_radius: 6
      waypoints:
        - [210, 180]
        - [220, 120]

  - id: obs_2
    pose: { x: 100, y: 0, yaw: 0 }
    radius: 5
    behavior:
      type: constant_velocity
      speed: 3.0
      heading: 0.0

  # scripted obstacle (time-indexed poses):
  # - id: obs_3
  #   pose: { x: 0, y: 0, yaw: 0 }
  #   radius: 5
  #   behavior:
  #     type: scripted
  #     keyframes:
  #       - [0,   0,  0, 0]
  #       - [10, 50, 10, 0.5]
```

### Obstacle behavior types

| Type | Parameters | Description |
|---|---|---|
| `constant_velocity` | `speed`, `heading` | Straight line at fixed speed/heading |
| `waypoint` | `speed`, `waypoints`, `acceptance_radius` | Steer toward successive waypoints |
| `scripted` | `keyframes` (list of `[t, x, y, yaw]`) | Linearly interpolate between time-indexed poses |

---

## Implementing a custom path planner plugin

Create a class that inherits from `usv_sim.PathPlanner`:

```python
from usv_sim import PathPlanner, Vessel

class MyReactivePlanner(PathPlanner):
    """Example: offset the static path to avoid obstacles."""

    def __init__(self, base_waypoints: list[tuple[float, float]]) -> None:
        self.base_waypoints = base_waypoints

    def get_path(
        self,
        ego: Vessel,
        t: float,
        dt: float,
    ) -> list[tuple[float, float]]:
        # Your algorithm here – return updated waypoints
        return self.base_waypoints
```

Reference it in the scenario YAML:

```yaml
ego:
  planner_plugin:
    module: my_package.my_planner
    class: MyReactivePlanner
    params:
      base_waypoints: [[50, 0], [100, 0]]
```

### Implementing a custom obstacle behavior

```python
from usv_sim import Behavior, Vessel

class CirclingBehavior(Behavior):
    """Orbit a fixed centre at constant speed."""

    def __init__(self, cx: float, cy: float, radius: float, speed: float):
        self.cx, self.cy, self.radius, self.speed = cx, cy, radius, speed

    def update(self, vessel: Vessel, t: float, dt: float) -> None:
        import math
        omega = self.speed / self.radius
        vessel.pose.x = self.cx + self.radius * math.cos(omega * t)
        vessel.pose.y = self.cy + self.radius * math.sin(omega * t)
        vessel.pose.yaw = omega * t + math.pi / 2
```

---

## Output format

### CSV (default)

| Column | Description |
|---|---|
| `time` | Simulation time (s) |
| `ego_x`, `ego_y`, `ego_yaw`, `ego_speed` | Ego vessel state |
| `<id>_x`, `<id>_y`, `<id>_yaw`, `<id>_speed` | Per-obstacle state |
| `collision_events` | JSON array of `{vessel_a, vessel_b, distance}` |

### JSON

Array of step records, each containing `time`, `ego`, `obstacles`, and
`collision_events`.

---

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest -v

# Lint & format
ruff check src/ tests/
ruff format src/ tests/
```

---

## Example scenarios

| File | Description |
|---|---|
| `examples/scenario_a.yaml` | Ego follows an S-curve; two obstacles cross its path |
| `examples/scenario_b.yaml` | Ego goes straight; one obstacle overtakes from behind |

---

## License

MIT – see [LICENSE](LICENSE).
