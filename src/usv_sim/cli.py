"""CLI entry-point for the USV simulator.

Usage examples::

    python -m usv_sim run examples/scenario_a.yaml --realtime
    python -m usv_sim run examples/scenario_a.yaml --headless --output out.csv
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from usv_sim.scenario import (
    build_behaviors,
    build_ego_tracker,
    build_path_planner,
    build_world,
    load_scenario,
)
from usv_sim.simulator import SimulationConfig, Simulator


def main(argv: list[str] | None = None) -> None:
    """Parse CLI arguments and dispatch to the appropriate command."""
    parser = argparse.ArgumentParser(
        prog="usv-sim",
        description="Deterministic 2D USV navigation simulator",
    )
    subparsers = parser.add_subparsers(dest="command")

    # ---- run sub-command -------------------------------------------------- #
    run_parser = subparsers.add_parser("run", help="Run a scenario")
    run_parser.add_argument("scenario", type=str, help="Path to a YAML scenario file")
    run_parser.add_argument(
        "--realtime",
        action="store_true",
        default=False,
        help="Pace simulation to wall-clock time",
    )
    run_parser.add_argument(
        "--headless",
        action="store_true",
        default=False,
        help="Run without visualisation",
    )
    run_parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Path for output log file (.csv or .json)",
    )
    run_parser.add_argument("--dt", type=float, default=None, help="Override time-step (s)")
    run_parser.add_argument("--duration", type=float, default=None, help="Override duration (s)")
    run_parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    run_parser.add_argument(
        "--fast",
        action="store_true",
        default=False,
        help="Run as fast as possible (default unless --realtime)",
    )

    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    if args.command == "run":
        _cmd_run(args)


def _cmd_run(args: argparse.Namespace) -> None:
    """Execute the ``run`` sub-command."""
    scenario = load_scenario(args.scenario)

    # Build simulation objects
    global_cfg = scenario.get("global", {})
    dt = args.dt if args.dt is not None else float(global_cfg.get("dt", 0.1))
    dur_default = float(global_cfg.get("duration", 60.0))
    duration = args.duration if args.duration is not None else dur_default
    seed = args.seed if args.seed is not None else int(global_cfg.get("seed", 42))

    config = SimulationConfig(
        dt=dt,
        duration=duration,
        seed=seed,
        realtime=args.realtime,
    )

    world = build_world(scenario)
    ego_tracker = build_ego_tracker(scenario)
    planner = build_path_planner(scenario)
    behaviors = build_behaviors(scenario)

    sim = Simulator(config, world, ego_tracker, planner, behaviors)

    if args.headless:
        _run_headless(sim, config, args)
    else:
        _run_visual(sim, config, args)


def _run_headless(sim: Simulator, config: SimulationConfig, args: argparse.Namespace) -> None:
    """Run the simulation without GUI."""
    num_steps = int(config.duration / config.dt)
    t_start = time.monotonic()

    for i, record in enumerate(sim.run()):
        if config.realtime:
            elapsed = time.monotonic() - t_start
            expected = (i + 1) * config.dt
            if expected > elapsed:
                time.sleep(expected - elapsed)

        # Print progress every 10 %
        if (i + 1) % max(1, num_steps // 10) == 0:
            pct = 100 * (i + 1) / num_steps
            ncol = len(sim.world.collision_events)
            print(f"  [{pct:5.1f}%]  t={record.time:.1f}s  collisions={ncol}")

    wall = time.monotonic() - t_start
    print(f"\nSimulation complete: {config.duration:.1f}s simulated in {wall:.2f}s wall-clock")
    print(f"  Total collision events: {len(sim.world.collision_events)}")

    if args.output:
        outpath = Path(args.output)
        if outpath.suffix == ".json":
            sim.write_json(outpath)
        else:
            sim.write_csv(outpath)
        print(f"  Output written to {outpath}")


def _run_visual(sim: Simulator, config: SimulationConfig, args: argparse.Namespace) -> None:
    """Run the simulation with matplotlib visualisation."""
    from usv_sim.renderer import MatplotlibRenderer

    interval_ms = int(config.dt * 1000) if config.realtime else 20
    renderer = MatplotlibRenderer(interval_ms=interval_ms)
    renderer.run(sim)

    # After window is closed, optionally write output
    if args.output:
        outpath = Path(args.output)
        if outpath.suffix == ".json":
            sim.write_json(outpath)
        else:
            sim.write_csv(outpath)
        print(f"Output written to {outpath}")


if __name__ == "__main__":
    main()
