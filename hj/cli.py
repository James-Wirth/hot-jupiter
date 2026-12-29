from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from hj.config import ExperimentConfig, NumericalSettings

__all__ = ["build_parser", "main"]


def _apply_run_overrides(
    config: ExperimentConfig, args: argparse.Namespace
) -> ExperimentConfig:
    updates = {}
    if args.name is not None:
        updates["name"] = args.name
    if args.base_dir is not None:
        updates["base_dir"] = args.base_dir
    if args.time is not None:
        updates["time_myr"] = args.time
    if args.num_systems is not None:
        updates["num_systems"] = args.num_systems
    if args.seed is not None:
        updates["seed"] = args.seed
    if args.n_jobs is not None:
        updates["n_jobs"] = args.n_jobs
    if args.hybrid is not None:
        updates["hybrid_switch"] = args.hybrid
    return replace(config, **updates) if updates else config


def _resolve_paired_numerics(
    experiment: ExperimentConfig, args: argparse.Namespace
) -> tuple[NumericalSettings, NumericalSettings | None]:
    base_num = replace(experiment.numerics, phase_at_pericentre=True)
    treatment = replace(
        base_num,
        encounter_xi=args.xi if args.xi is not None else base_num.encounter_xi,
        ias15_epsilon=(
            args.epsilon if args.epsilon is not None else base_num.ias15_epsilon
        ),
        tidal_step_fraction=(
            args.tidal_step
            if args.tidal_step is not None
            else base_num.tidal_step_fraction
        ),
    )
    baseline: NumericalSettings | None = None
    if any(
        val is not None
        for val in (args.baseline_xi, args.xi, args.epsilon, args.tidal_step)
    ):
        baseline_base = (
            experiment.paired.baseline_numerics
            if experiment.paired is not None
            and experiment.paired.baseline_numerics is not None
            else treatment
        )
        baseline = replace(
            baseline_base,
            encounter_xi=(
                args.baseline_xi
                if args.baseline_xi is not None
                else (args.xi if args.xi is not None else baseline_base.encounter_xi)
            ),
            ias15_epsilon=(
                args.epsilon
                if args.epsilon is not None
                else baseline_base.ias15_epsilon
            ),
            tidal_step_fraction=(
                args.tidal_step
                if args.tidal_step is not None
                else baseline_base.tidal_step_fraction
            ),
            phase_at_pericentre=True,
        )
    return treatment, baseline


def _cmd_run(args: argparse.Namespace) -> int:
    from hj.model import HJModel

    experiment = _apply_run_overrides(ExperimentConfig.from_toml(args.config), args)
    model = HJModel.from_config(experiment)
    model.run_config(experiment)
    probabilities = model.results.compute_outcome_probabilities(
        r_max=experiment.cluster.r_max
    )
    print(f"Saved results to {model.path}")
    for label, prob in probabilities.items():
        print(f"  {label}: {prob:.4%}")
    return 0


def _cmd_paired(args: argparse.Namespace) -> int:
    from hj.experiments import run_paired_from_config

    experiment = ExperimentConfig.from_toml(args.config)
    treatment, baseline = _resolve_paired_numerics(experiment, args)
    result = run_paired_from_config(
        experiment,
        output=args.output,
        num_replicates=args.replicates,
        num_systems=args.systems,
        time_myr=args.time,
        seed=args.seed,
        treatment_numerics=treatment,
        baseline_numerics=baseline,
        baseline_hybrid=args.baseline_hybrid,
        r_max=args.r_max,
        n_jobs=args.jobs,
        resume=args.resume,
    )
    print(result.to_string())
    return 0


def _cmd_show_config(args: argparse.Namespace) -> int:
    experiment = ExperimentConfig.from_toml(args.config)
    if args.format == "json":
        print(json.dumps(experiment.to_dict(), indent=2))
    else:
        print(experiment.to_toml(), end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hj",
        description="Monte Carlo simulations of Hot Jupiter formation in dense stellar clusters.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser(
        "run", help="Run a single simulation batch from a TOML config file."
    )
    run_parser.add_argument("config", type=Path, help="Path to experiment TOML file.")
    run_parser.add_argument(
        "--name", type=str, default=None, help="Override experiment name."
    )
    run_parser.add_argument(
        "--base-dir", type=Path, default=None, help="Override output base directory."
    )
    run_parser.add_argument(
        "--time", type=float, default=None, help="Override simulation duration in Myr."
    )
    run_parser.add_argument(
        "--num-systems",
        type=int,
        default=None,
        help="Override number of simulated systems.",
    )
    run_parser.add_argument("--seed", type=int, default=None, help="Override RNG seed.")
    run_parser.add_argument(
        "--n-jobs", type=int, default=None, help="Override parallel worker count."
    )
    run_parser.add_argument(
        "--hybrid",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable hybrid N-body switching.",
    )
    run_parser.set_defaults(func=_cmd_run)

    paired_parser = subparsers.add_parser(
        "paired",
        help="Run a resumable paired comparison experiment from a TOML config file.",
    )
    paired_parser.add_argument(
        "config", type=Path, help="Path to experiment TOML file."
    )
    paired_parser.add_argument(
        "--output", type=Path, default=None, help="Output directory for paired study."
    )
    paired_parser.add_argument("--replicates", type=int, default=None)
    paired_parser.add_argument("--systems", type=int, default=None)
    paired_parser.add_argument("--time", type=float, default=None)
    paired_parser.add_argument("--seed", type=int, default=None)
    paired_parser.add_argument("--jobs", type=int, default=None)
    paired_parser.add_argument("--xi", type=float, default=None)
    paired_parser.add_argument("--baseline-xi", type=float, default=None)
    paired_parser.add_argument("--epsilon", type=float, default=None)
    paired_parser.add_argument("--tidal-step", type=float, default=None)
    paired_parser.add_argument("--r-max", type=float, default=None)
    paired_parser.add_argument(
        "--baseline-hybrid",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    paired_parser.add_argument("--resume", action="store_true")
    paired_parser.set_defaults(func=_cmd_paired)

    show_parser = subparsers.add_parser(
        "show-config",
        help="Validate a TOML config file and print the resolved configuration.",
    )
    show_parser.add_argument("config", type=Path, help="Path to experiment TOML file.")
    show_parser.add_argument(
        "--format",
        choices=("toml", "json"),
        default="toml",
        help="Output format (default: toml).",
    )
    show_parser.set_defaults(func=_cmd_show_config)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
