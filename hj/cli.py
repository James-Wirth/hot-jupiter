from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from hj.config import ExperimentConfig, NumericalSettings

__all__ = ["build_parser", "main"]

_RUN_OVERRIDE_FIELDS = {
    "name": "name",
    "base_dir": "base_dir",
    "time": "time_myr",
    "num_systems": "num_systems",
    "seed": "seed",
    "n_jobs": "n_jobs",
    "hybrid": "hybrid_switch",
}


def _apply_run_overrides(
    config: ExperimentConfig, args: argparse.Namespace
) -> ExperimentConfig:
    updates = {
        field: val
        for arg, field in _RUN_OVERRIDE_FIELDS.items()
        if (val := getattr(args, arg)) is not None
    }
    return replace(config, **updates) if updates else config


def _resolve_paired_numerics(
    experiment: ExperimentConfig, args: argparse.Namespace
) -> tuple[NumericalSettings, NumericalSettings | None]:
    base = replace(experiment.model.numerics, phase_at_pericentre=True)
    xi, eps, bl_xi = args.xi, args.epsilon, args.baseline_xi
    treatment = replace(
        base,
        encounter_xi=base.encounter_xi if xi is None else xi,
        ias15_epsilon=base.ias15_epsilon if eps is None else eps,
    )
    if bl_xi is None and xi is None and eps is None:
        return treatment, None
    bl_base = (
        experiment.paired.baseline_numerics
        if experiment.paired and experiment.paired.baseline_numerics is not None
        else treatment
    )
    baseline = replace(
        bl_base,
        encounter_xi=bl_xi
        if bl_xi is not None
        else (xi if xi is not None else bl_base.encounter_xi),
        ias15_epsilon=bl_base.ias15_epsilon if eps is None else eps,
        phase_at_pericentre=True,
    )
    return treatment, baseline


def _cmd_run(args: argparse.Namespace) -> int:
    from hj.runner import run_experiment
    from hj.stats import outcome_probabilities

    experiment = _apply_run_overrides(ExperimentConfig.from_toml(args.config), args)
    result, run_dir = run_experiment(experiment)
    probs = outcome_probabilities(result.df, r_max=experiment.cluster.r_max)
    print(f"Saved results to {run_dir / 'results.parquet'}")
    for label, prob in probs.items():
        print(f"  {label}: {prob:.4%}")
    return 0


def _cmd_paired(args: argparse.Namespace) -> int:
    from hj.paired import run_paired_from_config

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


def _cmd_validate(args: argparse.Namespace) -> int:
    from hj.validation import run_validation_study

    summary = run_validation_study(
        args.output,
        seed=args.seed,
        phases=args.phases,
        xi=args.xi,
        epsilon=args.epsilon,
        reference_xi=args.reference_xi,
        reference_epsilon=args.reference_epsilon,
        regimes=args.regime,
        independent_check=args.independent_check,
    )
    print(summary.to_string(index=False))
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
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser(
        "run", help="Run a single simulation batch from a TOML config file."
    )
    run_p.add_argument("config", type=Path, help="Path to experiment TOML file.")
    run_p.add_argument(
        "--name", type=str, default=None, help="Override experiment name."
    )
    run_p.add_argument(
        "--base-dir", type=Path, default=None, help="Override output base directory."
    )
    run_p.add_argument(
        "--time", type=float, default=None, help="Override simulation duration in Myr."
    )
    run_p.add_argument(
        "--num-systems", type=int, default=None, help="Override number of systems."
    )
    run_p.add_argument("--seed", type=int, default=None, help="Override RNG seed.")
    run_p.add_argument(
        "--n-jobs", type=int, default=None, help="Override parallel worker count."
    )
    run_p.add_argument(
        "--hybrid",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable hybrid N-body switching.",
    )
    run_p.set_defaults(func=_cmd_run)

    paired_p = sub.add_parser(
        "paired",
        help="Run a resumable paired comparison experiment from a TOML config file.",
    )
    paired_p.add_argument("config", type=Path, help="Path to experiment TOML file.")
    paired_p.add_argument(
        "--output", type=Path, default=None, help="Output directory for paired study."
    )
    for flag, typ in (
        ("--replicates", int),
        ("--systems", int),
        ("--time", float),
        ("--seed", int),
        ("--jobs", int),
        ("--xi", float),
        ("--baseline-xi", float),
        ("--epsilon", float),
        ("--r-max", float),
    ):
        paired_p.add_argument(flag, type=typ, default=None)
    paired_p.add_argument(
        "--baseline-hybrid", action=argparse.BooleanOptionalAction, default=None
    )
    paired_p.add_argument("--resume", action="store_true")
    paired_p.set_defaults(func=_cmd_paired)

    val_p = sub.add_parser(
        "validate",
        help="Run single-encounter convergence benchmarks against a high-accuracy reference.",
    )
    val_p.add_argument("--output", type=Path, required=True)
    val_p.add_argument("--seed", type=int, default=42)
    val_p.add_argument("--phases", type=int, default=2)
    val_p.add_argument("--xi", type=float, nargs="+", default=[1e-3, 1e-4, 1e-5])
    val_p.add_argument("--epsilon", type=float, nargs="+", default=[1e-9, 1e-11])
    val_p.add_argument("--reference-xi", type=float, default=1e-6)
    val_p.add_argument("--reference-epsilon", type=float, default=1e-12)
    val_p.add_argument("--regime", action="append")
    val_p.add_argument("--independent-check", action="store_true")
    val_p.set_defaults(func=_cmd_validate)

    show_p = sub.add_parser(
        "show-config",
        help="Validate a TOML config file and print the resolved configuration.",
    )
    show_p.add_argument("config", type=Path, help="Path to experiment TOML file.")
    show_p.add_argument(
        "--format",
        choices=("toml", "json"),
        default="toml",
        help="Output format (default: toml).",
    )
    show_p.set_defaults(func=_cmd_show_config)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
