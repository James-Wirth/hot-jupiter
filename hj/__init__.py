from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hj.cluster import Cluster, LocalEnvironment, Plummer
    from hj.config import (
        ExperimentConfig,
        IMFConfig,
        ModelConfig,
        NumericalSettings,
        PairedConfig,
        PlanetConfig,
        PopulationConfig,
        StoppingConfig,
        TidalConfig,
    )
    from hj.io import load_run, load_runs, save_run
    from hj.paired import run_paired_experiment, run_paired_from_config
    from hj.runner import (
        evolve,
        run_and_save,
        run_experiment,
        simulate,
        simulate_experiment,
    )
    from hj.types import RunResult, State, StopCode

__all__ = [
    "IMFConfig",
    "PopulationConfig",
    "PlanetConfig",
    "TidalConfig",
    "StoppingConfig",
    "NumericalSettings",
    "ModelConfig",
    "PairedConfig",
    "ExperimentConfig",
    "Cluster",
    "LocalEnvironment",
    "Plummer",
    "StopCode",
    "State",
    "RunResult",
    "evolve",
    "simulate",
    "simulate_experiment",
    "run_and_save",
    "run_experiment",
    "save_run",
    "load_run",
    "load_runs",
    "run_paired_experiment",
    "run_paired_from_config",
]

_EXPORTS: dict[str, str] = {
    **dict.fromkeys(__all__[:9], "hj.config"),
    **dict.fromkeys(__all__[9:12], "hj.cluster"),
    **dict.fromkeys(__all__[12:15], "hj.types"),
    **dict.fromkeys(__all__[15:20], "hj.runner"),
    **dict.fromkeys(__all__[20:23], "hj.io"),
    **dict.fromkeys(__all__[23:25], "hj.paired"),
}


def __getattr__(name: str) -> Any:
    if (mod := _EXPORTS.get(name)) is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(mod), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
