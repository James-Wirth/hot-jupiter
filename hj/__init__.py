from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hj.cluster import (
        EFF,
        Cluster,
        Dehnen,
        King,
        LocalEnvironment,
        Plummer,
        TabulatedCluster,
        cluster_from_dict,
    )
    from hj.config import (
        ArchitectureConfig,
        EncounterConfig,
        EvolutionConfig,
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
    "EncounterConfig",
    "EvolutionConfig",
    "ArchitectureConfig",
    "StoppingConfig",
    "NumericalSettings",
    "ModelConfig",
    "PairedConfig",
    "ExperimentConfig",
    "Cluster",
    "LocalEnvironment",
    "Plummer",
    "King",
    "EFF",
    "Dehnen",
    "TabulatedCluster",
    "cluster_from_dict",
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
    **dict.fromkeys(__all__[:12], "hj.config"),
    **dict.fromkeys(__all__[12:20], "hj.cluster"),
    **dict.fromkeys(__all__[20:23], "hj.types"),
    **dict.fromkeys(__all__[23:28], "hj.runner"),
    **dict.fromkeys(__all__[28:31], "hj.io"),
    **dict.fromkeys(__all__[31:33], "hj.paired"),
}


def __getattr__(name: str) -> Any:
    if (mod := _EXPORTS.get(name)) is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(mod), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
