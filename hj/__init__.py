from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from hj.clusters import Cluster, LocalEnvironment, Plummer
    from hj.config import (
        ExperimentConfig,
        IMFConfig,
        ModelConfig,
        NumericalSettings,
        PairedConfig,
        PlanetConfig,
        PlummerConfig,
        PopulationConfig,
        StoppingConfig,
    )
    from hj.model import HJModel
    from hj.state import StopCode

__all__ = [
    "HJModel",
    "Cluster",
    "LocalEnvironment",
    "Plummer",
    "PlummerConfig",
    "IMFConfig",
    "PopulationConfig",
    "PlanetConfig",
    "StoppingConfig",
    "ModelConfig",
    "PairedConfig",
    "ExperimentConfig",
    "NumericalSettings",
    "StopCode",
]

_EXPORTS: dict[str, tuple[str, str]] = {
    "Cluster": ("hj.clusters", "Cluster"),
    "LocalEnvironment": ("hj.clusters", "LocalEnvironment"),
    "Plummer": ("hj.clusters", "Plummer"),
    "PlummerConfig": ("hj.config", "PlummerConfig"),
    "IMFConfig": ("hj.config", "IMFConfig"),
    "PopulationConfig": ("hj.config", "PopulationConfig"),
    "PlanetConfig": ("hj.config", "PlanetConfig"),
    "StoppingConfig": ("hj.config", "StoppingConfig"),
    "ModelConfig": ("hj.config", "ModelConfig"),
    "PairedConfig": ("hj.config", "PairedConfig"),
    "ExperimentConfig": ("hj.config", "ExperimentConfig"),
    "NumericalSettings": ("hj.config", "NumericalSettings"),
    "HJModel": ("hj.model", "HJModel"),
    "StopCode": ("hj.state", "StopCode"),
}


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
