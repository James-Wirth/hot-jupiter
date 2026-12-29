from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hj.constants import DAYS_PER_YEAR

if TYPE_CHECKING:
    from hj.clusters import Plummer

__all__ = [
    "PlummerConfig",
    "IMFConfig",
    "PopulationConfig",
    "PlanetConfig",
    "StoppingConfig",
    "NumericalSettings",
    "ModelConfig",
    "PairedConfig",
    "ExperimentConfig",
]


def _is_finite_real(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


def _check_positive_finite(values: Mapping[str, float], context: str) -> None:
    for name, value in values.items():
        if not _is_finite_real(value) or value <= 0.0:
            raise ValueError(f"{context}.{name} must be finite and positive")


def _check_nonnegative_finite(values: Mapping[str, float], context: str) -> None:
    for name, value in values.items():
        if not _is_finite_real(value) or value < 0.0:
            raise ValueError(f"{context}.{name} must be finite and non-negative")


def _check_finite(values: Mapping[str, float], context: str) -> None:
    for name, value in values.items():
        if not _is_finite_real(value):
            raise ValueError(f"{context}.{name} must be finite")


def _check_int(
    value: Any,
    name: str,
    *,
    min_value: int | None = None,
    allow_zero: bool = True,
) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if not allow_zero and value == 0:
        raise ValueError(f"{name} must be a non-zero integer")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be an integer >= {min_value}")


def _validate_section_keys(
    section: Any,
    allowed: set[str],
    required: set[str],
    section_name: str,
) -> None:
    if not isinstance(section, Mapping):
        raise ValueError(f"[{section_name}] must be a table")
    keys = set(section.keys())
    unknown = sorted(keys - allowed)
    if unknown:
        raise ValueError(f"Unknown key(s) in [{section_name}]: {', '.join(unknown)}")
    missing = sorted(required - keys)
    if missing:
        raise ValueError(
            f"Missing required key(s) in [{section_name}]: {', '.join(missing)}"
        )


def _format_toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (Path, str)):
        escaped = str(value).replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    raise TypeError(f"Unsupported TOML value type: {type(value).__name__}")


def _dump_toml_section(
    lines: list[str], header: str, mapping: Mapping[str, Any]
) -> None:
    lines.append(f"[{header}]")
    for key, value in mapping.items():
        if value is None:
            continue
        lines.append(f"{key} = {_format_toml_value(value)}")
    lines.append("")


@dataclass(frozen=True)
class PlummerConfig:
    N0: float
    R0: float  # pc
    A: float  # pc^(3/2) Myr^-1
    M_avg: float  # M_sun
    M0: float  # M_sun
    M1: float  # M_sun
    T_AGE: float  # Myr
    r_max: float = 100.0  # pc

    def __post_init__(self) -> None:
        _check_positive_finite(
            {
                "N0": self.N0,
                "R0": self.R0,
                "M_avg": self.M_avg,
                "M0": self.M0,
                "M1": self.M1,
                "T_AGE": self.T_AGE,
                "r_max": self.r_max,
            },
            "cluster",
        )
        _check_nonnegative_finite({"A": self.A}, "cluster")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PlummerConfig:
        if not isinstance(data, Mapping):
            raise ValueError("[cluster] must be a table")
        cluster_type = data.get("type", "plummer")
        if cluster_type != "plummer":
            raise ValueError(
                f"Unsupported cluster type '{cluster_type}'. Supported: 'plummer'"
            )
        payload = {k: v for k, v in data.items() if k != "type"}
        allowed = {f.name for f in fields(cls)}
        required = {"N0", "R0", "A", "M_avg", "M0", "M1", "T_AGE"}
        _validate_section_keys(payload, allowed, required, "cluster")
        return cls(**payload)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "plummer", **asdict(self)}


@dataclass(frozen=True)
class IMFConfig:
    m_min: float  # M_sun
    m_br: float  # M_sun
    m_max: float  # M_sun
    alpha1: float
    alpha2: float
    host_m_max: float | None = None  # M_sun

    def __post_init__(self) -> None:
        _check_positive_finite(
            {"m_min": self.m_min, "m_br": self.m_br, "m_max": self.m_max},
            "imf",
        )
        _check_finite({"alpha1": self.alpha1, "alpha2": self.alpha2}, "imf")
        if not (self.m_min < self.m_br <= self.m_max):
            raise ValueError("Require imf.m_min < imf.m_br <= imf.m_max")
        if self.host_m_max is not None:
            _check_positive_finite({"host_m_max": self.host_m_max}, "imf")
            if not (self.m_min < self.host_m_max <= self.m_max):
                raise ValueError("Require imf.m_min < imf.host_m_max <= imf.m_max")

    @property
    def effective_host_m_max(self) -> float:
        return self.m_br if self.host_m_max is None else self.host_m_max

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> IMFConfig:
        allowed = {f.name for f in fields(cls)}
        required = {"m_min", "m_br", "m_max", "alpha1", "alpha2"}
        _validate_section_keys(data, allowed, required, "imf")
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PopulationConfig:
    a_min: float = 1.0  # au
    a_br: float = 2.5  # au
    a_max: float = 30.0  # au
    s1: float = 0.80
    s2: float = -1.83
    e_init_rms: float = 0.33
    e_init_min: float = 0.05
    e_init_max: float = 0.6

    def __post_init__(self) -> None:
        _check_positive_finite(
            {
                "a_min": self.a_min,
                "a_br": self.a_br,
                "a_max": self.a_max,
                "e_init_rms": self.e_init_rms,
            },
            "population",
        )
        _check_nonnegative_finite({"e_init_min": self.e_init_min}, "population")
        _check_finite({"s1": self.s1, "s2": self.s2}, "population")
        if not (self.a_min <= self.a_br <= self.a_max) or self.a_min == self.a_max:
            raise ValueError(
                "Require population.a_min <= population.a_br <= population.a_max with a_min < a_max"
            )
        if not (0.0 <= self.e_init_min < self.e_init_max < 1.0):
            raise ValueError(
                "Require 0 <= population.e_init_min < population.e_init_max < 1"
            )

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PopulationConfig:
        allowed = {f.name for f in fields(cls)}
        _validate_section_keys(data, allowed, set(), "population")
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PlanetConfig:
    mass: float = 1.0e-3  # M_sun
    radius: float = 4.7e-4  # au
    k_p: float = 0.25
    tau_p: float = 2.1e-14  # Myr^-1
    eta: float = 2.7

    def __post_init__(self) -> None:
        _check_positive_finite(
            {"mass": self.mass, "radius": self.radius, "eta": self.eta},
            "planet",
        )
        _check_nonnegative_finite({"k_p": self.k_p, "tau_p": self.tau_p}, "planet")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PlanetConfig:
        allowed = {f.name for f in fields(cls)}
        _validate_section_keys(data, allowed, set(), "planet")
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StoppingConfig:
    max_hj_period_days: float = 10.0  # days
    max_wj_period_days: float = 100.0  # days
    circularisation_threshold: float = 1.0e-3

    def __post_init__(self) -> None:
        _check_positive_finite(
            {
                "max_hj_period_days": self.max_hj_period_days,
                "max_wj_period_days": self.max_wj_period_days,
                "circularisation_threshold": self.circularisation_threshold,
            },
            "stopping",
        )
        if not (self.max_hj_period_days < self.max_wj_period_days):
            raise ValueError(
                "Require stopping.max_hj_period_days < stopping.max_wj_period_days"
            )
        if self.circularisation_threshold >= 1.0:
            raise ValueError("Require stopping.circularisation_threshold < 1")

    @property
    def max_hj_period_yr(self) -> float:
        return self.max_hj_period_days / DAYS_PER_YEAR

    @property
    def max_wj_period_yr(self) -> float:
        return self.max_wj_period_days / DAYS_PER_YEAR

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StoppingConfig:
        allowed = {f.name for f in fields(cls)}
        _validate_section_keys(data, allowed, set(), "stopping")
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class NumericalSettings:
    encounter_xi: float = 1.0e-4
    ias15_epsilon: float = 1.0e-9
    tidal_step_fraction: float = 0.05
    tidal_threshold: float = 15.0
    slow_threshold: float = 300.0
    b_max: float = 75.0  # au
    phase_at_pericentre: bool = False

    def __post_init__(self) -> None:
        _check_positive_finite(
            {
                "encounter_xi": self.encounter_xi,
                "ias15_epsilon": self.ias15_epsilon,
                "tidal_step_fraction": self.tidal_step_fraction,
                "tidal_threshold": self.tidal_threshold,
                "slow_threshold": self.slow_threshold,
                "b_max": self.b_max,
            },
            "numerics",
        )
        if self.encounter_xi >= 1.0 or self.tidal_step_fraction >= 1.0:
            raise ValueError(
                "Encounter truncation and tidal step fraction must be below one"
            )
        if not isinstance(self.phase_at_pericentre, bool):
            raise ValueError("numerics.phase_at_pericentre must be a boolean")

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, section_name: str = "numerics"
    ) -> NumericalSettings:
        allowed = {f.name for f in fields(cls)}
        _validate_section_keys(data, allowed, set(), section_name)
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModelConfig:
    imf: IMFConfig
    population: PopulationConfig = field(default_factory=PopulationConfig)
    planet: PlanetConfig = field(default_factory=PlanetConfig)
    stopping: StoppingConfig = field(default_factory=StoppingConfig)
    numerics: NumericalSettings = field(default_factory=NumericalSettings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "imf": self.imf.to_dict(),
            "population": self.population.to_dict(),
            "planet": self.planet.to_dict(),
            "stopping": self.stopping.to_dict(),
            "numerics": self.numerics.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelConfig:
        allowed = {"imf", "population", "planet", "stopping", "numerics"}
        _validate_section_keys(data, allowed, {"imf"}, "model")
        return cls(
            imf=IMFConfig.from_dict(data["imf"]),
            population=PopulationConfig.from_dict(data.get("population", {})),
            planet=PlanetConfig.from_dict(data.get("planet", {})),
            stopping=StoppingConfig.from_dict(data.get("stopping", {})),
            numerics=NumericalSettings.from_dict(data.get("numerics", {})),
        )


@dataclass(frozen=True)
class PairedConfig:
    num_replicates: int = 8
    baseline_hybrid: bool = False
    r_max: float | None = None  # pc
    output: Path | None = None
    baseline_numerics: NumericalSettings | None = None

    def __post_init__(self) -> None:
        _check_int(self.num_replicates, "paired.num_replicates", min_value=2)
        if not isinstance(self.baseline_hybrid, bool):
            raise ValueError("paired.baseline_hybrid must be a boolean")
        if self.r_max is not None:
            _check_positive_finite({"r_max": self.r_max}, "paired")

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], default_numerics: NumericalSettings
    ) -> PairedConfig:
        allowed = {
            "num_replicates",
            "baseline_hybrid",
            "r_max",
            "output",
            "baseline_numerics",
        }
        _validate_section_keys(data, allowed, set(), "paired")
        baseline_numerics = None
        if "baseline_numerics" in data:
            bn_data = data["baseline_numerics"]
            if not isinstance(bn_data, Mapping):
                raise ValueError("[paired.baseline_numerics] must be a table")
            _validate_section_keys(
                bn_data,
                {f.name for f in fields(NumericalSettings)},
                set(),
                "paired.baseline_numerics",
            )
            baseline_numerics = NumericalSettings(
                **{**default_numerics.to_dict(), **bn_data}
            )
        output = Path(data["output"]) if "output" in data else None
        return cls(
            num_replicates=data.get("num_replicates", 8),
            baseline_hybrid=data.get("baseline_hybrid", False),
            r_max=data.get("r_max"),
            output=output,
            baseline_numerics=baseline_numerics,
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "num_replicates": self.num_replicates,
            "baseline_hybrid": self.baseline_hybrid,
        }
        if self.r_max is not None:
            result["r_max"] = self.r_max
        if self.output is not None:
            result["output"] = str(self.output)
        if self.baseline_numerics is not None:
            result["baseline_numerics"] = self.baseline_numerics.to_dict()
        return result


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    time_myr: float  # Myr
    num_systems: int
    cluster: PlummerConfig
    imf: IMFConfig
    population: PopulationConfig = field(default_factory=PopulationConfig)
    planet: PlanetConfig = field(default_factory=PlanetConfig)
    stopping: StoppingConfig = field(default_factory=StoppingConfig)
    numerics: NumericalSettings = field(default_factory=NumericalSettings)
    base_dir: Path = Path("data")
    hybrid_switch: bool = True
    seed: int | None = None
    n_jobs: int = -1
    paired: PairedConfig | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("experiment.name must be a non-empty string")
        _check_nonnegative_finite({"time_myr": self.time_myr}, "experiment")
        _check_int(self.num_systems, "experiment.num_systems", min_value=1)
        if not isinstance(self.hybrid_switch, bool):
            raise ValueError("experiment.hybrid_switch must be a boolean")
        if self.seed is not None:
            _check_int(self.seed, "experiment.seed", min_value=0)
        _check_int(self.n_jobs, "experiment.n_jobs", allow_zero=False)
        if not isinstance(self.base_dir, Path):
            object.__setattr__(self, "base_dir", Path(self.base_dir))

    @property
    def model(self) -> ModelConfig:
        return ModelConfig(
            imf=self.imf,
            population=self.population,
            planet=self.planet,
            stopping=self.stopping,
            numerics=self.numerics,
        )

    def build_cluster(self) -> Plummer:
        from hj.clusters import Plummer

        return Plummer.from_config(self.cluster)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExperimentConfig:
        allowed_top = {
            "experiment",
            "cluster",
            "imf",
            "population",
            "planet",
            "stopping",
            "numerics",
            "paired",
        }
        _validate_section_keys(
            data, allowed_top, {"experiment", "cluster", "imf"}, "root"
        )
        exp = data["experiment"]
        exp_allowed = {
            "name",
            "base_dir",
            "time_myr",
            "num_systems",
            "hybrid_switch",
            "seed",
            "n_jobs",
        }
        _validate_section_keys(
            exp, exp_allowed, {"name", "time_myr", "num_systems"}, "experiment"
        )

        numerics = NumericalSettings.from_dict(data.get("numerics", {}))
        paired = (
            PairedConfig.from_dict(data["paired"], numerics)
            if "paired" in data
            else None
        )

        return cls(
            name=exp["name"],
            base_dir=Path(exp.get("base_dir", "data")),
            time_myr=float(exp["time_myr"]),
            num_systems=exp["num_systems"],
            hybrid_switch=exp.get("hybrid_switch", True),
            seed=exp.get("seed"),
            n_jobs=exp.get("n_jobs", -1),
            cluster=PlummerConfig.from_dict(data["cluster"]),
            imf=IMFConfig.from_dict(data["imf"]),
            population=PopulationConfig.from_dict(data.get("population", {})),
            planet=PlanetConfig.from_dict(data.get("planet", {})),
            stopping=StoppingConfig.from_dict(data.get("stopping", {})),
            numerics=numerics,
            paired=paired,
        )

    @classmethod
    def from_toml(cls, path: str | Path) -> ExperimentConfig:
        config_path = Path(path)
        with config_path.open("rb") as handle:
            raw = tomllib.load(handle)
        return cls.from_dict(raw)

    def to_dict(self) -> dict[str, Any]:
        exp: dict[str, Any] = {
            "name": self.name,
            "base_dir": str(self.base_dir),
            "time_myr": self.time_myr,
            "num_systems": self.num_systems,
            "hybrid_switch": self.hybrid_switch,
            "n_jobs": self.n_jobs,
        }
        if self.seed is not None:
            exp["seed"] = self.seed
        result: dict[str, Any] = {
            "experiment": exp,
            "cluster": self.cluster.to_dict(),
            "imf": self.imf.to_dict(),
            "population": self.population.to_dict(),
            "planet": self.planet.to_dict(),
            "stopping": self.stopping.to_dict(),
            "numerics": self.numerics.to_dict(),
        }
        if self.paired is not None:
            result["paired"] = self.paired.to_dict()
        return result

    def to_toml(self) -> str:
        lines: list[str] = []
        data = self.to_dict()
        for section in (
            "experiment",
            "cluster",
            "imf",
            "population",
            "planet",
            "stopping",
            "numerics",
        ):
            _dump_toml_section(lines, section, data[section])
        if "paired" in data:
            paired_dict = dict(data["paired"])
            baseline_num = paired_dict.pop("baseline_numerics", None)
            _dump_toml_section(lines, "paired", paired_dict)
            if baseline_num is not None:
                _dump_toml_section(lines, "paired.baseline_numerics", baseline_num)
        return "\n".join(lines).rstrip() + "\n"
