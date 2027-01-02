from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping
from dataclasses import MISSING, asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, ClassVar, Self

from hj.cluster import Cluster, cluster_from_dict
from hj.types import DAYS_PER_YEAR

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
]


def _is_finite_real(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
    )


def _check_fields(
    obj: Any,
    context: str,
    *,
    positive: tuple[str, ...] = (),
    nonnegative: tuple[str, ...] = (),
    finite: tuple[str, ...] = (),
    bools: tuple[str, ...] = (),
) -> None:
    for name in positive:
        v = getattr(obj, name)
        if not _is_finite_real(v) or v <= 0.0:
            raise ValueError(f"{context}.{name} must be finite and positive")
    for name in nonnegative:
        v = getattr(obj, name)
        if not _is_finite_real(v) or v < 0.0:
            raise ValueError(f"{context}.{name} must be finite and non-negative")
    for name in finite:
        if not _is_finite_real(getattr(obj, name)):
            raise ValueError(f"{context}.{name} must be finite")
    for name in bools:
        if not isinstance(getattr(obj, name), bool):
            raise ValueError(f"{context}.{name} must be a boolean")


def _check_int(
    value: Any, name: str, *, min_value: int | None = None, allow_zero: bool = True
) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if not allow_zero and value == 0:
        raise ValueError(f"{name} must be a non-zero integer")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} must be an integer >= {min_value}")


def _validate_section_keys(
    section: Any, allowed: set[str], required: set[str], section_name: str
) -> None:
    if not isinstance(section, Mapping):
        raise ValueError(f"[{section_name}] must be a table")
    keys = set(section)
    if unknown := sorted(keys - allowed):
        raise ValueError(f"Unknown key(s) in [{section_name}]: {', '.join(unknown)}")
    if missing := sorted(required - keys):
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
        return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'
    raise TypeError(f"Unsupported TOML value type: {type(value).__name__}")


def _dump_toml_section(
    lines: list[str], header: str, mapping: Mapping[str, Any]
) -> None:
    lines.append(f"[{header}]")
    lines.extend(
        f"{k} = {_format_toml_value(v)}" for k, v in mapping.items() if v is not None
    )
    lines.append("")


class _Section:
    _section: ClassVar[str]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        flds = fields(cls)  # type: ignore[arg-type]
        allowed = {f.name for f in flds}
        required = {
            f.name
            for f in flds
            if f.default is MISSING and f.default_factory is MISSING
        }
        _validate_section_keys(data, allowed, required, cls._section)
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)  # type: ignore[call-overload]


@dataclass(frozen=True)
class IMFConfig(_Section):
    _section: ClassVar[str] = "imf"

    m_min: float  # M_sun
    m_br: float  # M_sun
    m_max: float  # M_sun
    alpha1: float
    alpha2: float
    host_m_max: float | None = None  # M_sun

    def __post_init__(self) -> None:
        _check_fields(
            self,
            "imf",
            positive=("m_min", "m_br", "m_max"),
            finite=("alpha1", "alpha2"),
        )
        if not (self.m_min < self.m_br <= self.m_max):
            raise ValueError("Require imf.m_min < imf.m_br <= imf.m_max")
        if self.host_m_max is not None:
            _check_fields(self, "imf", positive=("host_m_max",))
            if not (self.m_min < self.host_m_max <= self.m_max):
                raise ValueError("Require imf.m_min < imf.host_m_max <= imf.m_max")

    @property
    def effective_host_m_max(self) -> float:
        return self.m_br if self.host_m_max is None else self.host_m_max


@dataclass(frozen=True)
class PopulationConfig(_Section):
    _section: ClassVar[str] = "population"

    a_min: float = 1.0  # au
    a_br: float = 2.5  # au
    a_max: float = 30.0  # au
    s1: float = 0.80
    s2: float = -1.83
    e_init_rms: float = 0.33
    e_init_min: float = 0.05
    e_init_max: float = 0.6

    def __post_init__(self) -> None:
        _check_fields(
            self,
            "population",
            positive=("a_min", "a_br", "a_max", "e_init_rms", "e_init_max"),
            nonnegative=("e_init_min",),
            finite=("s1", "s2"),
        )
        if not (self.a_min <= self.a_br <= self.a_max) or self.a_min == self.a_max:
            raise ValueError(
                "Require population.a_min <= population.a_br <= population.a_max with a_min < a_max"
            )
        if not (0.0 <= self.e_init_min < self.e_init_max < 1.0):
            raise ValueError(
                "Require 0 <= population.e_init_min < population.e_init_max < 1"
            )


@dataclass(frozen=True)
class PlanetConfig(_Section):
    _section: ClassVar[str] = "planet"

    mass: float = 1.0e-3  # M_sun
    radius: float = 4.7e-4  # au
    k_p: float = 0.25
    tau_p: float = 2.1e-14  # Myr^-1
    eta: float = 2.7

    def __post_init__(self) -> None:
        _check_fields(
            self,
            "planet",
            positive=("mass", "radius", "eta"),
            nonnegative=("k_p", "tau_p"),
        )


@dataclass(frozen=True)
class TidalConfig(_Section):
    _section: ClassVar[str] = "tides"

    # Dynamical / chaotic f-mode tides (Vick, Lai & Anderson 2019; Wu 2018)
    chaotic_tides: bool = False
    fmode_omega_tilde: float = 1.22
    fmode_overlap_q: float = 0.56
    chaotic_threshold: float = 1.0

    # Tidal inflation & radius feedback (Rozner et al. 2022)
    tidal_inflation: bool = False
    inflation_efficiency: float = 0.1
    cooling_time_myr: float = 500.0
    binding_kappa: float = 0.75
    max_radius_factor: float = 3.0

    # Stellar tides & post-HJ orbital decay (Goldreich & Soter 1966; Hut 1981)
    stellar_tides: bool = False
    stellar_q_prime: float = 1.0e6
    stellar_radius_exp: float = 0.8

    # Coupled host-star spin evolution, Skumanich magnetic braking & obliquity damping
    coupled_stellar_spin: bool = False
    initial_spin_period_days: float = 5.0
    magnetic_braking_alpha: float = 1.36e-8  # yr^2 rad^-2 Myr^-1 (cool stars)
    kraft_mass_msun: float = 1.3
    hot_star_q_prime: float = 1.0e8
    stellar_gyration: float = 0.07

    # In-encounter forces during REBOUND IAS15 integrations
    encounter_gr: bool = False
    encounter_tides: bool = False

    def __post_init__(self) -> None:
        _check_fields(
            self,
            "tides",
            positive=(
                "fmode_omega_tilde",
                "fmode_overlap_q",
                "chaotic_threshold",
                "cooling_time_myr",
                "binding_kappa",
                "stellar_q_prime",
                "initial_spin_period_days",
                "kraft_mass_msun",
                "hot_star_q_prime",
                "stellar_gyration",
            ),
            nonnegative=(
                "inflation_efficiency",
                "stellar_radius_exp",
                "magnetic_braking_alpha",
            ),
            bools=(
                "chaotic_tides",
                "tidal_inflation",
                "stellar_tides",
                "coupled_stellar_spin",
                "encounter_gr",
                "encounter_tides",
            ),
        )
        if self.inflation_efficiency > 1.0:
            raise ValueError("Require tides.inflation_efficiency <= 1")
        if not _is_finite_real(self.max_radius_factor) or self.max_radius_factor < 1.0:
            raise ValueError("Require tides.max_radius_factor >= 1")

    @property
    def has_extended_tides(self) -> bool:
        return (
            self.chaotic_tides
            or self.tidal_inflation
            or self.stellar_tides
            or self.coupled_stellar_spin
        )

    @property
    def has_encounter_forces(self) -> bool:
        return self.encounter_gr or self.encounter_tides


@dataclass(frozen=True)
class EncounterConfig(_Section):
    _section: ClassVar[str] = "encounters"

    # Flux- and gravitational-focusing-weighted encounter rate & sampling
    flux_weighted_sampling: bool = False
    r_p_max_over_a: float = 25.0  # adaptive max pericentre r_{p,max} / a
    r_p_max_floor_au: float = 10.0  # minimum r_{p,max} [au]
    r_p_max_cap_au: float = 500.0  # maximum r_{p,max} [au]

    # Planet exchange / capture onto perturber star
    allow_exchange: bool = False

    # 3D orbital orientation & stellar spin-orbit obliquity tracking
    track_obliquity: bool = False

    # Binary perturbers (2+2 scattering)
    binary_fraction: float = 0.0
    binary_a_min_au: float = 0.05
    binary_a_max_au: float = 20.0
    binary_q_min: float = 0.1

    def __post_init__(self) -> None:
        _check_fields(
            self,
            "encounters",
            positive=(
                "r_p_max_over_a",
                "r_p_max_floor_au",
                "r_p_max_cap_au",
                "binary_a_min_au",
                "binary_a_max_au",
                "binary_q_min",
            ),
            nonnegative=("binary_fraction",),
            bools=("flux_weighted_sampling", "allow_exchange", "track_obliquity"),
        )
        if self.r_p_max_floor_au > self.r_p_max_cap_au:
            raise ValueError(
                "Require encounters.r_p_max_floor_au <= encounters.r_p_max_cap_au"
            )
        if self.binary_fraction > 1.0:
            raise ValueError("Require encounters.binary_fraction <= 1")
        if self.binary_a_min_au > self.binary_a_max_au:
            raise ValueError(
                "Require encounters.binary_a_min_au <= encounters.binary_a_max_au"
            )
        if self.binary_q_min > 1.0:
            raise ValueError("Require encounters.binary_q_min <= 1")

    @property
    def has_extended_encounters(self) -> bool:
        return (
            self.flux_weighted_sampling
            or self.allow_exchange
            or self.track_obliquity
            or self.binary_fraction > 0.0
        )


@dataclass(frozen=True)
class EvolutionConfig(_Section):
    _section: ClassVar[str] = "evolution"

    # Time-evolving perturber mass function (MS turnoff + WD/NS/BH IFMR)
    evolving_perturber_imf: bool = False
    segregated_perturber_imf: bool = False
    ns_retention_fraction: float = 0.1
    bh_retention_fraction: float = 0.25

    # Radial mixing (two-body relaxation) & mass segregation in Lagrangian radius
    radial_diffusion: bool = False
    relaxation_time_myr: float = 3500.0
    mass_segregation_strength: float = 0.5

    # Host-star evolution (RGB radius expansion / engulfment + adiabatic WD mass loss)
    host_stellar_evolution: bool = False
    rgb_max_radius_au: float = 0.5

    # Cluster evaporation & tidal escape to the Galactic field
    cluster_escape: bool = False
    evaporation_time_myr: float = 0.0
    cluster_dissolution_myr: float = 0.0
    escape_lagrange: float = 0.95

    # Cluster-tide secular dynamics (Hamilton & Rafikov 2019)
    cluster_tide_secular: bool = False
    cluster_tide_gamma: float = 0.35

    def __post_init__(self) -> None:
        _check_fields(
            self,
            "evolution",
            positive=(
                "relaxation_time_myr",
                "rgb_max_radius_au",
                "escape_lagrange",
                "cluster_tide_gamma",
            ),
            nonnegative=(
                "ns_retention_fraction",
                "bh_retention_fraction",
                "mass_segregation_strength",
                "evaporation_time_myr",
                "cluster_dissolution_myr",
            ),
            bools=(
                "evolving_perturber_imf",
                "segregated_perturber_imf",
                "radial_diffusion",
                "host_stellar_evolution",
                "cluster_escape",
                "cluster_tide_secular",
            ),
        )
        if self.ns_retention_fraction > 1.0:
            raise ValueError("Require evolution.ns_retention_fraction <= 1")
        if self.bh_retention_fraction > 1.0:
            raise ValueError("Require evolution.bh_retention_fraction <= 1")
        if self.escape_lagrange >= 1.0:
            raise ValueError("Require evolution.escape_lagrange < 1")
        if self.cluster_tide_gamma > 1.0:
            raise ValueError("Require evolution.cluster_tide_gamma <= 1")

    @property
    def has_extended_evolution(self) -> bool:
        return (
            self.evolving_perturber_imf
            or self.segregated_perturber_imf
            or self.radial_diffusion
            or self.host_stellar_evolution
            or self.cluster_escape
            or self.cluster_tide_secular
        )


@dataclass(frozen=True)
class ArchitectureConfig(_Section):
    _section: ClassVar[str] = "architecture"

    # Giant-planet mass distribution & mass-radius relation (Cumming 2008; Chen & Kipping 2017)
    sample_planet_mass: bool = False
    mass_min_msun: float = 3.0e-4  # ~0.3 M_J
    mass_max_msun: float = 1.0e-2  # ~10 M_J
    mass_slope: float = -1.31
    mass_radius_relation: bool = False
    radius_mass_exp: float = -0.04  # R_p / R_p0 = (m2 / m_ref)^exp

    # External FUV photoevaporation disk truncation as a function of initial cluster radius
    photoevaporation: bool = False
    evap_r_ref_pc: float = 1.0
    evap_a_trunc_ref_au: float = 10.0
    evap_trunc_power: float = 0.5

    # Two-planet systems: flyby-triggered planet-planet scattering & secular ZLK
    companion_fraction: float = 0.0
    companion_a_ratio_min: float = 2.5
    companion_a_ratio_max: float = 6.0
    scattering_orbits: int = 200
    enable_zlk: bool = True

    # Early protoplanetary gas-disk eccentricity damping & Type II migration (t < t_disk)
    gas_disk_damping: bool = False
    disk_lifetime_myr: float = 5.0
    disk_tau_e_myr: float = 0.1
    disk_tau_a_myr: float = 3.0  # 0.0 disables Type II migration
    disk_inner_edge_au: float = 0.05

    # Planetary mass loss: energy-limited XUV photoevaporation & partial Roche-lobe overflow
    planetary_mass_loss: bool = False
    xuv_efficiency: float = 0.1
    xuv_sat_time_myr: float = 100.0
    rlof_factor: float = 2.0  # grazing RLOF onset q < rlof_factor * R_td
    rlof_timescale_myr: float = 10.0
    core_mass_msun: float = 3.0e-5  # ~10 M_earth core floor

    def __post_init__(self) -> None:
        _check_fields(
            self,
            "architecture",
            positive=(
                "mass_min_msun",
                "mass_max_msun",
                "evap_r_ref_pc",
                "evap_a_trunc_ref_au",
                "companion_a_ratio_min",
                "companion_a_ratio_max",
                "disk_lifetime_myr",
                "disk_tau_e_myr",
                "disk_inner_edge_au",
                "xuv_sat_time_myr",
                "rlof_timescale_myr",
                "core_mass_msun",
            ),
            nonnegative=(
                "evap_trunc_power",
                "companion_fraction",
                "disk_tau_a_myr",
                "xuv_efficiency",
            ),
            finite=("mass_slope", "radius_mass_exp"),
            bools=(
                "sample_planet_mass",
                "mass_radius_relation",
                "photoevaporation",
                "enable_zlk",
                "gas_disk_damping",
                "planetary_mass_loss",
            ),
        )
        _check_int(
            self.scattering_orbits, "architecture.scattering_orbits", min_value=1
        )
        if self.mass_min_msun >= self.mass_max_msun:
            raise ValueError(
                "Require architecture.mass_min_msun < architecture.mass_max_msun"
            )
        if self.companion_fraction > 1.0:
            raise ValueError("Require architecture.companion_fraction <= 1")
        if self.companion_a_ratio_min <= 1.0:
            raise ValueError("Require architecture.companion_a_ratio_min > 1")
        if self.companion_a_ratio_min > self.companion_a_ratio_max:
            raise ValueError(
                "Require architecture.companion_a_ratio_min <= architecture.companion_a_ratio_max"
            )
        if self.xuv_efficiency > 1.0:
            raise ValueError("Require architecture.xuv_efficiency <= 1")
        if not _is_finite_real(self.rlof_factor) or self.rlof_factor < 1.0:
            raise ValueError("Require architecture.rlof_factor >= 1")

    @property
    def has_extended_architecture(self) -> bool:
        return (
            self.sample_planet_mass
            or self.mass_radius_relation
            or self.photoevaporation
            or self.companion_fraction > 0.0
            or self.gas_disk_damping
            or self.planetary_mass_loss
        )


@dataclass(frozen=True)
class StoppingConfig(_Section):
    _section: ClassVar[str] = "stopping"

    max_hj_period_days: float = 10.0  # days
    max_wj_period_days: float = 100.0  # days
    circularisation_threshold: float = 1.0e-3

    def __post_init__(self) -> None:
        _check_fields(
            self,
            "stopping",
            positive=(
                "max_hj_period_days",
                "max_wj_period_days",
                "circularisation_threshold",
            ),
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


@dataclass(frozen=True)
class NumericalSettings(_Section):
    _section: ClassVar[str] = "numerics"

    encounter_xi: float = 1.0e-4
    ias15_epsilon: float = 1.0e-7
    tidal_threshold: float = 15.0
    slow_threshold: float = 300.0
    b_max: float = 75.0  # au
    phase_at_pericentre: bool = True
    nbody_early_exit: bool = True

    def __post_init__(self) -> None:
        _check_fields(
            self,
            "numerics",
            positive=(
                "encounter_xi",
                "ias15_epsilon",
                "tidal_threshold",
                "slow_threshold",
                "b_max",
            ),
            bools=("phase_at_pericentre", "nbody_early_exit"),
        )
        if self.encounter_xi >= 1.0:
            raise ValueError("Encounter truncation must be below one")


_MODEL_SECTIONS: dict[str, type[_Section]] = {
    "imf": IMFConfig,
    "population": PopulationConfig,
    "planet": PlanetConfig,
    "tides": TidalConfig,
    "encounters": EncounterConfig,
    "evolution": EvolutionConfig,
    "architecture": ArchitectureConfig,
    "stopping": StoppingConfig,
    "numerics": NumericalSettings,
}


def _load_model_sections(data: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: cls.from_dict(data[name] if name == "imf" else data.get(name, {}))
        for name, cls in _MODEL_SECTIONS.items()
    }


@dataclass(frozen=True)
class ModelConfig(_Section):
    _section: ClassVar[str] = "model"

    imf: IMFConfig
    population: PopulationConfig = field(default_factory=PopulationConfig)
    planet: PlanetConfig = field(default_factory=PlanetConfig)
    stopping: StoppingConfig = field(default_factory=StoppingConfig)
    numerics: NumericalSettings = field(default_factory=NumericalSettings)
    tides: TidalConfig = field(default_factory=TidalConfig)
    encounters: EncounterConfig = field(default_factory=EncounterConfig)
    evolution: EvolutionConfig = field(default_factory=EvolutionConfig)
    architecture: ArchitectureConfig = field(default_factory=ArchitectureConfig)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ModelConfig:
        _validate_section_keys(data, set(_MODEL_SECTIONS), {"imf"}, cls._section)
        return cls(**_load_model_sections(data))


@dataclass(frozen=True)
class PairedConfig:
    num_replicates: int = 8
    baseline_hybrid: bool = False
    r_max: float | None = None  # pc
    output: Path | None = None
    baseline_numerics: NumericalSettings | None = None

    def __post_init__(self) -> None:
        _check_int(self.num_replicates, "paired.num_replicates", min_value=2)
        _check_fields(self, "paired", bools=("baseline_hybrid",))
        if self.r_max is not None:
            _check_fields(self, "paired", positive=("r_max",))

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], default_numerics: NumericalSettings
    ) -> PairedConfig:
        _validate_section_keys(data, {f.name for f in fields(cls)}, set(), "paired")
        bn = data.get("baseline_numerics")
        baseline_numerics = None
        if bn is not None:
            _validate_section_keys(
                bn,
                {f.name for f in fields(NumericalSettings)},
                set(),
                "paired.baseline_numerics",
            )
            baseline_numerics = NumericalSettings(
                **{**default_numerics.to_dict(), **bn}
            )
        return cls(
            num_replicates=data.get("num_replicates", 8),
            baseline_hybrid=data.get("baseline_hybrid", False),
            r_max=data.get("r_max"),
            output=Path(data["output"]) if "output" in data else None,
            baseline_numerics=baseline_numerics,
        )

    def to_dict(self) -> dict[str, Any]:
        raw = {
            "num_replicates": self.num_replicates,
            "baseline_hybrid": self.baseline_hybrid,
            "r_max": self.r_max,
            "output": str(self.output) if self.output is not None else None,
            "baseline_numerics": (
                self.baseline_numerics.to_dict() if self.baseline_numerics else None
            ),
        }
        return {k: v for k, v in raw.items() if v is not None}


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    time_myr: float  # Myr
    num_systems: int
    cluster: Cluster
    model: ModelConfig
    base_dir: Path = Path("data")
    hybrid_switch: bool = True
    seed: int | None = None
    n_jobs: int = -1
    paired: PairedConfig | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("experiment.name must be a non-empty string")
        _check_fields(
            self, "experiment", nonnegative=("time_myr",), bools=("hybrid_switch",)
        )
        _check_int(self.num_systems, "experiment.num_systems", min_value=1)
        if self.seed is not None:
            _check_int(self.seed, "experiment.seed", min_value=0)
        _check_int(self.n_jobs, "experiment.n_jobs", allow_zero=False)
        if not isinstance(self.base_dir, Path):
            object.__setattr__(self, "base_dir", Path(self.base_dir))

    @property
    def output_dir(self) -> Path:
        return self.base_dir / self.name

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExperimentConfig:
        allowed_top = {"experiment", "cluster", "paired", *_MODEL_SECTIONS}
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
        model = ModelConfig(**_load_model_sections(data))
        exp_kwargs = {
            **exp,
            "base_dir": Path(exp.get("base_dir", "data")),
            "time_myr": float(exp["time_myr"]),
        }
        return cls(
            **exp_kwargs,
            cluster=cluster_from_dict(data["cluster"]),
            model=model,
            paired=(
                PairedConfig.from_dict(data["paired"], model.numerics)
                if "paired" in data
                else None
            ),
        )

    @classmethod
    def from_toml(cls, path: str | Path) -> ExperimentConfig:
        with Path(path).open("rb") as handle:
            return cls.from_dict(tomllib.load(handle))

    def to_dict(self) -> dict[str, Any]:
        exp = {
            "name": self.name,
            "base_dir": str(self.base_dir),
            "time_myr": self.time_myr,
            "num_systems": self.num_systems,
            "hybrid_switch": self.hybrid_switch,
            "n_jobs": self.n_jobs,
            **({"seed": self.seed} if self.seed is not None else {}),
        }
        return {
            "experiment": exp,
            "cluster": self.cluster.to_dict(),
            **self.model.to_dict(),
            **({"paired": self.paired.to_dict()} if self.paired is not None else {}),
        }

    def to_toml(self) -> str:
        lines: list[str] = []
        data = self.to_dict()
        for section in ("experiment", "cluster", *_MODEL_SECTIONS):
            _dump_toml_section(lines, section, data[section])
        if "paired" in data:
            paired_dict = dict(data["paired"])
            baseline_num = paired_dict.pop("baseline_numerics", None)
            _dump_toml_section(lines, "paired", paired_dict)
            if baseline_num is not None:
                _dump_toml_section(lines, "paired.baseline_numerics", baseline_num)
        return "\n".join(lines).rstrip() + "\n"
