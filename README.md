<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/migration-dark.svg">
    <img src="assets/migration-light.svg" width="800" alt="High-eccentricity migration in dense stellar clusters">
  </picture>
</p>

<h1 align="center">hot-jupiter</h1>

<p align="center">
  <strong>Hybrid Monte Carlo &amp; N-body engine for high-eccentricity Hot Jupiter formation in dense stellar clusters</strong>
</p>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-%E2%89%A53.11-blue.svg" alt="Python >=3.11"></a>
  <a href="https://github.com/James-Wirth/hot-jupiter/actions/workflows/ci.yml"><img src="https://github.com/James-Wirth/hot-jupiter/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://doi.org/10.1093/mnras/staf1325"><img src="https://img.shields.io/badge/MNRAS-10.1093%2Fmnras%2Fstaf1325-0f4c81.svg" alt="MNRAS DOI"></a>
  <a href="https://arxiv.org/abs/2508.08406"><img src="https://img.shields.io/badge/arXiv-2508.08406-b31b1b.svg" alt="arXiv"></a>
</p>

---

**hot-jupiter** simulates the dynamical evolution of planetary systems over Gyr timescales in dense stellar environments such as globular clusters. It couples analytic secular perturbation theory ([Heggie & Rasio 1996](https://doi.org/10.1093/mnras/282.3.1064)) with direct 3- and 4-body N-body integrations via [REBOUND](https://github.com/hannorein/rebound)'s IAS15 integrator inside a compiled C99 engine.

### Key Capabilities

- **Hybrid encounter solver:** Evaluates distant, slow flybys analytically and dispatches close or impulsive encounters directly to REBOUND IAS15 via its C API.
- **Compiled C99 `pthread` engine:** Work-stealing parallel execution with deterministic per-system `SplitMix64` RNG streams (bit-for-bit invariant across thread counts).
- **Exact &amp; adaptive tides:** Machine-precision $O(1)$ angular-momentum-conserving equilibrium tides, automatically switching to an adaptive Dormand–Prince 5(4) solver when coupled dissipation modules are enabled.
- **Modular opt-in physics:** Chaotic $f$-mode tides, tidal inflation, stellar tidal inspiral, 1PN GR, flux-weighted focusing, binary perturbers, radial relaxation, stellar evolution, and two-planet scattering/ZLK.
- **Reproducible experiments:** Declarative TOML configs, Parquet outputs with provenance metadata, and resumable paired-comparison studies.

---

## Installation

Requires Python $\ge 3.11$ and a C99 compiler (`cc`, used to auto-compile the C engine against the installed `rebound` shared library on first import).

```sh
git clone https://github.com/James-Wirth/hot-jupiter.git
cd hot-jupiter

python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
python -m pip install -e .
```

---

## Quickstart

### CLI

Run a simulation batch from a TOML configuration (see [configs/47_tuc.toml](configs/47_tuc.toml) or [configs/example.toml](configs/example.toml)):

```sh
hj run configs/47_tuc.toml --num-systems 1000 --seed 42 --n-jobs 4
```

Run a resumable paired-comparison study with common random numbers:

```sh
hj paired configs/example.toml \
    --output data/studies/example_paired \
    --replicates 8 \
    --systems 256 \
    --jobs 4 \
    --resume
```

### Python API

```python
import hj
from hj.stats import outcome_probabilities

exp = hj.ExperimentConfig.from_toml("configs/47_tuc.toml")
result = hj.simulate_experiment(exp)

probs = outcome_probabilities(result.df, r_max=exp.cluster.r_max)
print(probs)
```

---

## Physical Model &amp; Outcomes

Stellar flybys excite orbital eccentricity through a random walk in angular momentum. When a planet's pericentre approaches its host star, tidal dissipation rapidly circularises the orbit into a Hot or Warm Jupiter—unless the planet crosses the Roche limit or is stripped from its host.

<p align="center">
  <img src="https://github.com/user-attachments/files/21801314/show_paths_mnras.pdf" alt="Example phase-space paths" width="80%">
</p>

<p align="center">
  <sub>
    Example phase-space trajectories for four outcomes:
    Hot Jupiter (HJ), Warm Jupiter (WJ), Tidal Disruption (TD), and No Migration (NM).
  </sub>
</p>

Each system terminates in one of five mutually exclusive outcomes:

| Outcome | Code | Criterion |
| :--- | :---: | :--- |
| **Hot Jupiter** | `HJ` | Circularised ($e < e_{\text{circ}}$) with orbital period $P \le 10\text{ d}$ |
| **Warm Jupiter** | `WJ` | Circularised ($e < e_{\text{circ}}$) with $10\text{ d} < P \le 100\text{ d}$ |
| **Tidal Disruption** | `TD` | Pericentre crosses Roche limit ($q < R_{\text{td}}$) or host-star engulfment |
| **Ionisation** | `ION` | Unbound from host star ($e \ge 1$) during a stellar encounter |
| **No Migration** | `NM` | Survives to cluster age without circularising or disrupting |

---

## Extended Physics Modules

Beyond the baseline model (single-planet equilibrium tides in a Plummer cluster), `hot-jupiter` provides four opt-in physics modules configured via optional TOML tables. All extensions default to off so baseline runs incur zero overhead. See **[docs/physics.md](docs/physics.md)** for full physical descriptions, parameter defaults, and references.

| Module | Physical Processes |
| :--- | :--- |
| **`[cluster]`** | • Analytic Plummer &amp; Dehnen/Hernquist/Jaffe spheres (`type = "plummer" \| "dehnen"`)<br>• Michie–King profiles with tidal truncation &amp; core collapse (`type = "king"`)<br>• Elson–Fall–Freeman young cluster profiles (`type = "eff"`) &amp; `hj.TabulatedCluster` |
| **`[tides]`** | • Diffusive $f$-mode tides (`chaotic_tides`)<br>• Kelvin–Helmholtz radius feedback (`tidal_inflation`)<br>• Host-star tidal inspiral (`stellar_tides`) &amp; coupled spin / magnetic braking / Kraft-break obliquity damping (`coupled_stellar_spin`)<br>• In-encounter 1PN GR &amp; 3D Hut tides (`encounter_gr`, `encounter_tides`) |
| **`[encounters]`** | • Focusing-weighted adaptive encounter rates (`flux_weighted_sampling`)<br>• Planet exchange onto perturbers (`allow_exchange`)<br>• 3D spin–orbit obliquity $\psi$ (`track_obliquity`)<br>• 2+2 binary perturbers (`binary_fraction`) |
| **`[evolution]`** | • Time-evolving &amp; radially segregated perturber IMF (`evolving_perturber_imf`, `segregated_perturber_imf`)<br>• Radial relaxation &amp; mass segregation (`radial_diffusion`)<br>• Cluster-tide secular dynamics (`cluster_tide_secular`, Hamilton &amp; Rafikov 2019)<br>• Cluster evaporation, dissolution &amp; field transition (`cluster_escape`)<br>• Host RGB/AGB expansion &amp; WD mass loss (`host_stellar_evolution`) |
| **`[architecture]`** | • Giant-planet mass–radius sampling (`sample_planet_mass`, `mass_radius_relation`)<br>• FUV disk truncation (`photoevaporation`) &amp; early gas-disk damping/migration (`gas_disk_damping`)<br>• XUV photoevaporation &amp; partial Roche-lobe overflow (`planetary_mass_loss`)<br>• Two-planet 4-body scattering &amp; GR-quenched ZLK (`companion_fraction`, `enable_zlk`) |

<details>
<summary>Example TOML configuration enabling extended physics</summary>

```toml
[tides]
chaotic_tides = true
tidal_inflation = true
stellar_tides = true
encounter_gr = true

[encounters]
flux_weighted_sampling = true
allow_exchange = true
track_obliquity = true
binary_fraction = 0.1

[evolution]
evolving_perturber_imf = true
radial_diffusion = true
host_stellar_evolution = true

[architecture]
sample_planet_mass = true
mass_radius_relation = true
photoevaporation = true
companion_fraction = 0.5
```

</details>

---

## Numerical Engine

Simulations execute in a compiled C99 engine (`hj/engine/`) linked directly against the installed `librebound` shared library:

- **Work-stealing `pthread` pool:** Schedules densest core systems first, assigns each system independent `SplitMix64` RNG streams (thread-invariant across `n_jobs`), and reuses one `reb_simulation` struct per worker thread.
- **Exact $O(1)$ &amp; adaptive coupled tides:** Uses a precomputed cubic Hermite lookup table with Newton inversion for pure equilibrium tides (conserving $\alpha = a(1 - e^2)$ to machine precision), switching automatically to an adaptive Dormand–Prince 5(4) integrator in $(u, \ln a, R_p)$ when extended tidal physics is enabled.
- **Direct REBOUND C API:** Runs 3-body and 4-body IAS15 integrations natively in C with early exit on tidal disruption ($r_{12} < R_{\text{td}}$) and optional native 1PN GR / tidal `additional_forces`.

---

## Configuration &amp; CLI Reference

All experiments are driven by TOML files. Start from [configs/example.toml](configs/example.toml), [configs/47_tuc.toml](configs/47_tuc.toml), or the extended-physics presets ([configs/ngc6397.toml](configs/ngc6397.toml), [configs/m67.toml](configs/m67.toml), [configs/ymc.toml](configs/ymc.toml))—place personal configs in `configs/local/`, which is gitignored:

```sh
mkdir -p configs/local
cp configs/example.toml configs/local/my_cluster.toml
hj show-config configs/local/my_cluster.toml
```

| Command | Purpose |
| :--- | :--- |
| `hj run <config>` | Run a single simulation batch and save `results.parquet` + `metadata.json` |
| `hj paired <config>` | Run a resumable paired-comparison study using common random numbers |
| `hj validate --output <dir>` | Run single-encounter convergence benchmarks against a high-accuracy reference |
| `hj show-config <config>` | Validate a TOML config and print the resolved parameters (`--format toml\|json`) |

---

## Reproducing Wirth, Clarke &amp; Winter (2025)

After publication, two improvements were landed on `main`: commit `a507b65` corrected the perturber orbit mass parameter from `m1 + m2` to `m1 + m2 + m3`, and the RK2 tidal integrator was replaced with the exact $O(1)$ angular-momentum-conserving solver. Including `m3` strengthens gravitational focusing and shifts systems from `NM` to `ION` by ~12–13 pp in hybrid mode (~6.1 pp in analytic mode), while headline hybrid `HJ` and `TD` rates remain statistically consistent with the published values (analytic `HJ` decreases from `0.0040` to `0.0035`).

To reproduce Table 3 of the published paper verbatim with the pre-`a507b65` mass parameter and RK2 tidal solver, check out the `wirth2025-published` branch:

```sh
git checkout wirth2025-published
hj run configs/47_tuc.toml --num-systems 500000
```

---

## Citation

If you use `hot-jupiter` in your research, please cite [Wirth, Clarke &amp; Winter (2025)](https://doi.org/10.1093/mnras/staf1325):

```bibtex
@article{Wirth2025,
  author  = {{Wirth}, James A. and {Clarke}, Cathie J. and {Winter}, Andrew J.},
  title   = "{Hot Jupiter formation in dense stellar clusters: A Monte Carlo model applied to 47 Tucanae}",
  journal = {\mnras},
  year    = 2025,
  doi     = {10.1093/mnras/staf1325},
  eprint  = {2508.08406},
  archivePrefix = {arXiv}
}
```
