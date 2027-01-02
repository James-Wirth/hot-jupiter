<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/migration-dark.svg">
    <img src="assets/migration-light.svg" width="800" alt="High-e Migration">
  </picture>
</p>

# hot-jupiter

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
![CI](https://github.com/James-Wirth/hot-jupiter/actions/workflows/ci.yml/badge.svg)

**hot-jupiter** is a Monte-Carlo simulation package for studying Hot Jupiter formation in dense globular clusters via high-eccentricity migration. We have used the [REBOUND](https://github.com/hannorein/rebound) code with the IAS15 numerical integrator to simulate the dynamical evolution of planetary systems due to stellar perturbations over Gyr timescales.

> This repository accompanies the paper:<br />
> **"Hot Jupiter formation in dense stellar clusters: A Monte Carlo model applied to 47 Tucanae"**<br />
> James A. Wirth, Cathie J. Clarke, Andrew J. Winter. *Monthly Notices of the Royal Astronomical Society, 2025.*<br />
> [DOI](https://doi.org/10.1093/mnras/staf1325) | [arXiv](https://arxiv.org/abs/2508.08406)

The eccentricity of a planetary system can be perturbed by stellar flybys. At sufficiently high eccentricity, the planet may pass sufficiently close to its host star for tidal torques to rapidly circularize the orbit, leading to the formation of a Hot Jupiter. Analytic expressions for the eccentricity excitation were derived by [Heggie & Rasio (1996), *The effect of encounters on the eccentricity of binaries in clusters*](https://doi.org/10.1093/mnras/282.3.1064), but these hold only in the tidal and slow regime, neglecting terms higher than quadrupole in the multipole expansion for the perturbing force. We have introduced an efficient hybrid scheme for computing the eccentricity diffusion, whereby direct N-body simulations of the encounter are performed only in regimes where the analytic expressions are invalid.

<br>

<p align="center">
  <img src="https://github.com/user-attachments/files/21801314/show_paths_mnras.pdf" alt="Simulation Results" width="80%">
</p>

<p align="center">
  <sub>
    Example phase-space paths for four outcomes:<br>
    Hot Jupiter (HJ), Warm Jupiter (WJ), Tidal Disruption (TD) and No Migration (NM)
  </sub>
</p>

<br>

The final states of planetary systems are categorized into five unique outcomes: Ionisation (ION), Tidal Disruption (TD), Hot Jupiter formation (HJ), Warm Jupiter formation (WJ) and No Migration (NM).

## Installation

```sh
git clone https://github.com/James-Wirth/hot-jupiter.git
cd hot-jupiter

python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
python -m pip install -e .
```

## Configuration

All simulation parameters are specified in TOML files. See [configs/example.toml](configs/example.toml) for a generic template or [configs/47_tuc.toml](configs/47_tuc.toml) for the 47 Tucanae parameters from the paper.

```sh
mkdir -p configs/local
cp configs/example.toml configs/local/my_cluster.toml

hj show-config configs/local/my_cluster.toml
```

## Usage

Run a single simulation batch:

```sh
hj run configs/47_tuc.toml \
    --num-systems 1000 \
    --seed 42 \
    --n-jobs 4
```

Run a paired comparison:

```sh
hj paired configs/example.toml \
    --output data/studies/example_paired \
    --replicates 8 \
    --systems 256 \
    --jobs 4 \
    --resume
```

## Extended Physics Modules

Beyond the baseline paper model (single-planet equilibrium tides in a static-IMF Plummer cluster), `main` provides four opt-in physics modules configured via optional TOML sections. All new features default to `false` / `0.0`, so existing configs such as [configs/47_tuc.toml](configs/47_tuc.toml) remain runnable with zero overhead on the exact $O(1)$ equilibrium-tide path.

- **`[tides]` — Tidal & Dissipation Physics**
  - **Chaotic / dynamical $f$-mode tides** (`chaotic_tides`): Vick, Lai & Anderson (2019) / Wu (2018) $l = m = 2$ diffusive dissipation above the chaos threshold $\Delta\hat{P} \ge 1$, self-quenching back into equilibrium tides as $a$ shrinks.
  - **Tidal inflation & radius feedback** (`tidal_inflation`): Couples planetary tidal heating and Kelvin–Helmholtz cooling of $R_p(t)$, feeding back into both the $R_p^5$ tidal rate and $R_{\text{td}}(R_p)$ (enabling inflation-induced tidal disruption).
  - **Stellar tides & post-HJ inspiral** (`stellar_tides`): Goldreich & Soter (1966) / Hut (1981) stellar equilibrium tides parameterized by $Q'_*$, continuing evolution of circularized planets until `time_myr` or Roche-limit inspiral (`TD`).
  - **In-encounter 1PN GR & tidal forces** (`encounter_gr`, `encounter_tides`): COM-conserving 1PN General Relativity and 3D Hut (1981) tidal accelerations applied natively inside REBOUND IAS15 encounters.

- **`[encounters]` — Encounter & Scattering Physics**
  - **Flux- & focusing-weighted sampling** (`flux_weighted_sampling`): Adaptive maximum pericentre $r_{p,\max}(a)$ with exact Safronov focusing $\Theta = G\bar{m}_{\text{tot}}/(r_{p,\max}\sigma_{\text{rel}}^2)$ and rejection-free two-component $\text{Gamma}(2)/\text{Exp}(1)$ velocity sampling.
  - **Planet exchange / capture** (`allow_exchange`): Tracks planets captured onto perturber stars after ionization from their original host (`m1_final`, `n_exchanges`).
  - **3D spin–orbit obliquity** (`track_obliquity`): Evolves the host spin axis in the planet's instantaneous orbital frame across both analytic quadrupole tilts and direct N-body encounters (`obliquity`).
  - **Binary perturbers** (`binary_fraction`): 2+2 REBOUND IAS15 scattering with log-uniform $a_{\text{bin}}$ and thermal $e_{\text{bin}}$, falling back to point-mass COM when $r_p / a_{\text{bin}}$ exceeds `tidal_threshold`.

- **`[evolution]` — Cluster Dynamics & Stellar Evolution**
  - **Time-evolving perturber IMF** (`evolving_perturber_imf`): Maps ZAMS perturbers through MS lifetimes and a WD/NS/BH Initial–Final Mass Relation with configurable natal-kick retention fractions.
  - **Radial diffusion & mass segregation** (`radial_diffusion`): Discrete-time Ornstein–Uhlenbeck mixing in $\mathrm{logit}(L)$ on the cluster relaxation timescale with mass-segregation drift toward the core for heavier hosts (`lagrange_final`).
  - **Host-star evolution** (`host_stellar_evolution`): MS $\to$ RGB/AGB radius expansion (engulfing close planets as `TD`) $\to$ adiabatic envelope mass loss ($a \to a\,m_{1,\text{old}}/m_{1,\text{rem}}$) onto a compact remnant.
  - **External cluster models (`TabulatedCluster`)**: Interpolates arbitrary `(lagrange, t)` grids (e.g., from CMC or MOCCA snapshots) natively on the C engine.

- **`[architecture]` — Planetary System Architecture**
  - **Giant-planet mass–radius distributions** (`sample_planet_mass`, `mass_radius_relation`): Power-law giant-planet mass function with per-planet baseline radius $R_{p,0}(m_2) \propto m_2^{\gamma_R}$.
  - **External FUV photoevaporation** (`photoevaporation`): Truncates initial semi-major axes as a function of initial cluster radius $r(t=0)$.
  - **Two-planet systems** (`companion_fraction`): 4-body flyby integrations (`star + 2 planets + perturber`), Gladman (1993) Hill-instability-triggered 3-body planet–planet scattering (`n_scatterings`, `companion_survived`), and quadrupole von Zeipel–Lidov–Kozai (ZLK) secular excitation with 1PN GR quenching (`enable_zlk`).

Example optional TOML blocks to enable extended physics:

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

## Engine

Simulations run on a compiled C99 engine (`hj/engine/`) linked directly against the installed REBOUND library (auto-compiled on first import via `cc`):

- **Work-stealing `pthread` pool:** Evolves each system from $t = 0$ to termination with densest core systems scheduled first, deterministic per-system `SplitMix64` RNG streams (thread-invariant across `n_jobs`), and one reused `reb_simulation` per worker thread.
- **Exact $O(1)$ & coupled adaptive tides:** Uses a precomputed cubic Hermite lookup table with Newton inversion for pure equilibrium tides (conserving $\alpha = a(1 - e^2)$ to machine precision), automatically switching to an adaptive Dormand–Prince 5(4) solver in $(u, \ln a, r_p)$ when chaotic tides, tidal inflation, or eccentric stellar tides are enabled.
- **Direct REBOUND C API:** Runs 3-body and 4-body IAS15 integrations in C with early exit on tidal disruption ($r_{12} < R_{\text{td}}$) and optional native 1PN GR / tidal `additional_forces`.

## Reproducing Wirth, Clarke & Winter (2025)

After publication, two fixes were made on `main`: commit `a507b65` corrected the perturber orbit mass parameter from `m1 + m2` to `m1 + m2 + m3`, and the RK2 tidal integrator was replaced with an exact $O(1)$ angular-momentum-conserving solver. Including `m3` strengthens gravitational focusing and shifts systems from NM to ION by ~12–13 pp in hybrid mode (~6.1 pp in analytic mode), while the headline hybrid HJ and TD rates remain statistically consistent with the published values (analytic HJ decreases by ~13%, from `0.0040` to `0.0035`).

`main` retains both fixes unconditionally. To reproduce the published Table 3 with the pre-`a507b65` mass parameter and RK2 tidal solver, check out the `wirth2025-published` branch:

```sh
git checkout wirth2025-published
hj run configs/47_tuc.toml --num-systems 500000
```
