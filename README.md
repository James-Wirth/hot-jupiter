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

## Engine

Simulations run on a compiled C99 engine (`hj/engine/`) linked directly against the installed REBOUND library (auto-compiled on first import via `cc`):

- **Work-stealing `pthread` pool:** Evolves each system from $t = 0$ to termination with densest core systems scheduled first and one reused `reb_simulation` per worker thread.
- **Exact $O(1)$ equilibrium tides:** Exploits the angular-momentum invariant $\alpha = a(1 - e^2)$ via a precomputed cubic Hermite lookup table with Newton inversion, conserving $a(1 - e^2)$ to machine precision.
- **Direct REBOUND C API:** Runs IAS15 in C with early exit on tidal disruption ($r_{12} < R_{\text{td}}$).

## Reproducing Wirth, Clarke & Winter (2025)

After publication, two fixes were made on `main`: commit `a507b65` corrected the perturber orbit mass parameter from `m1 + m2` to `m1 + m2 + m3`, and the RK2 tidal integrator was replaced with an exact $O(1)$ angular-momentum-conserving solver. Including `m3` strengthens gravitational focusing and shifts systems from NM to ION by ~12–13 pp in hybrid mode (~6.1 pp in analytic mode), while the headline hybrid HJ and TD rates remain statistically consistent with the published values (analytic HJ decreases by ~13%, from `0.0040` to `0.0035`).

`main` retains both fixes unconditionally. To reproduce the published Table 3 with the pre-`a507b65` mass parameter and RK2 tidal solver, check out the `wirth2025-published` branch:

```sh
git checkout wirth2025-published
hj run configs/47_tuc.toml --num-systems 500000
```
