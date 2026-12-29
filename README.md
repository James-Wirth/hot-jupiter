# hot-jupiter

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
![CI](https://github.com/James-Wirth/hot-jupiter/actions/workflows/ci.yml/badge.svg)

> This repository accompanies the paper:<br />
> **"Hot Jupiter formation in dense stellar clusters: A Monte Carlo model applied to 47 Tucanae"**<br />
> James A. Wirth, Cathie J. Clarke, Andrew J. Winter. *Monthly Notices of the Royal Astronomical Society, 2025.*<br />
> [DOI](https://doi.org/10.1093/mnras/staf1325) | [arXiv](https://arxiv.org/abs/2508.08406)

**hot-jupiter** is a Monte-Carlo simulation package for studying Hot Jupiter formation in dense globular clusters via high-eccentricity migration. We have used the [REBOUND](https://github.com/hannorein/rebound) code with the IAS15 numerical integrator to simulate the dynamical evolution of planetary systems due to stellar perturbations over Gyr timescales.

The eccentricity of a planetary system can be perturbed by stellar flybys. At sufficiently high eccentricity, the planet may pass sufficiently close to its host star for tidal torques to rapidly circularize the orbit, leading to the formation of a Hot Jupiter. Analytic expressions for the eccentricity excitation were derived by [Heggie & Rasio (1996), *The effect of encounters on the eccentricity of binaries in clusters*](https://doi.org/10.1093/mnras/282.3.1064), but these hold only in the tidal and slow regime, neglecting terms higher than quadrupole in the multipole expansion for the perturbing force. We have introduced an efficient hybrid scheme for computing the eccentricity diffusion, whereby direct N-body simulations of the encounter are performed only in regimes where the analytic expressions are invalid.

<br />
<p align="center">
  <img src="https://github.com/user-attachments/files/21801314/show_paths_mnras.pdf" alt="Simulation Results" width="80%" /><br />
  <sub><em>Example: The phase-space paths for a sample of Hot Jupiter (HJ), Warm Jupiter (WJ),<br />
  Tidal Disruption (TD) and No-Migration (NM) outcomes.</em></sub>
</p>
<br />

The final states of planetary systems are categorized into five unique outcomes: Ionisation (ION), Tidal Disruption (TD), Hot Jupiter formation (HJ), Warm Jupiter formation (WJ) and No Migration (NM).

## Installation

```bash
git clone https://github.com/James-Wirth/hot-jupiter.git
cd hot-jupiter
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Configuration

All config can be specified in TOML files. Please refer to the example: [configs/example.toml](configs/example.toml). 

```bash
cp configs/example.toml configs/local/my_cluster.toml
hj show-config configs/local/my_cluster.toml
```

## Usage

### Command Line

Run a single simulation batch:

```bash
hj run configs/example.toml --num-systems 1000 --seed 42 --n-jobs 4
```

Run a paired comparison:

```bash
hj paired configs/example.toml --output data/studies/example_paired --replicates 8 --systems 256 --jobs 4 --resume
```

### Python API

Load and run an experiment directly from a TOML file:

```python
from hj import ExperimentConfig, HJModel

cfg = ExperimentConfig.from_toml("configs/example.toml")
model = HJModel.from_config(cfg)
model.run_config(cfg)
```

Or construct manually:

```python
from hj import HJModel, IMFConfig, ModelConfig, NumericalSettings, Plummer

cluster = Plummer(
    N0=1.0e6,
    R0=2.0,
    A=5.0e-4,
    M_avg=0.6,
    M0=8.0e5,
    M1=5.0e5,
    T_AGE=10_000.0,
    r_max=100.0,
)

config = ModelConfig(
    imf=IMFConfig(
        m_min=0.08, 
        m_br=0.5, 
        m_max=50.0, 
        alpha1=-1.3, 
        alpha2=-2.3
    ),
    numerics=NumericalSettings(
        encounter_xi=1e-4, 
        ias15_epsilon=1e-9
    ),
)

model = HJModel(name="example_cluster_hybrid", base_dir="data")
model.run(
    time=10_000.0,  # Myr
    num_systems=1_000,
    cluster=cluster,
    config=config,
    hybrid_switch=True,
    seed=42,
    n_jobs=4,
)
```

## Results

Compute outcome probabilities for the whole cluster (or a radial selection):

```python
probabilities = model.results.compute_outcome_probabilities()
core_probabilities = model.results.compute_outcome_probabilities(r_range=(0.0, 0.5))
print(f"HJ fraction: {probabilities['HJ']:.3%}")
```

Plot the final states in the phase plane:

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 4))
model.results.plot_phase_plane(ax)
ax.set_xlabel(r"$a$ / au")
ax.legend(frameon=False)
fig.tight_layout()
plt.show()
```
