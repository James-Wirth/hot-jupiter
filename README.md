# hot-jupiter (`wirth2025-published`)

Frozen reproduction branch for:

> **"Hot Jupiter formation in dense stellar clusters: A Monte Carlo model applied to 47 Tucanae"**
> James A. Wirth, Cathie J. Clarke, Andrew J. Winter. *MNRAS*, 542, 1761 (2025).
> [DOI](https://doi.org/10.1093/mnras/staf1325) | [arXiv](https://arxiv.org/abs/2508.08406)

This branch pins the C99 engine with the published model settings — the pre-`a507b65` perturber orbit mass (`m1 + m2`), adaptive RK2 tides, and `ias15_epsilon = 1e-9` — to reproduce Table 3 of the paper. For ongoing development and post-publication fixes (`m1 + m2 + m3`, exact $O(1)$ tides, and extended physics), use [`main`](https://github.com/James-Wirth/hot-jupiter/tree/main).

## Installation

```sh
git clone -b wirth2025-published https://github.com/James-Wirth/hot-jupiter.git
cd hot-jupiter

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Reproducing Table 3 (47 Tucanae)

Hybrid mode ($N = 500{,}000$):

```sh
hj run configs/47_tuc.toml --num-systems 500000
```

Analytic baseline ($N = 500{,}000$):

```sh
hj run configs/47_tuc.toml --num-systems 500000 --no-hybrid
```
