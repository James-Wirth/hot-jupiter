# Physics Model & Extended Modules

`hot-jupiter` evolves an ensemble of cold-Jupiter planetary systems in a dense stellar cluster over Gyr timescales. Each system experiences stochastic stellar flybys interleaved with tidal orbital evolution until it reaches a terminal outcome (`HJ`, `WJ`, `TD`, `ION`) or the cluster age (`NM`).

All extended physics modules are **opt-in** via optional TOML sections (`[tides]`, `[encounters]`, `[evolution]`, `[architecture]`) and default to off, so baseline configurations (such as [configs/47_tuc.toml](../configs/47_tuc.toml)) run on the exact $O(1)$ equilibrium-tide path with zero overhead.

---

## Baseline Hybrid Model

### Encounter Scheme
Stellar flybys perturb the planetary eccentricity $e$ and semi-major axis $a$. In the tidal and slow regime ($r_p / a > \text{tidal\_threshold}$ and $t_{\text{int}} / t_{\text{per}} > \text{slow\_threshold}$), `hot-jupiter` evaluates the quadrupole secular eccentricity change analytically following [Heggie & Rasio (1996)](https://doi.org/10.1093/mnras/282.3.1064). Outside this validity domain, the engine switches automatically to a direct 3-body (or 4-body, for binaries or two-planet systems) N-body integration using the REBOUND IAS15 integrator via its C API.

### Equilibrium Tides
Between encounters, high-eccentricity orbits undergo constant-time-lag planetary equilibrium tides (Hut 1981). In the baseline model, orbital angular momentum $\alpha = a(1 - e^2)$ is conserved to machine precision via a precomputed cubic Hermite lookup table with Newton inversion.

---

## `[cluster]` — Cluster Structural Profiles

`hot-jupiter` supports four built-in cluster profiles selectable via `[cluster] type = ...` in TOML, plus arbitrary external snapshot grids via `hj.TabulatedCluster`:

| `type` | Class | Description |
| :--- | :--- | :--- |
| `"plummer"` (default) | `hj.Plummer` | Time-expanding Plummer sphere with analytic C kernel |
| `"king"` | `hj.King` | Michie–King (1966) lowered isothermal sphere ($W_0$, $r_c$, true tidal radius $r_t$) with optional core-collapse/post-collapse $W_0(t)$ evolution |
| `"eff"` | `hj.EFF` | Elson–Fall–Freeman (1987) profile $\rho \propto (1 + r^2/a^2)^{-(\gamma+1)/2}$ ($\gamma > 2$; Plummer is $\gamma = 4$) with optional gas-expulsion expansion |
| `"dehnen"` | `hj.Dehnen` | Dehnen (1993) cuspy profile $\rho \propto r^{-\gamma}(r + a)^{\gamma-4}$ ($0 \le \gamma < 3$; Hernquist $\gamma = 1$, Jaffe $\gamma = 2$) with analytic C kernel |

---

## `[tides]` — Tidal & Dissipation Physics

When any extended tidal mechanism is enabled, the engine switches from the $O(1)$ equilibrium-tide table to an adaptive Dormand–Prince 5(4) ODE solver in $(u, \ln a, R_p, \Omega_*, \psi)$ where $u = \ln(e / \sqrt{1 - e^2})$.

| Option | Default | Description |
| :--- | :--- | :--- |
| `chaotic_tides` | `false` | Diffusive/chaotic $l = m = 2$ $f$-mode tidal dissipation (Vick, Lai & Anderson 2019; Wu 2018) |
| `fmode_omega_tilde` | `1.22` | Dimensionless $f$-mode frequency $\tilde{\omega}_f$ |
| `fmode_overlap_q` | `0.56` | $f$-mode tidal overlap integral $Q_{22}$ |
| `chaotic_threshold` | `1.0` | Mode phase-shift chaos threshold $\Delta\hat{P}$ |
| `tidal_inflation` | `false` | Coupled tidal heating and Kelvin–Helmholtz cooling of planetary radius $R_p(t)$ (Rozner et al. 2022) |
| `inflation_efficiency` | `0.1` | Fraction of dissipated tidal energy deposited into the planetary interior |
| `cooling_time_myr` | `500.0` | Kelvin–Helmholtz cooling timescale (Myr) |
| `binding_kappa` | `0.75` | Structural binding-energy factor |
| `max_radius_factor` | `3.0` | Upper cap on $R_p / R_{p,0}$ |
| `stellar_tides` | `false` | Host-star tidal dissipation driving post-circularisation inspiral (Goldreich & Soter 1966; Hut 1981) |
| `stellar_q_prime` | `1e6` | Modified stellar tidal quality factor $Q'_*$ (cool stars below Kraft break) |
| `stellar_radius_exp` | `0.8` | Main-sequence mass–radius exponent ($R_* \propto M_*^{\beta}$) |
| `coupled_stellar_spin` | `false` | Coupled host-star spin $\Omega_*(t)$, Skumanich braking, Kraft-break $Q'_*$, and tidal obliquity damping |
| `initial_spin_period_days` | `5.0` | Initial host-star rotation period (days) |
| `magnetic_braking_alpha` | `1.36e-8` | Skumanich braking coefficient $\alpha_{\text{mb}}$ ($\text{yr}^2\,\text{rad}^{-2}\,\text{Myr}^{-1}$, active for $M_* < M_{\text{Kraft}}$) |
| `kraft_mass_msun` | `1.3` | Kraft-break stellar mass separating cool convective and hot radiative hosts ($M_\odot$) |
| `hot_star_q_prime` | `1e8` | Modified tidal quality factor $Q'_*$ for hot stars ($M_* \ge M_{\text{Kraft}}$) |
| `stellar_gyration` | `0.07` | Stellar gyration constant $k_*$ in $I_* = k_* M_* R_*^2$ |
| `encounter_gr` | `false` | COM-conserving 1PN General Relativity inside REBOUND IAS15 encounters |
| `encounter_tides` | `false` | 3D Hut (1981) tidal forces inside REBOUND IAS15 encounters |

### Physical Details
- **Chaotic $f$-mode tides (`chaotic_tides`):** Gas giants driven to extreme eccentricities ($q \lesssim 4\,R_{\text{td}}$) excite internal $l = m = 2$ $f$-mode oscillations whose phase randomizes across successive pericentre passages. Above the chaos threshold $\Delta\hat{P} \ge \text{chaotic\_threshold}$, orbital energy dissipates orders of magnitude faster than equilibrium tides, self-quenching back into equilibrium circularisation once $a$ shrinks.
- **Tidal inflation (`tidal_inflation`):** Couples tidal energy deposition to Kelvin–Helmholtz cooling of $R_p(t)$. Inflation accelerates circularisation ($\propto R_p^5$) while simultaneously expanding the tidal disruption radius $R_{\text{td}}(R_p)$, introducing a physical competition between rapid migration and inflation-induced tidal disruption.
- **Stellar tides & coupled spin/obliquity (`stellar_tides`, `coupled_stellar_spin`):** Tides raised on the host star exchange angular momentum with the orbit. With `coupled_stellar_spin = true`, host-star rotation $\Omega_*(t)$ evolves under Skumanich magnetic braking ($\dot{\Omega}_* = -\alpha_{\text{mb}}\Omega_*^3$ for cool stars below `kraft_mass_msun`) and Hut (1981) spin–orbit torques—capturing outward migration around young fast rotators ($P_{\text{orb}} > P_{\text{rot}}$), inward inspiral once the star spins down, and tidal obliquity realignment across the Kraft break.
- **In-encounter forces (`encounter_gr`, `encounter_tides`):** For close, slow flybys, adds COM-conserving 1PN relativistic precession and 3D Hut (1981) tidal dissipation directly as native C `additional_forces` during the REBOUND IAS15 integration.

---

## `[encounters]` — Encounter & Scattering Physics

| Option | Default | Description |
| :--- | :--- | :--- |
| `flux_weighted_sampling` | `false` | Adaptive $r_{p,\max}(a)$ with exact velocity- and gravitational-focusing-weighted encounter rates |
| `r_p_max_over_a` | `25.0` | Adaptive pericentre cutoff ratio $r_{p,\max} / a$ |
| `r_p_max_floor_au` | `10.0` | Minimum $r_{p,\max}$ (au) |
| `r_p_max_cap_au` | `500.0` | Maximum $r_{p,\max}$ (au) |
| `allow_exchange` | `false` | Allow planet capture/exchange onto the perturbing star (`m1_final`, `n_exchanges`) |
| `track_obliquity` | `false` | Evolve 3D spin–orbit obliquity $\psi$ across analytic tilts and N-body encounters |
| `binary_fraction` | `0.0` | Fraction of perturbers modeled as stellar binaries (2+2 IAS15 scattering) |
| `binary_a_min_au` | `0.05` | Minimum binary semi-major axis (au) |
| `binary_a_max_au` | `20.0` | Maximum binary semi-major axis (au) |
| `binary_q_min` | `0.1` | Minimum binary mass ratio $q = m_{3b} / m_{3a}$ |

### Physical Details
- **Flux-weighted sampling (`flux_weighted_sampling`):** Replaces the fixed-$b_{\max}$ unweighted Maxwellian draw with an adaptive pericentre cutoff $r_{p,\max}(a)$ and exact focusing-weighted encounter rates ($\Theta = G\bar{m}_{\text{tot}} / (r_{p,\max}\sigma_{\text{rel}}^2)$), sampling $v_\infty$ rejection-free from the exact two-component $\text{Gamma}(2)/\text{Exp}(1)$ flux mixture.
- **Exchange & obliquity (`allow_exchange`, `track_obliquity`):** Close encounters can transfer a planet onto the passing star rather than ejecting it (`allow_exchange`), and tilt the planetary orbital plane relative to the host star's spin axis (`track_obliquity`), evolving the 3D spin–orbit obliquity $\psi$ across both analytic quadrupole tilts and direct N-body integrations.
- **Binary perturbers (`binary_fraction > 0`):** Introduces stellar binary perturbers with log-uniform $a_{\text{bin}}$ and thermal $e_{\text{bin}}$ integrated via 2+2 IAS15 scattering, automatically falling back to the point-mass COM approximation whenever $r_p / a_{\text{bin}}$ exceeds `tidal_threshold`.

---

## `[evolution]` — Cluster Dynamics & Stellar Evolution

| Option | Default | Description |
| :--- | :--- | :--- |
| `evolving_perturber_imf` | `false` | Time-dependent perturber masses via MS lifetimes and WD/NS/BH IFMR |
| `segregated_perturber_imf` | `false` | Multi-mass radially segregated perturber IMF $p(m_3 \mid L, t)$ (5 species: low/high-mass MS, WDs, NSs, BHs) |
| `ns_retention_fraction` | `0.1` | Cluster retention fraction for neutron stars after natal kicks |
| `bh_retention_fraction` | `0.25` | Cluster retention fraction for black holes after natal kicks |
| `radial_diffusion` | `false` | Two-body relaxation radial mixing and mass segregation in Lagrangian radius |
| `relaxation_time_myr` | `3500.0` | Half-mass relaxation timescale (Myr) |
| `mass_segregation_strength` | `0.5` | Mass-segregation drift coefficient (shared by host diffusion and segregated perturber IMF) |
| `host_stellar_evolution` | `false` | Host RGB/AGB expansion (engulfment as `TD`) and adiabatic WD mass loss |
| `rgb_max_radius_au` | `0.5` | Maximum RGB/AGB stellar radius (au) |
| `cluster_escape` | `false` | Enable escape to the Galactic field (flybys cease while internal physics continues) |
| `evaporation_time_myr` | `0.0` | Exponential cluster evaporation timescale (Myr; `0.0` disables) |
| `cluster_dissolution_myr` | `0.0` | Complete cluster dissolution epoch (Myr; `0.0` disables) |
| `escape_lagrange` | `0.95` | Lagrangian mass fraction boundary for diffusive tidal escape |
| `cluster_tide_secular` | `false` | Smooth cluster-potential tidal secular oscillations (Hamilton & Rafikov 2019) |
| `cluster_tide_gamma` | `0.35` | Cluster tidal potential shape parameter $\Gamma \in (0, 1]$ (Kozai–Lidov active for $\Gamma > 0.2$) |

### Physical Details
- **Evolving & segregated perturber IMF (`evolving_perturber_imf`, `segregated_perturber_imf`):** Maps zero-age main-sequence perturber draws through main-sequence lifetimes and a white dwarf / neutron star / black hole initial–final mass relation with configurable natal-kick retention fractions. With `segregated_perturber_imf = true`, the perturber population is decomposed into five physical components (low-mass MS, high-mass MS, WDs, NSs, BHs) whose local weights vary with Lagrangian radius via $z_k = -\beta_{\text{seg}} \ln(\bar{m}_k / m_{\text{avg}})$, concentrating heavy dark remnants in the core and low-mass stars in the halo.
- **Cluster-tide secular dynamics (`cluster_tide_secular`):** Models the continuous quadrupole tidal torque from the smooth cluster gravitational potential between discrete flybys following Hamilton & Rafikov (2019), exciting Kozai–Lidov-like eccentricity oscillations ($e_{\max} = \sqrt{1 - \frac{10\Gamma}{1 + 5\Gamma}(1 - e^2)\cos^2 i_{\text{cl}}}$ for $\Gamma > 0.2$) on wide orbits with 1PN GR apsidal precession quenching.
- **Radial diffusion (`radial_diffusion`):** Mixes each planetary system radially via an exact discrete-time Ornstein–Uhlenbeck process in $\mathrm{logit}(L)$ on the relaxation timescale, with mass-segregation drift pulling heavier hosts toward the dense core and lighter hosts outward (`lagrange_final`).
- **Cluster escape & field transition (`cluster_escape`):** Systems that evaporate (`evaporation_time_myr`), diffuse past `escape_lagrange`, or survive to open-cluster dissolution (`cluster_dissolution_myr`) escape into the Galactic field (`escaped`, `escape_time`): stellar flybys cease while internal tides, spin/obliquity damping, ZLK, and host-star evolution continue to `time_myr`.
- **Host stellar evolution (`host_stellar_evolution`):** Tracks post-main-sequence RGB/AGB radius expansion—engulfing close planets as `TD`—followed by adiabatic envelope mass loss ($a \to a\,m_{1,\text{old}} / m_{1,\text{rem}}$) onto a compact remnant.
- **Tabulated cluster profiles (`hj.TabulatedCluster`):** Beyond the built-in Plummer, King, EFF, and Dehnen models, `TabulatedCluster` ingests arbitrary `(lagrange, t)` structural grids (e.g., from CMC or MOCCA snapshots) directly into the C engine.

---

## `[architecture]` — Planetary System Architecture

| Option | Default | Description |
| :--- | :--- | :--- |
| `sample_planet_mass` | `false` | Draw planet masses from a power-law giant-planet mass function (Cumming et al. 2008) |
| `mass_min_msun` | `3e-4` | Minimum planet mass ($M_\odot$, $\approx 0.3\,M_J$) |
| `mass_max_msun` | `1e-2` | Maximum planet mass ($M_\odot$, $\approx 10\,M_J$) |
| `mass_slope` | `-1.31` | Power-law slope $dN/dm_p \propto m_p^{\alpha}$ |
| `mass_radius_relation` | `false` | Per-planet baseline radius $R_{p,0}(m_p) \propto m_p^{\gamma_R}$ (Chen & Kipping 2017) |
| `radius_mass_exp` | `-0.04` | Mass–radius exponent $\gamma_R$ |
| `photoevaporation` | `false` | External FUV disk truncation of initial $a$ as a function of initial cluster radius $r(t = 0)$ |
| `evap_r_ref_pc` | `1.0` | Reference cluster radius (pc) |
| `evap_a_trunc_ref_au` | `10.0` | Truncation semi-major axis at `evap_r_ref_pc` (au) |
| `evap_trunc_power` | `0.5` | Radial scaling exponent for disk truncation |
| `companion_fraction` | `0.0` | Fraction of systems initialized with an outer giant companion |
| `companion_a_ratio_min` | `2.5` | Minimum outer-to-inner semi-major axis ratio $a_2 / a_1$ |
| `companion_a_ratio_max` | `6.0` | Maximum outer-to-inner semi-major axis ratio $a_2 / a_1$ |
| `scattering_orbits` | `200` | Integration duration (inner orbits) for triggered 3-body planet–planet scattering |
| `enable_zlk` | `true` | Quadrupole von Zeipel–Lidov–Kozai secular excitation with 1PN GR quenching |
| `gas_disk_damping` | `false` | Early protoplanetary gas-disk eccentricity damping & Type II migration ($t < t_{\text{disk}}$) |
| `disk_lifetime_myr` | `5.0` | Protoplanetary gas-disk dispersal time $t_{\text{disk}}$ (Myr) |
| `disk_tau_e_myr` | `0.1` | Gas-disk eccentricity damping timescale $\tau_e$ (Myr) |
| `disk_tau_a_myr` | `3.0` | Type II inward migration timescale $\tau_a$ (Myr; `0.0` disables migration) |
| `disk_inner_edge_au` | `0.05` | Inner magnetospheric cavity stopping radius for Type II migration (au) |
| `planetary_mass_loss` | `false` | Energy-limited XUV photoevaporation & partial Roche-lobe overflow (`m2_final`) |
| `xuv_efficiency` | `0.1` | XUV photoevaporation efficiency $\varepsilon_{\text{XUV}}$ (Owen & Wu 2013) |
| `xuv_sat_time_myr` | `100.0` | Stellar XUV saturation epoch $t_{\text{sat}}$ (Myr; Ribas et al. 2005) |
| `rlof_factor` | `2.0` | Partial RLOF grazing onset ($R_{\text{td}} \le q < \text{rlof\_factor}\cdot R_{\text{td}}$) |
| `rlof_timescale_myr` | `10.0` | Envelope-stripping timescale at $q = R_{\text{td}}$ (Myr) |
| `core_mass_msun` | `3e-5` | Rocky/icy core mass floor ($\approx 10\,M_\oplus$) halting envelope stripping |

### Physical Details
- **Mass spectrum & photoevaporation (`sample_planet_mass`, `mass_radius_relation`, `photoevaporation`):** Draws giant-planet masses from a power-law distribution with mass-dependent baseline radii, and truncates the initial semi-major axis distribution near the cluster core to reflect early external FUV disk dispersal.
- **Early gas-disk damping & migration (`gas_disk_damping`):** During $t < t_{\text{disk}}$, applies exponential eccentricity damping ($\tau_e$) and Type II inward migration ($\tau_a$, halted at `disk_inner_edge_au`) between early cluster flybys, modeling the competition between early dynamical perturbations and disk re-circularisation in young massive clusters.
- **Planetary mass loss (`planetary_mass_loss`):** Evolves planet mass (`m2_final`) and radius via exact analytical XUV photoevaporation fluence (saturated for $t \le t_{\text{sat}}$, decaying as $t^{-1.23}$ thereafter) plus partial Roche-lobe overflow for grazing orbits ($1 \le q / R_{\text{td}} < \text{rlof\_factor}$), smoothly stripping close-in or grazing Hot Jupiters toward Hot Neptunes and bare cores (`core_mass_msun`).
- **Two-planet dynamics (`companion_fraction > 0`):** Initializes an outer giant companion, unlocking two dynamical amplifiers of high-eccentricity migration: 4-body flyby integrations (`star + 2 planets + perturber`) that can trigger Gladman (1993) Hill instability and immediate 3-body planet–planet scattering (`n_scatterings`, `companion_survived`), and flyby-tilted quadrupole von Zeipel–Lidov–Kozai (ZLK) secular eccentricity excitation with 1PN GR quenching (`enable_zlk`).
