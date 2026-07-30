# Pathwise Fast-Reversion Convergence of Classical Heston to FEH

Implementation of four numerical experiments from the paper on Fast-Excursion Heston (FEH)
and Fast-Reversion Heston (FRH) models, verifying the pathwise convergence claim, vanilla-option
equivalence, barrier-option divergence, and boundary/parameter-sensitivity analysis.

## Repository Structure

```
├── data/                    # Data directory (simulation-based; no external downloads)
├── src/                     # Core library modules
│   ├── brownian.py          # Brownian motion simulation on cumulative-variance grid
│   ├── feh.py               # Fast-Excursion Heston (FEH) graph construction
│   ├── heston_random_ode.py # Classical Heston in random-ODE/inverse-ODE form
│   ├── cf_feh_frh.py        # Characteristic-function pricing (Lewis formula)
│   ├── barrier.py           # Single-touch / no-touch barrier event detection
│   ├── scenarios.py         # Scenario dataclass and NIG parameter inversion
│   ├── diagnostics.py       # Pathwise identity checks and moment validation
│   ├── graph_metrics.py     # Numerical graph-distance proxies
│   └── plotting.py          # All matplotlib visualisations
├── exp/                     # Experiment scripts
│   ├── exp_1_pathwise_convergence.py
│   ├── exp_2_vanilla_equivalence.py
│   ├── exp_3_barrier_divergence.py
│   └── exp_4_boundary_sensitivity.py
├── tests/                   # pytest test suite (43 tests)
├── results/                 # Output metrics, plots, and RESULTS.md
└── AGENTS.md                # Persistent agent memory
```

## Model Overview

### Fast-Excursion Heston (FEH)

Given independent Brownian motions W⁰, W¹ on a cumulative-variance grid xₙ = n·Δx:

- **Correlated driver:** W^ρ_x = √(1−ρ²) W⁰_x + ρ W¹_x
- **Stochastic clock (running max):** Y_x = max_{x'≤x}(x' − γ W¹_{x'})
- **Price parametrisation:** Z_x = s · exp((r−q)·Y_x + σ·W^ρ_x − ½σ²·x)
- **FEH graph:** Σ̂ = {(Z_{xₙ}, Y_{xₙ})} — interval-valued in price-time space

### Classical Heston (inverse-ODE form)

- **Drift function:** f(t, x) = a·(t − x + γ·W¹_x) + v
- **Implicit Euler inverse-ODE:** Y_{n+1} solved from a·u² + (b − a·Yₙ)·u − (b·Yₙ + Δx) = 0
  where b = a·(−x_{n+1} + γ·W¹_{n+1}) + v  
  Discriminant = (a·Yₙ + b)² + 4·a·Δx > 0 always → unconditionally stable

### FRH Characteristic Function

The log-discounted return N_T has characteristic exponent:

```
ζ_N(p) = −(σρ/γ)·i·p + (1/γ²)·[1 − √((1 − i·σργp)² + (σγ)²·(p² + ip))]
```

Vanilla calls priced via the Lewis formula; digital puts via the standard Fourier integral.

## Experiments

| ID | Title | Key Result |
|----|-------|-----------|
| exp_1 | Pathwise FEH convergence | Max vertical distance drops monotonically as a ↑ |
| exp_2 | Vanilla equivalence FEH = FRH | Lewis-formula call/digital prices match across scenarios |
| exp_3 | Barrier divergence FEH ≠ FRH | Excursion premium ~0–10 bp range for EURUSD-like params |
| exp_4 | Boundary & sensitivity analysis | γ=0 → Black-Scholes; ρ=±1 → one-sided excursions |

## Quick Start

```bash
# Install dependencies
pip install numpy scipy pandas matplotlib numba

# Run experiments
python exp/exp_1_pathwise_convergence.py
python exp/exp_2_vanilla_equivalence.py
python exp/exp_3_barrier_divergence.py
python exp/exp_4_boundary_sensitivity.py

# Run full test suite
pytest tests/ -v
```

## Parameters (Baseline EURUSD-like scenario)

| Symbol | Value | Description |
|--------|-------|-------------|
| s      | 1.16  | Initial spot |
| r      | 0.05  | Risk-free rate |
| q      | 0.02  | Dividend/foreign rate |
| σ      | 0.07  | Vol of log-return |
| ρ      | 0.05  | Brownian correlation |
| γ      | 0.20  | Vol-of-vol / excursion intensity |
| T      | 0.08  | Maturity (≈1 month) |

## Numerical Controls

| Parameter | Default | Description |
|-----------|---------|-------------|
| Δx        | 0.001   | Cumulative-variance grid spacing |
| ε         | 1e-8    | Denominator floor (explicit Euler only) |
| N_MC      | 8 000   | Monte Carlo paths (exp_3/exp_4) |
| seed      | 42      | Random seed |
| U_max     | 200     | Fourier cutoff (exp_2) |
| a ladder  | 10,30,100,300,1000 | Reversion speeds (exp_1) |
