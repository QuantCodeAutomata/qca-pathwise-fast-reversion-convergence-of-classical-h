# FEH/FRH Heston Experiments — Repository Notes

## Environment
- Python 3.12, NumPy 1.26.4, SciPy, pandas, matplotlib
- Use `np.trapz` (NOT `np.trapezoid`, added in NumPy 2.0)
- All source modules live in `/workspace/project/src/`

## Module Architecture

| Module | Purpose |
|---|---|
| `brownian.py` | Independent BM simulation + correlated-BM construction |
| `feh.py` | FEH clock Y, price process Z, OHLC extraction, FRH close |
| `heston_random_ode.py` | Heston stochastic clock via Euler ODE; compare with FEH |
| `cf_feh_frh.py` | Characteristic-function pricing (Lewis + Gil-Pelaez) |
| `graph_metrics.py` | Vertical distance / interval-containment metrics |
| `barrier.py` | Barrier event indicators + Monte Carlo pricer |
| `scenarios.py` | Named parameter sets (7 scenarios) as `Scenario` dataclasses |
| `diagnostics.py` | Structural & numerical validation checks |
| `plotting.py` | matplotlib figures (non-interactive, Agg backend safe) |

## Experiment and Test Modules

| File | Purpose |
|---|---|
| `exp/exp_1_pathwise_convergence.py` | Heston→FEH convergence as a→∞; pathwise overlay and graph-distance plots |
| `exp/exp_2_vanilla_equivalence.py` | FEH==FRH for vanilla options; Fourier vs MC cross-check + BS boundary |
| `exp/exp_3_barrier_divergence.py` | FEH≠FRH for barrier options; excursion premium measurement |
| `exp/exp_4_boundary_sensitivity.py` | All 7 scenarios: structural diagnostics + barrier + digital put pricing |
| `tests/test_brownian.py` | Shape, zeros, reproducibility, rho=±1/0 exact cases |
| `tests/test_feh.py` | Y monotone, Z>0, gamma=0 reduces to BM, OHLC, round-trip inversion, keys |
| `tests/test_cf_feh_frh.py` | Martingale, phi_T(0)=1, call positivity, digital (0,1), NIG params, BS boundary |
| `tests/test_barrier.py` | Trivial K≥s cases, marginal equality, in-range, monotone-in-K |
| `tests/test_scenarios.py` | BASELINE params, NIG validity, 7-scenario registry, dataclass fields |

### Running experiments and tests
```bash
cd /workspace/project
python -m pytest tests/               # 28 tests, ~0.5 s
python exp/exp_1_pathwise_convergence.py   # ~5 s
python exp/exp_2_vanilla_equivalence.py    # ~60 s (Fourier + 1000-path MC)
python exp/exp_3_barrier_divergence.py     # ~30 s (5000-path MC)
python exp/exp_4_boundary_sensitivity.py   # ~120 s (7 scenarios × 2000-path MC)
```

### Design notes for experiments
- `x_max = max(T * 5, 0.5)` is used as the parametric horizon so that Y safely exceeds T_plot=0.08 on every path (n_steps=500 at dx=0.001).
- Heston ODE uses `v=1.0` (long-run variance) so convergence to FEH is guaranteed as a→∞.
- All results (CSV + PNG) are written to `results/`.
- The rho=±1 OHLC diagnostic checks (`check_rho_minus_one_ohlc`, `check_rho_plus_one_ohlc`) may return False for coarse-grained bars due to discrete-grid effects; this is expected.

## Key Mathematical Relationships

### FEH clock
- `psi_x = x - gamma * W1_x`  (BM with drift 1)
- `Y_x = max_{x'<=x} psi_{x'}` (running maximum = stochastic clock)
- `X_t = inf{x : Y_x >= t}` (inverse = first hitting time of level t)
- `E[X_t] = t`, `Var[X_t] = gamma^2 * t`

### FEH price process
- `Z_x = s * exp((r-q)*Y_x + sigma*W_rho_x - 0.5*sigma^2*x)`
- FRH close: `C_t = Z_{X_t}` (log-linearly interpolated)

### Characteristic exponent
- `zeta_N(p) = -(sigma*rho/gamma)*1j*p + (1/gamma^2)*(1 - sqrt(D(p)))`
- `D(p) = (1 - 1j*sigma*rho*gamma*p)^2 + (sigma*gamma)^2*(p^2 + 1j*p)`
- At gamma=0: `zeta_N(p) → -0.5*sigma^2*(p^2 + 1j*p)` (BS limit)
- Martingale condition: `zeta_N(-1j) = 0` (always satisfied analytically)

### Heston inverse ODE
- `dY/dx = 1 / max(a*(Y-x+gamma*W1_x)+v, epsilon)`, `Y_0 = 0`
- As `a → ∞`, the Heston clock converges pathwise to the FEH clock

## Scenario Parameters

| Scenario | s | r | q | sigma | rho | gamma |
|---|---|---|---|---|---|---|
| BASELINE | 1.16 | 0.05 | 0.02 | 0.07 | 0.05 | 0.2 |
| NEG_CORR | 1.16 | 0.05 | 0.02 | 0.07 | -0.7 | 0.2 |
| NIG_IMPLIED | 1.0 | 0.05 | 0 | ~0.0043 | ~0.163 | ~0.048 |
| RHO_MINUS_ONE | 1.16 | 0.05 | 0.02 | 0.07 | -1.0 | 0.2 |
| RHO_PLUS_ONE | 1.16 | 0.05 | 0.02 | 0.07 | +1.0 | 0.2 |
| GAMMA_ZERO | 1.16 | 0.05 | 0.02 | 0.07 | 0.05 | 0.0 |
| GAMMA_LARGE | 1.16 | 0.05 | 0.02 | 0.07 | 0.05 | 2.0 |

NIG params: alpha=40, beta=6, delta_NIG=11.

## Numerical Notes
- `invert_monotone_function` uses `np.searchsorted` + linear interpolation
- `extract_ohlc` computes O/H/L/C over the x-slice [X_{t-1}, X_t]
- CF integration: Lewis formula (calls) and Gil-Pelaez (digital puts)
- Barrier MC: FEH uses the full (Y,Z) path; FRH uses the close process C_t
- `_invert_to_indices` (internal feh.py helper) used by graph_metrics.py
