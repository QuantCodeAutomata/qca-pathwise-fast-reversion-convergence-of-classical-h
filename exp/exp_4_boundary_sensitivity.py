"""Experiment 4: Boundary and sensitivity analysis across all scenarios.

Runs structural diagnostics, boundary-case verification, barrier option
pricing, and digital put term-structure calculations for each of the seven
named FEH model scenarios.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.feh import simulate_feh_path, invert_monotone_function, extract_ohlc, frh_close_process
from src.barrier import monte_carlo_barrier_prices
from src.cf_feh_frh import digital_put_forward_price
from src.diagnostics import (
    check_Y_nondecreasing,
    check_X_nondecreasing,
    check_ohlc_ordering,
    check_clock_moments,
    check_gamma_zero_bs,
    check_rho_minus_one_ohlc,
    check_rho_plus_one_ohlc,
)
from src.plotting import plot_scenario_comparison
from src.scenarios import get_all_scenarios

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

# Scenarios that are NOT the gamma=0 Black-Scholes degenerate limit
_DEGENERATE_NAMES = {"GAMMA_ZERO"}

T_EXPERIMENT = 0.08
DX = 0.001
SEED = 42
N_PATHS_BARRIER = 2000
N_PATHS_MOMENTS = 200


def _simulate_scenario(scenario, x_max: float, seed: int) -> dict:
    """Simulate one FEH path for a scenario; return path data dict."""
    return simulate_feh_path(scenario.to_params(), T=x_max, dx=DX, seed=seed)


def _clock_moment_samples(scenario, T: float, x_max: float, n_paths: int) -> np.ndarray:
    """Collect X_t samples from n_paths independent simulations."""
    samples = np.empty(n_paths)
    for i in range(n_paths):
        path = simulate_feh_path(scenario.to_params(), T=x_max, dx=DX, seed=SEED + i)
        X_t = invert_monotone_function(path["Y"], path["x_grid"], np.array([T]))
        samples[i] = X_t[0]
    return samples


def run_experiment() -> pd.DataFrame:
    """Run boundary sensitivity experiment; return summary DataFrame."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    scenarios = get_all_scenarios()
    x_max = max(T_EXPERIMENT * 5, 0.5)

    T_grid_dput = np.linspace(T_EXPERIMENT / 10.0, T_EXPERIMENT, 10)
    K_barrier_lower = np.linspace(0.85, 1.0, 8)   # relative to s, rescaled below
    K_barrier_upper = np.linspace(1.0, 1.15, 8)   # relative to s, rescaled below
    t_vals_ohlc = np.linspace(T_EXPERIMENT / 20.0, T_EXPERIMENT, 20)

    scenario_paths = {}  # for multi-panel plot
    summary_rows = []

    for sc in scenarios:
        name = sc.name
        params = sc.to_params()
        s = params["s"]
        print(f"\n--- Scenario: {name} ---")

        # ---- Single-path FEH simulation for structural diagnostics ----
        path = _simulate_scenario(sc, x_max, seed=SEED)
        Y = path["Y"]
        Z = path["Z"]
        x_grid = path["x_grid"]
        scenario_paths[name] = {"Y": Y, "Z": Z, "x_grid": x_grid}

        X_t = invert_monotone_function(Y, x_grid, np.linspace(0.0, T_EXPERIMENT, 100))
        ohlc = extract_ohlc(Y, Z, x_grid, t_vals_ohlc)

        y_ok = check_Y_nondecreasing(Y)
        x_ok = check_X_nondecreasing(X_t)
        ohlc_ok = check_ohlc_ordering(ohlc)
        print(f"  Y nondecreasing={y_ok}, X_t nondecreasing={x_ok}, OHLC ordering={ohlc_ok}")

        # ---- Clock moments (multi-path) ----
        X_samples = _clock_moment_samples(sc, T_EXPERIMENT, x_max, N_PATHS_MOMENTS)
        moments = check_clock_moments(X_samples, T_EXPERIMENT, params["gamma"])
        print(f"  E[X_T] empirical={moments['empirical_mean']:.4f} "
              f"(theory={moments['theoretical_mean']:.4f}), "
              f"Var empirical={moments['empirical_var']:.4f} "
              f"(theory={moments['theoretical_var']:.4f})")

        # ---- Boundary-specific checks ----
        gamma_zero_dev = np.nan
        rho_m1_ok = np.nan
        rho_p1_ok = np.nan

        if name == "GAMMA_ZERO":
            gamma_zero_dev = check_gamma_zero_bs(path, params, T_EXPERIMENT)
            print(f"  gamma=0 BS equivalence: max log-dev = {gamma_zero_dev:.2e}")

        if name == "RHO_MINUS_ONE":
            rho_m1_ok = check_rho_minus_one_ohlc(ohlc)
            print(f"  rho=-1 O==H check: {rho_m1_ok}")

        if name == "RHO_PLUS_ONE":
            rho_p1_ok = check_rho_plus_one_ohlc(ohlc)
            print(f"  rho=+1 O==L check: {rho_p1_ok}")

        # ---- Digital put prices at ATM ----
        dput_prices = [digital_put_forward_price(s, T, params) for T in T_grid_dput]
        dput_mean = float(np.mean(dput_prices))
        print(f"  Digital-put ATM mean over maturities: {dput_mean:.4f}")

        # ---- Barrier prices (non-degenerate scenarios) ----
        barrier_feh_st = np.nan
        barrier_frh_st = np.nan
        barrier_feh_nt = np.nan
        barrier_frh_nt = np.nan

        if name not in _DEGENERATE_NAMES:
            K_lo = K_barrier_lower * s
            K_hi = K_barrier_upper * s
            pf_st, pr_st = monte_carlo_barrier_prices(
                params, T_EXPERIMENT, K_lo, DX, N_PATHS_BARRIER, SEED,
                barrier_type="single_touch_lower",
            )
            pf_nt, pr_nt = monte_carlo_barrier_prices(
                params, T_EXPERIMENT, K_hi, DX, N_PATHS_BARRIER, SEED,
                barrier_type="no_touch_upper",
            )
            barrier_feh_st = float(np.mean(pf_st))
            barrier_frh_st = float(np.mean(pr_st))
            barrier_feh_nt = float(np.mean(pf_nt))
            barrier_frh_nt = float(np.mean(pr_nt))
            print(f"  Single-touch: FEH={barrier_feh_st:.4f}, FRH={barrier_frh_st:.4f}")
            print(f"  No-touch:     FEH={barrier_feh_nt:.4f}, FRH={barrier_frh_nt:.4f}")

        summary_rows.append({
            "scenario": name,
            "Y_nondecreasing": y_ok,
            "X_t_nondecreasing": x_ok,
            "ohlc_ok": ohlc_ok,
            "mean_X_T": moments["empirical_mean"],
            "var_X_T": moments["empirical_var"],
            "gamma_zero_bs_dev": gamma_zero_dev,
            "rho_m1_O_eq_H": rho_m1_ok,
            "rho_p1_O_eq_L": rho_p1_ok,
            "dput_atm_mean": dput_mean,
            "barrier_feh_st": barrier_feh_st,
            "barrier_frh_st": barrier_frh_st,
            "barrier_feh_nt": barrier_feh_nt,
            "barrier_frh_nt": barrier_frh_nt,
        })

    # ---- Multi-panel comparison plot ----
    plot_scenario_comparison(
        scenario_paths,
        save_path=os.path.join(RESULTS_DIR, "exp4_scenario_comparison.png"),
    )

    # ---- Save and return ----
    summary_df = pd.DataFrame(summary_rows)
    csv_path = os.path.join(RESULTS_DIR, "exp4_boundary_sensitivity.csv")
    summary_df.to_csv(csv_path, index=False)
    print(f"\n=== Experiment 4 complete — results saved to {csv_path} ===")

    return summary_df


if __name__ == "__main__":
    run_experiment()
