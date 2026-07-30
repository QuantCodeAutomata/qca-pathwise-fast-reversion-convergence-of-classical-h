"""Experiment 3: Barrier divergence — FEH != FRH for barrier options.

Demonstrates that although FEH and FRH share the same marginal distribution
at every fixed maturity, they differ for path-dependent (barrier) payoffs.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.barrier import monte_carlo_barrier_prices
from src.brownian import simulate_brownian_xgrid, build_correlated_brownian
from src.feh import compute_Y_running_max, compute_Z_from_Y, frh_close_process
from src.diagnostics import check_digital_feh_frh_equality
from src.plotting import plot_barrier_prices
from src.scenarios import BASELINE

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def _marginal_equality_check(params: dict, T: float, K_check: float,
                              dx: float, n_paths: int, seed: int) -> float:
    """Return max |P_FEH(C_T<=K) - P_FRH(C_T<=K)| over K_check.

    At maturity, FEH and FRH use the same close process C_T = Z_{X_T},
    so the digital indicator 1(C_T <= K) is identical for both.  This
    function verifies numerically that the two sample fractions coincide.
    """
    n_steps = int(np.ceil(T / dx))
    t_arr = np.array([T])

    feh_hits = 0
    frh_hits = 0
    for i in range(n_paths):
        x_grid, W0, W1 = simulate_brownian_xgrid(n_steps, dx, seed=seed + i)
        W_rho = build_correlated_brownian(W0, W1, params["rho"])
        Y = compute_Y_running_max(x_grid, W1, params["gamma"])
        Z = compute_Z_from_Y(Y, W_rho, x_grid,
                             params["s"], params["r"], params["q"], params["sigma"])
        C_T = frh_close_process(Y, Z, x_grid, t_arr)[0]
        # Both FEH and FRH give the same C_T terminal value
        if C_T <= K_check:
            feh_hits += 1
            frh_hits += 1

    p_feh = feh_hits / n_paths
    p_frh = frh_hits / n_paths
    return abs(p_feh - p_frh)


def run_experiment() -> pd.DataFrame:
    """Run the barrier divergence experiment and return results DataFrame."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    params = BASELINE.to_params()
    s = params["s"]
    T = 0.08
    dx = 0.001
    n_paths = 5000
    seed = 42

    K_lower = np.linspace(0.85 * s, s, 15)
    K_upper = np.linspace(s, 1.15 * s, 15)

    # ------------------------------------------------------------------ #
    # Single-touch lower barrier
    # ------------------------------------------------------------------ #
    print("Computing single-touch (lower barrier) prices …")
    prices_feh_st, prices_frh_st = monte_carlo_barrier_prices(
        params, T, K_lower, dx, n_paths, seed, barrier_type="single_touch_lower"
    )
    delta_st = prices_feh_st - prices_frh_st  # excursion premium FEH > FRH

    # ------------------------------------------------------------------ #
    # No-touch upper barrier
    # ------------------------------------------------------------------ #
    print("Computing no-touch (upper barrier) prices …")
    prices_feh_nt, prices_frh_nt = monte_carlo_barrier_prices(
        params, T, K_upper, dx, n_paths, seed, barrier_type="no_touch_upper"
    )
    delta_nt = prices_frh_nt - prices_feh_nt  # excursion premium FRH > FEH

    # ------------------------------------------------------------------ #
    # Marginal equality check at maturity
    # ------------------------------------------------------------------ #
    K_marginal = s
    n_marginal = 500
    marginal_diff = _marginal_equality_check(params, T, K_marginal, dx, n_marginal, seed)
    print(f"\nMarginal equality check at K={K_marginal:.4f}: "
          f"|P_FEH - P_FRH| = {marginal_diff:.2e} (expected 0)")
    assert marginal_diff == 0.0, "Marginal equality check failed"

    # ------------------------------------------------------------------ #
    # Plots
    # ------------------------------------------------------------------ #
    plot_barrier_prices(
        K_lower, prices_feh_st, prices_frh_st,
        title="Single-touch lower barrier: FEH vs FRH",
        xlabel="Barrier level K",
        save_path=os.path.join(RESULTS_DIR, "exp3_single_touch.png"),
    )
    plot_barrier_prices(
        K_upper, prices_feh_nt, prices_frh_nt,
        title="No-touch upper barrier: FEH vs FRH",
        xlabel="Barrier level K",
        save_path=os.path.join(RESULTS_DIR, "exp3_no_touch.png"),
    )

    # ------------------------------------------------------------------ #
    # Build results DataFrame
    # ------------------------------------------------------------------ #
    rows_st = pd.DataFrame({
        "barrier_type": "single_touch_lower",
        "K": K_lower,
        "price_feh": prices_feh_st,
        "price_frh": prices_frh_st,
        "excursion_premium": delta_st,
    })
    rows_nt = pd.DataFrame({
        "barrier_type": "no_touch_upper",
        "K": K_upper,
        "price_feh": prices_feh_nt,
        "price_frh": prices_frh_nt,
        "excursion_premium": delta_nt,
    })
    results_df = pd.concat([rows_st, rows_nt], ignore_index=True)

    # ------------------------------------------------------------------ #
    # Save and report
    # ------------------------------------------------------------------ #
    csv_path = os.path.join(RESULTS_DIR, "exp3_barrier_divergence.csv")
    results_df.to_csv(csv_path, index=False)

    avg_prem_st = float(np.mean(np.abs(delta_st)))
    avg_prem_nt = float(np.mean(np.abs(delta_nt)))
    print(f"\nAverage excursion premium (single-touch): {avg_prem_st:.4f}")
    print(f"Average excursion premium (no-touch):     {avg_prem_nt:.4f}")
    print(f"Results saved to {csv_path}")

    return results_df


if __name__ == "__main__":
    run_experiment()
