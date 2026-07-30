"""Experiment 1: Pathwise convergence of classical Heston to FEH.

Demonstrates that as the mean-reversion speed a increases, the Heston
stochastic clock converges pathwise to the FEH clock, and the Heston close
process converges to the FEH price process graph.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.feh import simulate_feh_path, invert_monotone_function, extract_ohlc
from src.heston_random_ode import solve_inverse_ode, build_Z_heston_parametric, compose_close_process
from src.brownian import build_correlated_brownian
from src.graph_metrics import compute_graph_distances
from src.diagnostics import check_Y_nondecreasing, check_X_nondecreasing, check_ohlc_ordering
from src.plotting import plot_convergence_study, plot_pathwise_convergence

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

BASELINE_PARAMS = {
    "s": 1.16,
    "r": 0.05,
    "q": 0.02,
    "sigma": 0.07,
    "rho": 0.05,
    "gamma": 0.2,
}


def run_experiment() -> pd.DataFrame:
    """Run the pathwise convergence experiment and return metrics DataFrame."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    params = BASELINE_PARAMS
    dx = 0.001
    T_plot = 0.08
    epsilon = 1e-8
    seed = 42
    a_ladder = [10, 30, 100, 300, 1000]
    v_heston = 1.0  # long-run variance term for Heston ODE

    # Use x_max large enough so Y reaches T_plot with safety buffer
    x_max = max(T_plot * 5, 0.5)

    # --- Simulate FEH path on the full x-grid ---
    feh_data = simulate_feh_path(params, T=x_max, dx=dx, seed=seed)
    x_grid = feh_data["x_grid"]
    W1 = feh_data["W1"]
    W_rho = feh_data["W_rho"]
    Y_feh = feh_data["Y"]
    Z_feh = feh_data["Z"]

    # --- Validate FEH path ---
    t_grid_val = np.linspace(0.0, T_plot, 100)
    X_t_feh = invert_monotone_function(Y_feh, x_grid, t_grid_val)
    t_vals_ohlc = np.linspace(T_plot / 20.0, T_plot, 20)
    ohlc_feh = extract_ohlc(Y_feh, Z_feh, x_grid, t_vals_ohlc)

    assert check_Y_nondecreasing(Y_feh), "FEH clock Y is not nondecreasing"
    assert check_X_nondecreasing(X_t_feh), "FEH inverse clock X_t is not nondecreasing"
    assert check_ohlc_ordering(ohlc_feh), "FEH OHLC ordering violated"

    # --- Simulate Heston paths for each a, using same W1, W_rho ---
    # Use the unconditionally stable implicit Euler scheme so that large-a paths
    # do not blow up due to Euler stiffness (a*dx >> 1 regime).
    heston_paths = {}
    for a in a_ladder:
        Y_h = solve_inverse_ode(a, v_heston, params["gamma"], W1, x_grid,
                                epsilon=epsilon, use_implicit=True)
        Z_h = build_Z_heston_parametric(Y_h, W_rho, x_grid,
                                        params["s"], params["r"], params["q"], params["sigma"])
        t_grid_h = np.linspace(0.0, T_plot, 300)
        S_t_h = compose_close_process(Y_h, Z_h, x_grid, t_grid_h)

        heston_paths[a] = {
            "Y": Y_h,
            "Z": Z_h,
            "x_grid": x_grid,
            "t_grid": t_grid_h,
            "S_t": S_t_h,
        }

    # --- Compute graph distances ---
    distances_df = compute_graph_distances(a_ladder, heston_paths, feh_data, T_plot)

    # --- Plots ---
    plot_convergence_study(
        distances_df,
        save_path=os.path.join(RESULTS_DIR, "exp1_convergence_study.png"),
    )
    plot_pathwise_convergence(
        feh_data,
        heston_paths,
        a_ladder,
        T_plot,
        save_path=os.path.join(RESULTS_DIR, "exp1_pathwise_overlay.png"),
    )

    # --- Save CSV ---
    csv_path = os.path.join(RESULTS_DIR, "exp1_convergence_metrics.csv")
    distances_df.to_csv(csv_path, index=False)

    # --- Print summary ---
    print("=== Experiment 1: Pathwise Convergence ===")
    print(f"FEH validation: Y nondecreasing={check_Y_nondecreasing(Y_feh)}, "
          f"X_t nondecreasing={check_X_nondecreasing(X_t_feh)}, "
          f"OHLC ordering={check_ohlc_ordering(ohlc_feh)}")
    print(distances_df.to_string(index=False))
    print(f"Results saved to {csv_path}")

    return distances_df


if __name__ == "__main__":
    run_experiment()
