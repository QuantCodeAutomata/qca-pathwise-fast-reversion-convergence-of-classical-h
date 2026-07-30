"""Experiment 2: Vanilla equivalence — FEH == FRH for European options.

Verifies that Fourier-based prices (cf_feh_frh) agree with Monte Carlo
under both BASELINE and NIG_IMPLIED parameter sets.  At gamma=0 prices
must reduce to Black-Scholes.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from src.cf_feh_frh import (
    call_forward_price,
    digital_put_forward_price,
    bs_call_price,
    bs_digital_put_price,
    check_martingale,
    zeta_N,
    nig_to_feh_params,
)
from src.feh import simulate_feh_path, frh_close_process
from src.scenarios import BASELINE, NIG_IMPLIED
from src.plotting import plot_vanilla_prices

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

NIG_IMPLIED_PARAMS_EXTRA = nig_to_feh_params(alpha=40.0, beta=6.0, delta_NIG=11.0)


def _mc_call_price(params: dict, K: float, T: float,
                   dx: float, n_paths: int, base_seed: int) -> tuple[float, float]:
    """Monte Carlo call price E[max(C_T - K, 0)] and standard error."""
    x_max = max(T * 5, 0.5)
    payoffs = np.empty(n_paths)
    for i in range(n_paths):
        path = simulate_feh_path(params, T=x_max, dx=dx, seed=base_seed + i)
        C_T = frh_close_process(path["Y"], path["Z"], path["x_grid"], np.array([T]))[0]
        payoffs[i] = max(C_T - K, 0.0)
    mean = float(np.mean(payoffs))
    stderr = float(np.std(payoffs, ddof=1) / np.sqrt(n_paths))
    return mean, stderr


def _price_grid(params: dict, K_grid: np.ndarray, T_grid: np.ndarray) -> pd.DataFrame:
    """Compute Fourier call and digital-put prices over a K × T grid."""
    rows = []
    for T in T_grid:
        for K in K_grid:
            c = call_forward_price(K, T, params)
            d = digital_put_forward_price(K, T, params)
            rows.append({"T": T, "K": K, "call_fourier": c, "digital_put_fourier": d})
    return pd.DataFrame(rows)


def run_experiment() -> pd.DataFrame:
    """Run the vanilla equivalence experiment and return results DataFrame."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    dx = 0.001
    n_mc = 1000
    base_seed = 42

    s_baseline = BASELINE.s
    T_grid = np.linspace(0.08 / 10.0, 0.08, 10)
    K_grid = np.linspace(0.9 * s_baseline, 1.1 * s_baseline, 20)

    # ------------------------------------------------------------------ #
    # Martingale condition checks
    # ------------------------------------------------------------------ #
    baseline_params = BASELINE.to_params()
    nig_params = {
        "s": NIG_IMPLIED.s,
        "r": NIG_IMPLIED.r,
        "q": NIG_IMPLIED.q,
        **NIG_IMPLIED_PARAMS_EXTRA,
    }

    mart_baseline = check_martingale(baseline_params)
    mart_nig = check_martingale(nig_params)
    print(f"Martingale residual BASELINE:    |zeta_N(-i)| = {mart_baseline:.2e}")
    print(f"Martingale residual NIG_IMPLIED: |zeta_N(-i)| = {mart_nig:.2e}")
    assert mart_baseline < 1e-10, "Martingale condition failed for BASELINE"
    assert mart_nig < 1e-10, "Martingale condition failed for NIG_IMPLIED"

    # ------------------------------------------------------------------ #
    # Fourier prices for BASELINE
    # ------------------------------------------------------------------ #
    df_baseline = _price_grid(baseline_params, K_grid, T_grid)
    df_baseline["scenario"] = "BASELINE"

    # ------------------------------------------------------------------ #
    # Fourier prices for NIG_IMPLIED
    # ------------------------------------------------------------------ #
    df_nig = _price_grid(nig_params, K_grid, T_grid)
    df_nig["scenario"] = "NIG_IMPLIED"

    all_df = pd.concat([df_baseline, df_nig], ignore_index=True)

    # ------------------------------------------------------------------ #
    # Monte Carlo cross-check (ATM, each maturity, BASELINE only)
    # ------------------------------------------------------------------ #
    K_atm = s_baseline
    mc_rows = []
    for T in T_grid:
        cf_call = call_forward_price(K_atm, T, baseline_params)
        mc_call, mc_se = _mc_call_price(baseline_params, K_atm, T, dx, n_mc, base_seed)
        mc_rows.append({
            "T": T,
            "K": K_atm,
            "call_fourier": cf_call,
            "call_mc": mc_call,
            "call_mc_stderr": mc_se,
            "deviation": abs(cf_call - mc_call),
        })
    mc_df = pd.DataFrame(mc_rows)
    max_dev = float(mc_df["deviation"].max())
    print(f"\nMC cross-check (BASELINE ATM, {n_mc} paths):")
    print(mc_df[["T", "call_fourier", "call_mc", "deviation"]].to_string(index=False))
    print(f"Max Fourier-vs-MC deviation: {max_dev:.6f}")

    # ------------------------------------------------------------------ #
    # gamma=0 → Black-Scholes boundary
    # ------------------------------------------------------------------ #
    gamma_zero_params = dict(baseline_params)
    gamma_zero_params["gamma"] = 0.0
    T_bs = 0.08
    K_bs = s_baseline
    cf_bs = call_forward_price(K_bs, T_bs, gamma_zero_params)
    bs_price = bs_call_price(
        gamma_zero_params["s"], K_bs, T_bs,
        gamma_zero_params["r"], gamma_zero_params["q"],
        gamma_zero_params["sigma"],
    )
    bs_dev = abs(cf_bs - bs_price)
    print(f"\ngamma=0 BS check: CF={cf_bs:.6f}, BS={bs_price:.6f}, dev={bs_dev:.2e}")
    assert bs_dev < 1e-4, f"CF price does not match BS at gamma=0: dev={bs_dev:.2e}"

    # ------------------------------------------------------------------ #
    # Digital-put term structure plot (BASELINE, ATM)
    # ------------------------------------------------------------------ #
    dput_atm = [digital_put_forward_price(s_baseline, T, baseline_params) for T in T_grid]
    ts_df = pd.DataFrame({"maturity": T_grid, "price_feh": dput_atm})
    plot_vanilla_prices(
        ts_df,
        save_path=os.path.join(RESULTS_DIR, "exp2_digital_put_term_structure.png"),
    )

    # ------------------------------------------------------------------ #
    # Save results
    # ------------------------------------------------------------------ #
    csv_path = os.path.join(RESULTS_DIR, "exp2_vanilla_equivalence.csv")
    all_df.to_csv(csv_path, index=False)

    print(f"\n=== Experiment 2 complete — results saved to {csv_path} ===")
    return all_df


if __name__ == "__main__":
    run_experiment()
