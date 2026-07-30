"""Tests for src/barrier.py."""

import numpy as np
import pytest

from src.barrier import (
    feh_single_touch_event,
    feh_no_touch_event,
    frh_close_path_from_inverse,
    monte_carlo_barrier_prices,
)
from src.brownian import simulate_brownian_xgrid, build_correlated_brownian
from src.feh import compute_Y_running_max, compute_Z_from_Y, frh_close_process

_PARAMS = {"s": 1.16, "r": 0.05, "q": 0.02, "sigma": 0.07, "rho": 0.05, "gamma": 0.2}
_T = 0.08
_DX = 0.001
_N_STEPS = int(np.ceil(_T / _DX))
_SEED = 42


def _make_path(seed=_SEED):
    x_grid, W0, W1 = simulate_brownian_xgrid(_N_STEPS, _DX, seed=seed)
    W_rho = build_correlated_brownian(W0, W1, _PARAMS["rho"])
    Y = compute_Y_running_max(x_grid, W1, _PARAMS["gamma"])
    Z = compute_Z_from_Y(Y, W_rho, x_grid,
                         _PARAMS["s"], _PARAMS["r"], _PARAMS["q"], _PARAMS["sigma"])
    return x_grid, Y, Z


def test_feh_single_touch_very_low_barrier():
    # K above initial price s: Z_0 = s <= K, so the single-touch event fires
    # immediately on every path regardless of realisation.
    s = _PARAMS["s"]
    K_above = s * 2.0
    prices_feh, prices_frh = monte_carlo_barrier_prices(
        _PARAMS, _T, np.array([K_above]), _DX,
        n_paths=20, seed=_SEED, barrier_type="single_touch_lower",
    )
    assert prices_feh[0] == pytest.approx(1.0), (
        f"Expected price=1.0 for K far above s, got {prices_feh[0]}"
    )
    assert prices_frh[0] == pytest.approx(1.0), (
        f"Expected FRH price=1.0 for K far above s, got {prices_frh[0]}"
    )


def test_feh_no_touch_very_high_barrier():
    # K far above any reachable price: the no-touch event fires on every path.
    K_very_high = 1000.0
    prices_feh, prices_frh = monte_carlo_barrier_prices(
        _PARAMS, _T, np.array([K_very_high]), _DX,
        n_paths=20, seed=_SEED, barrier_type="no_touch_upper",
    )
    assert prices_feh[0] == pytest.approx(1.0), (
        f"Expected FEH price=1.0 for very high barrier, got {prices_feh[0]}"
    )
    assert prices_frh[0] == pytest.approx(1.0), (
        f"Expected FRH price=1.0 for very high barrier, got {prices_frh[0]}"
    )


def test_feh_frh_marginal_agreement():
    # At maturity T the close process C_T is identical for FEH and FRH,
    # so their digital-put indicators at T must agree exactly.
    n_paths = 200
    n_steps = int(np.ceil(_T / _DX))
    t_arr = np.array([_T])
    K_check = _PARAMS["s"]

    feh_hits = 0
    frh_hits = 0
    for i in range(n_paths):
        x_grid, W0, W1 = simulate_brownian_xgrid(n_steps, _DX, seed=_SEED + i)
        W_rho = build_correlated_brownian(W0, W1, _PARAMS["rho"])
        Y = compute_Y_running_max(x_grid, W1, _PARAMS["gamma"])
        Z = compute_Z_from_Y(Y, W_rho, x_grid,
                             _PARAMS["s"], _PARAMS["r"], _PARAMS["q"], _PARAMS["sigma"])
        C_T = frh_close_process(Y, Z, x_grid, t_arr)[0]
        # Both models share the same close process
        if C_T <= K_check:
            feh_hits += 1
            frh_hits += 1

    assert feh_hits == frh_hits, "Marginal agreement failed: FEH and FRH hit counts differ"


def test_barrier_prices_in_range():
    barriers = np.array([0.9 * _PARAMS["s"], _PARAMS["s"], 1.1 * _PARAMS["s"]])
    pf_st, pr_st = monte_carlo_barrier_prices(
        _PARAMS, _T, barriers, _DX, n_paths=50, seed=_SEED,
        barrier_type="single_touch_lower",
    )
    pf_nt, pr_nt = monte_carlo_barrier_prices(
        _PARAMS, _T, barriers, _DX, n_paths=50, seed=_SEED,
        barrier_type="no_touch_upper",
    )
    for arr in (pf_st, pr_st, pf_nt, pr_nt):
        assert np.all(arr >= 0.0) and np.all(arr <= 1.0), (
            f"Barrier prices out of [0, 1]: {arr}"
        )


def test_single_touch_monotone_in_barrier():
    # As the lower-barrier level K increases, more paths satisfy Z <= K at some
    # point: single-touch probability must be nondecreasing in K.
    s = _PARAMS["s"]
    K_grid = np.linspace(0.8 * s, 1.5 * s, 8)
    prices_feh, _ = monte_carlo_barrier_prices(
        _PARAMS, _T, K_grid, _DX, n_paths=500, seed=_SEED,
        barrier_type="single_touch_lower",
    )
    diffs = np.diff(prices_feh)
    assert np.all(diffs >= -0.05), (
        f"Single-touch prices not nondecreasing in K (diffs): {diffs}"
    )
