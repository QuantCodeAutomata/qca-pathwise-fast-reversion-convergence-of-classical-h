"""Tests for src/feh.py."""

import numpy as np
import pytest

from src.brownian import simulate_brownian_xgrid, build_correlated_brownian
from src.feh import (
    compute_Y_running_max,
    compute_Z_from_Y,
    invert_monotone_function,
    extract_ohlc,
    simulate_feh_path,
)

_PARAMS = {"s": 1.16, "r": 0.05, "q": 0.02, "sigma": 0.07, "rho": 0.05, "gamma": 0.2}
_N_STEPS = 500
_DX = 0.001


def _base_path(seed=42):
    x_grid, W0, W1 = simulate_brownian_xgrid(_N_STEPS, _DX, seed=seed)
    W_rho = build_correlated_brownian(W0, W1, _PARAMS["rho"])
    Y = compute_Y_running_max(x_grid, W1, _PARAMS["gamma"])
    Z = compute_Z_from_Y(Y, W_rho, x_grid,
                         _PARAMS["s"], _PARAMS["r"], _PARAMS["q"], _PARAMS["sigma"])
    return x_grid, W0, W1, W_rho, Y, Z


def test_Y_nondecreasing():
    _, _, _, _, Y, _ = _base_path()
    diffs = np.diff(Y)
    assert np.all(diffs >= -1e-12), "Y is not nondecreasing"


def test_Z_positive():
    _, _, _, _, Y, Z = _base_path()
    assert np.all(Z > 0), "Z must be strictly positive"


def test_gamma_zero_reduces_to_bs():
    x_grid, W0, W1 = simulate_brownian_xgrid(_N_STEPS, _DX, seed=7)
    Y = compute_Y_running_max(x_grid, W1, gamma=0.0)
    # At gamma=0: psi_x = x_grid, running max = x_grid (trivially nondecreasing)
    np.testing.assert_allclose(Y, x_grid, atol=1e-14)


def test_ohlc_ordering():
    x_grid, _, _, _, Y, Z = _base_path()
    T = 0.08
    t_vals = np.linspace(T / 20.0, T, 20)
    ohlc = extract_ohlc(Y, Z, x_grid, t_vals)
    O, H, L, C = ohlc["open"], ohlc["high"], ohlc["low"], ohlc["close"]
    tol = 1e-10
    assert np.all(L <= np.minimum(O, C) + tol), "L > min(O, C)"
    assert np.all(np.maximum(O, C) <= H + tol), "max(O, C) > H"
    assert np.all(L <= H + tol), "L > H"


def test_invert_monotone_round_trip():
    x_grid, _, _, _, Y, _ = _base_path()
    T = 0.08
    t_grid = np.linspace(0.005, T, 20)
    X_t = invert_monotone_function(Y, x_grid, t_grid)
    # Y evaluated at X_t should be >= t (by definition of infimum)
    Y_at_X_t = np.interp(X_t, x_grid, Y)
    assert np.all(Y_at_X_t >= t_grid - 1e-10), "Y(X_t) < t for some t"


def test_simulate_feh_path_keys():
    result = simulate_feh_path(_PARAMS, T=0.5, dx=_DX, seed=0)
    expected_keys = {"x_grid", "W0", "W1", "W_rho", "Y", "Z"}
    assert expected_keys == set(result.keys()), (
        f"Missing keys: {expected_keys - set(result.keys())}"
    )
