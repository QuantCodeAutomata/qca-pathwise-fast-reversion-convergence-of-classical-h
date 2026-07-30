"""Tests for src/brownian.py."""

import numpy as np
import pytest

from src.brownian import simulate_brownian_xgrid, build_correlated_brownian


def test_brownian_shape():
    n_steps = 50
    dx = 0.01
    x_grid, W0, W1 = simulate_brownian_xgrid(n_steps, dx, seed=0)
    assert x_grid.shape == (n_steps + 1,)
    assert W0.shape == (n_steps + 1,)
    assert W1.shape == (n_steps + 1,)


def test_brownian_starts_at_zero():
    _, W0, W1 = simulate_brownian_xgrid(100, 0.01, seed=7)
    assert W0[0] == 0.0
    assert W1[0] == 0.0


def test_brownian_reproducible():
    args = (200, 0.005, 42)
    x1, W0a, W1a = simulate_brownian_xgrid(*args)
    x2, W0b, W1b = simulate_brownian_xgrid(*args)
    np.testing.assert_array_equal(x1, x2)
    np.testing.assert_array_equal(W0a, W0b)
    np.testing.assert_array_equal(W1a, W1b)


def test_correlated_brownian_rho_one():
    _, W0, W1 = simulate_brownian_xgrid(100, 0.01, seed=1)
    W_rho = build_correlated_brownian(W0, W1, rho=1.0)
    np.testing.assert_array_equal(W_rho, W1)


def test_correlated_brownian_rho_minus_one():
    _, W0, W1 = simulate_brownian_xgrid(100, 0.01, seed=2)
    W_rho = build_correlated_brownian(W0, W1, rho=-1.0)
    np.testing.assert_array_equal(W_rho, -W1)


def test_correlated_brownian_zero():
    _, W0, W1 = simulate_brownian_xgrid(100, 0.01, seed=3)
    W_rho = build_correlated_brownian(W0, W1, rho=0.0)
    # rho=0: W_rho = sqrt(1)*W0 + 0*W1 = W0
    np.testing.assert_array_equal(W_rho, W0)
