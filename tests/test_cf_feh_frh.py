"""Tests for src/cf_feh_frh.py."""

import numpy as np
import pytest

from src.cf_feh_frh import (
    zeta_N,
    phi_T,
    call_forward_price,
    digital_put_forward_price,
    bs_call_price,
    check_martingale,
    nig_to_feh_params,
)

_BASELINE = {"s": 1.16, "r": 0.05, "q": 0.02, "sigma": 0.07, "rho": 0.05, "gamma": 0.2}


def test_martingale_condition():
    sigma, rho, gamma = _BASELINE["sigma"], _BASELINE["rho"], _BASELINE["gamma"]
    residual = abs(zeta_N(-1j, sigma, rho, gamma))
    assert residual < 1e-10, f"|zeta_N(-1j)| = {residual:.2e}, expected < 1e-10"


def test_phi_T_at_zero():
    T = 0.08
    sigma, rho, gamma = _BASELINE["sigma"], _BASELINE["rho"], _BASELINE["gamma"]
    val = phi_T(0, T, sigma, rho, gamma)
    assert abs(val - 1.0) < 1e-12, f"phi_T(0) = {val}, expected 1"


def test_call_price_positive():
    K = _BASELINE["s"]
    price = call_forward_price(K, 0.08, _BASELINE)
    assert price > 0, f"ATM call price must be positive, got {price}"


def test_call_price_atm_reasonable():
    K = _BASELINE["s"]
    price = call_forward_price(K, 0.08, _BASELINE)
    # ATM call for short maturity with sigma=0.07 should be small but positive
    assert 0.0 < price < 0.5 * _BASELINE["s"], (
        f"ATM call price {price:.4f} outside reasonable range"
    )


def test_digital_put_probability():
    K = _BASELINE["s"]
    price = digital_put_forward_price(K, 0.08, _BASELINE)
    assert 0.0 < price < 1.0, f"Digital put {price:.4f} not in (0, 1)"


def test_nig_to_feh_params():
    result = nig_to_feh_params(alpha=40.0, beta=6.0, delta_NIG=11.0)
    sigma = result["sigma"]
    rho = result["rho"]
    gamma = result["gamma"]
    assert sigma > 0, f"sigma={sigma} must be positive"
    assert -1.0 < rho < 1.0, f"rho={rho} must be in (-1, 1)"
    assert gamma > 0, f"gamma={gamma} must be positive"


def test_bs_boundary_gamma_zero():
    gamma_zero_params = dict(_BASELINE)
    gamma_zero_params["gamma"] = 0.0
    K = _BASELINE["s"]
    T = 0.08
    cf_price = call_forward_price(K, T, gamma_zero_params)
    bs_price = bs_call_price(
        gamma_zero_params["s"], K, T,
        gamma_zero_params["r"], gamma_zero_params["q"],
        gamma_zero_params["sigma"],
    )
    assert abs(cf_price - bs_price) < 1e-4, (
        f"CF price {cf_price:.6f} does not match BS {bs_price:.6f} at gamma=0"
    )
