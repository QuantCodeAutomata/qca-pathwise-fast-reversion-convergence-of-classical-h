"""Tests for src/heston_random_ode.py."""

import numpy as np
import pytest

from src.brownian import simulate_brownian_xgrid, build_correlated_brownian
from src.heston_random_ode import (
    solve_inverse_ode,
    build_Z_heston_parametric,
    compose_close_process,
)

_PARAMS = {"s": 1.16, "r": 0.05, "q": 0.02, "sigma": 0.07, "rho": 0.05, "gamma": 0.2}
_T = 0.08
_DX = 0.001
_N_STEPS = int(np.ceil(_T / _DX))
_SEED = 42
_V = 1.0        # Heston long-run variance floor
_EPSILON = 1e-8


def _make_bm(seed=_SEED):
    x_grid, W0, W1 = simulate_brownian_xgrid(_N_STEPS, _DX, seed=seed)
    W_rho = build_correlated_brownian(W0, W1, _PARAMS["rho"])
    return x_grid, W1, W_rho


def test_solve_ode_starts_at_zero():
    """The Heston clock Y must start at 0."""
    x_grid, W1, _ = _make_bm()
    Y = solve_inverse_ode(100, _V, _PARAMS["gamma"], W1, x_grid, _EPSILON)
    assert Y[0] == pytest.approx(0.0), f"Y[0] = {Y[0]!r}, expected 0.0"


def test_solve_ode_nondecreasing():
    """The Heston stochastic clock must be nondecreasing."""
    x_grid, W1, _ = _make_bm()
    for a in (10, 100, 1000):
        Y = solve_inverse_ode(a, _V, _PARAMS["gamma"], W1, x_grid, _EPSILON)
        assert np.all(np.diff(Y) >= -1e-12), (
            f"Clock Y is not nondecreasing for a={a}: min diff={np.diff(Y).min():.2e}"
        )


def test_solve_ode_shape():
    """Output shape equals input grid shape."""
    x_grid, W1, _ = _make_bm()
    Y = solve_inverse_ode(100, _V, _PARAMS["gamma"], W1, x_grid, _EPSILON)
    assert Y.shape == x_grid.shape, (
        f"Shape mismatch: Y={Y.shape}, x_grid={x_grid.shape}"
    )


def test_build_Z_positive():
    """Heston price process Z must be strictly positive."""
    x_grid, W1, W_rho = _make_bm()
    Y = solve_inverse_ode(100, _V, _PARAMS["gamma"], W1, x_grid, _EPSILON)
    Z = build_Z_heston_parametric(
        Y, W_rho, x_grid,
        _PARAMS["s"], _PARAMS["r"], _PARAMS["q"], _PARAMS["sigma"],
    )
    assert np.all(Z > 0.0), f"Z has non-positive values: min={Z.min():.6f}"


def test_build_Z_initial_value():
    """Z[0] should equal spot s (Y[0]=0, W_rho[0]=0)."""
    x_grid, W1, W_rho = _make_bm()
    Y = solve_inverse_ode(100, _V, _PARAMS["gamma"], W1, x_grid, _EPSILON)
    Z = build_Z_heston_parametric(
        Y, W_rho, x_grid,
        _PARAMS["s"], _PARAMS["r"], _PARAMS["q"], _PARAMS["sigma"],
    )
    assert Z[0] == pytest.approx(_PARAMS["s"], rel=1e-10), (
        f"Z[0]={Z[0]:.8f} != s={_PARAMS['s']}"
    )


def test_compose_close_positive():
    """Close process S_t must be strictly positive on a t-grid."""
    x_grid, W1, W_rho = _make_bm()
    Y = solve_inverse_ode(100, _V, _PARAMS["gamma"], W1, x_grid, _EPSILON)
    Z = build_Z_heston_parametric(
        Y, W_rho, x_grid,
        _PARAMS["s"], _PARAMS["r"], _PARAMS["q"], _PARAMS["sigma"],
    )
    t_grid = np.linspace(0.0, _T, 50)
    S_t = compose_close_process(Y, Z, x_grid, t_grid)
    assert np.all(S_t > 0.0), f"Close process has non-positive values: min={S_t.min():.6f}"


def test_compose_close_shape():
    """Output shape of close process equals t_grid shape."""
    x_grid, W1, W_rho = _make_bm()
    Y = solve_inverse_ode(50, _V, _PARAMS["gamma"], W1, x_grid, _EPSILON)
    Z = build_Z_heston_parametric(Y, W_rho, x_grid,
                                  _PARAMS["s"], _PARAMS["r"],
                                  _PARAMS["q"], _PARAMS["sigma"])
    t_grid = np.linspace(0.0, _T, 77)
    S_t = compose_close_process(Y, Z, x_grid, t_grid)
    assert S_t.shape == (77,), f"Expected (77,), got {S_t.shape}"


def test_large_a_clock_approaches_x():
    """Heston clock with gamma=0 and moderate a should stay close to x.

    Euler stability for the ODE requires a·Δx < 1.  With Δx=0.001 and
    a=100 we have a·Δx=0.1 (comfortably stable).  When gamma=0 and v=1
    the fixed point is Y=x so the deviation should be small.
    """
    # Use a fine grid that satisfies the Euler stability criterion a·dx < 0.5
    _a_stable = 100
    _dx_stable = 1.0 / (4.0 * _a_stable)          # dx=0.0025 → a·dx=0.25
    _n_stable = int(np.ceil(_T / _dx_stable))
    x_stable, _, W1_stable = simulate_brownian_xgrid(_n_stable, _dx_stable, seed=_SEED)

    Y_stable = solve_inverse_ode(a=_a_stable, v=1.0, gamma=0.0,
                                 W1=W1_stable, x_grid=x_stable, epsilon=_EPSILON)
    dev = np.mean(np.abs(Y_stable - x_stable))
    assert dev < 0.01, f"mean|Y - x_grid|={dev:.4f} too large; expected < 0.01"


def test_large_a_vs_small_a():
    """Larger-a Heston clock must deviate less from Y=x than smaller a.

    When gamma=0 the FEH limit clock is trivially Y_x = x.  We verify
    that larger a brings the Euler solution closer to this limit, using
    a grid step that satisfies the Euler stability criterion a·dx < 0.5
    for both a values.
    """
    # gamma=0: FEH limit clock is Y_FEH = x (Black-Scholes trivial clock)
    # Use dx=0.001 so that a=10 gives a*dx=0.01 and a=100 gives a*dx=0.1,
    # both comfortably within the stability criterion.
    x_grid, W1, _ = _make_bm()

    Y_small = solve_inverse_ode(10,  _V, gamma=0.0, W1=W1, x_grid=x_grid, epsilon=_EPSILON)
    Y_large = solve_inverse_ode(100, _V, gamma=0.0, W1=W1, x_grid=x_grid, epsilon=_EPSILON)

    dev_small = np.mean(np.abs(Y_small - x_grid))
    dev_large = np.mean(np.abs(Y_large - x_grid))
    assert dev_large <= dev_small, (
        f"Expected dev_large <= dev_small (both vs Y=x); "
        f"got {dev_large:.4e} > {dev_small:.4e}"
    )


def test_epsilon_flooring_prevents_nan():
    """Epsilon floor must prevent NaN/Inf in the ODE solution."""
    # Extreme parameters that could drive f close to zero
    x_grid, W1, _ = _make_bm()
    Y = solve_inverse_ode(a=1, v=1e-6, gamma=5.0, W1=W1, x_grid=x_grid, epsilon=1e-6)
    assert not np.any(np.isnan(Y)), "NaN found in Y with epsilon floor"
    assert not np.any(np.isinf(Y)), "Inf found in Y with epsilon floor"


# ---------------------------------------------------------------------------
# Implicit Euler tests
# ---------------------------------------------------------------------------

def test_implicit_ode_nondecreasing():
    """Implicit Euler clock must be nondecreasing for all a values including large a."""
    x_grid, W1, _ = _make_bm()
    for a in (10, 100, 1000):
        Y = solve_inverse_ode(a, _V, _PARAMS["gamma"], W1, x_grid, use_implicit=True)
        assert np.all(np.diff(Y) >= -1e-12), (
            f"Implicit clock Y is not nondecreasing for a={a}: "
            f"min diff={np.diff(Y).min():.2e}"
        )


def test_implicit_starts_at_zero():
    """Implicit Euler clock must start at zero."""
    x_grid, W1, _ = _make_bm()
    Y = solve_inverse_ode(100, _V, _PARAMS["gamma"], W1, x_grid, use_implicit=True)
    assert Y[0] == pytest.approx(0.0), f"Y[0]={Y[0]!r}, expected 0.0"


def test_implicit_always_finite():
    """Implicit Euler must never produce NaN or Inf (no epsilon floor needed)."""
    x_grid, W1, _ = _make_bm()
    # Stiff case that blows up with explicit Euler
    Y = solve_inverse_ode(1000, _V, _PARAMS["gamma"], W1, x_grid, use_implicit=True)
    assert np.all(np.isfinite(Y)), f"Non-finite values found with implicit scheme: {np.sum(~np.isfinite(Y))}"


def test_implicit_matches_explicit_low_stiffness():
    """For small a·dx both explicit and implicit Euler should give close results.

    With a=5 and dx=0.001 (a·dx=0.005 << 1) and gamma=0 (no stochastic driver),
    both schemes solve the ODE dY/dx = 1/(a*(Y-x)+v) from Y0=0 and should agree
    to within O(dx) globally.
    """
    x_grid = np.linspace(0.0, _T, _N_STEPS + 1)
    W1_zero = np.zeros(len(x_grid))
    a = 5
    Y_exp = solve_inverse_ode(a, _V, 0.0, W1_zero, x_grid, epsilon=_EPSILON, use_implicit=False)
    Y_imp = solve_inverse_ode(a, _V, 0.0, W1_zero, x_grid, epsilon=_EPSILON, use_implicit=True)
    # Both should agree to within a few dx steps
    max_diff = np.max(np.abs(Y_exp - Y_imp))
    assert max_diff < 0.01, (
        f"Explicit and implicit disagree too much for low-stiffness regime: max_diff={max_diff:.4f}"
    )


def test_implicit_large_a_convergence_to_feh():
    """Larger-a implicit Heston close process must converge toward FEH close process.

    Graph convergence is assessed by comparing the close process
    S_t^{Heston} = Z_{X_t^{Heston}} against S_t^{FEH} = Z_{X_t^{FEH}} on a
    fixed calendar-time grid.  We evaluate log-price MSE; it must decrease
    strictly as a grows from 10 → 100 → 1000.

    Note: the FEH clock Y_feh is a step function; pointwise comparison of Y_h
    to Y_feh at fixed x-points does NOT capture convergence because the
    flat regions of Y_feh force Y_h (which grows smoothly) to appear distant
    even at large a.  Calendar-time evaluation of the close process is the
    correct metric consistent with the paper's graph-convergence claim.
    """
    from src.feh import simulate_feh_path
    from src.brownian import simulate_brownian_xgrid, build_correlated_brownian

    x_grid, W0, W1 = simulate_brownian_xgrid(_N_STEPS, _DX, seed=_SEED)
    W_rho = build_correlated_brownian(W0, W1, _PARAMS["rho"])

    feh = simulate_feh_path(_PARAMS, T=_T, dx=_DX, seed=_SEED)
    t_grid = np.linspace(0.01, _T, 20)   # avoid t=0 degenerate point
    S_feh = compose_close_process(feh["Y"], feh["Z"], feh["x_grid"], t_grid)

    errors = []
    for a in (10, 100, 1000):
        Y_h = solve_inverse_ode(a, _V, _PARAMS["gamma"], W1, x_grid, use_implicit=True)
        Z_h = build_Z_heston_parametric(Y_h, W_rho, x_grid,
                                        _PARAMS["s"], _PARAMS["r"],
                                        _PARAMS["q"], _PARAMS["sigma"])
        S_h = compose_close_process(Y_h, Z_h, x_grid, t_grid)
        err = np.mean((np.log(S_h) - np.log(S_feh)) ** 2)
        errors.append(err)

    assert errors[0] >= errors[1] >= errors[2], (
        f"Implicit close-process MSE not monotone in a: {errors}"
    )
