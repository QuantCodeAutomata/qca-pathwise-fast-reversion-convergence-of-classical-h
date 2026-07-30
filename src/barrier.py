"""Barrier option pricing via Monte Carlo under FEH and FRH dynamics."""

import numpy as np

from .brownian import simulate_brownian_xgrid, build_correlated_brownian
from .feh import (
    compute_Y_running_max,
    compute_Z_from_Y,
    frh_close_process,
)


# ---------------------------------------------------------------------------
# Single-path barrier event indicators
# ---------------------------------------------------------------------------

def feh_single_touch_event(
    Y: np.ndarray,
    Z: np.ndarray,
    T: float,
    K: float,
) -> bool:
    """Test whether the FEH price process hits or goes below the lower barrier K.

    Returns True if any x with Y_x <= T has Z_x <= K.

    Parameters
    ----------
    Y : ndarray
        FEH stochastic clock.
    Z : ndarray
        FEH price process.
    T : float
        Time horizon.
    K : float
        Lower barrier level.

    Returns
    -------
    bool
        True if the barrier K was hit or crossed from above before time T.
    """
    mask = Y <= T
    return bool(np.any(Z[mask] <= K))


def feh_no_touch_event(
    Y: np.ndarray,
    Z: np.ndarray,
    T : float,
    K: float,
) -> bool:
    """Test whether the FEH price process stays entirely at or below barrier K.

    Returns True if all x with Y_x <= T have Z_x <= K (upper barrier survival).

    Parameters
    ----------
    Y : ndarray
        FEH stochastic clock.
    Z : ndarray
        FEH price process.
    T : float
        Time horizon.
    K : float
        Upper barrier level.

    Returns
    -------
    bool
        True if the price never exceeded K up to time T.
    """
    mask = Y <= T
    return bool(np.all(Z[mask] <= K))


def frh_close_path_from_inverse(
    Y: np.ndarray,
    Z: np.ndarray,
    x_grid: np.ndarray,
    t_grid: np.ndarray,
) -> np.ndarray:
    """Evaluate the FRH close process C_t on the supplied calendar-time grid.

    Delegates to :func:`feh.frh_close_process`.

    Parameters
    ----------
    Y : ndarray
        FEH stochastic clock.
    Z : ndarray
        FEH price process.
    x_grid : ndarray
        Parametric grid points.
    t_grid : ndarray
        Calendar-time grid.

    Returns
    -------
    C_t : ndarray
        Close process values on t_grid.
    """
    return frh_close_process(Y, Z, x_grid, t_grid)


def frh_single_touch_event(C_t: np.ndarray, K: float) -> bool:
    """Test whether the FRH close process hits or falls below barrier K.

    Parameters
    ----------
    C_t : ndarray
        FRH close process on a calendar-time grid.
    K : float
        Lower barrier level.

    Returns
    -------
    bool
        True if min(C_t) <= K.
    """
    return bool(np.min(C_t) <= K)


def frh_no_touch_event(C_t: np.ndarray, K: float) -> bool:
    """Test whether the FRH close process stays entirely at or below barrier K.

    Parameters
    ----------
    C_t : ndarray
        FRH close process on a calendar-time grid.
    K : float
        Upper barrier level.

    Returns
    -------
    bool
        True if max(C_t) <= K (upper-barrier survival).
    """
    return bool(np.max(C_t) <= K)


# ---------------------------------------------------------------------------
# Monte Carlo pricer
# ---------------------------------------------------------------------------

def monte_carlo_barrier_prices(
    params: dict,
    T: float,
    barriers: np.ndarray,
    dx: float,
    n_paths: int,
    seed: int,
    barrier_type: str = "single_touch_lower",
) -> tuple[np.ndarray, np.ndarray]:
    """Price barrier options under both FEH and FRH dynamics by Monte Carlo.

    For each barrier level in *barriers* the payoff is 1 if the specified
    barrier event occurs, 0 otherwise.  The price is the sample mean and the
    standard error is sigma / sqrt(n_paths).

    Parameters
    ----------
    params : dict
        Model parameters: s, r, q, sigma, rho, gamma.
    T : float
        Time horizon.
    barriers : ndarray, shape (B,)
        Barrier levels to price.
    dx : float
        BM step size.
    n_paths : int
        Number of Monte Carlo paths.
    seed : int
        Base RNG seed; each path uses seed + path_index.
    barrier_type : {'single_touch_lower', 'no_touch_upper'}
        Type of barrier option.

    Returns
    -------
    prices_feh : ndarray, shape (B,)
        FEH barrier prices (sample means).
    prices_frh : ndarray, shape (B,)
        FRH barrier prices (sample means).
    """
    if barrier_type not in {"single_touch_lower", "no_touch_upper"}:
        raise ValueError(
            f"barrier_type must be 'single_touch_lower' or 'no_touch_upper'; "
            f"got '{barrier_type}'"
        )

    s = params["s"]
    r = params["r"]
    q = params["q"]
    sigma = params["sigma"]
    rho = params["rho"]
    gamma = params["gamma"]

    # Ensure x_grid is wide enough so that X_T (the inverse clock at maturity T)
    # falls within [0, x_max] for virtually all paths.
    # X_T ~ Inverse-Gaussian with mean T and variance gamma^2*T; use a 6-sigma buffer.
    x_max = max(T * 10.0, T + 6.0 * gamma * np.sqrt(T))
    n_steps = int(np.ceil(x_max / dx))
    n_barriers = len(barriers)

    t_grid = np.linspace(0.0, T, max(int(T / dx), 200) + 1)

    hits_feh = np.zeros((n_paths, n_barriers), dtype=bool)
    hits_frh = np.zeros((n_paths, n_barriers), dtype=bool)

    for p_idx in range(n_paths):
        x_grid, W0, W1 = simulate_brownian_xgrid(n_steps, dx, seed=seed + p_idx)
        W_rho = build_correlated_brownian(W0, W1, rho)
        Y = compute_Y_running_max(x_grid, W1, gamma)
        Z = compute_Z_from_Y(Y, W_rho, x_grid, s, r, q, sigma)
        C_t = frh_close_process(Y, Z, x_grid, t_grid)

        # Vectorise over all barrier levels simultaneously
        if barrier_type == "single_touch_lower":
            mask = Y <= T                           # x-indices inside maturity window
            Z_in = Z[mask]                          # price values on the graph up to T
            # FEH: graph hits barrier K iff any Z_in <= K
            hits_feh[p_idx] = (Z_in[:, None] <= barriers[None, :]).any(axis=0)
            # FRH: close path hits barrier K iff min(C_t) <= K
            hits_frh[p_idx] = np.min(C_t) <= barriers
        else:  # no_touch_upper
            mask = Y <= T
            Z_in = Z[mask]
            # FEH: no-touch survival iff ALL Z_in <= K
            hits_feh[p_idx] = (Z_in[:, None] <= barriers[None, :]).all(axis=0)
            # FRH: survival iff max(C_t) <= K
            hits_frh[p_idx] = np.max(C_t) <= barriers

    prices_feh = hits_feh.mean(axis=0)
    prices_frh = hits_frh.mean(axis=0)
    return prices_feh, prices_frh
