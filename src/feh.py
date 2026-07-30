"""FEH (Functional Extended Heston) model simulation and analysis."""

import numpy as np

from .brownian import simulate_brownian_xgrid, build_correlated_brownian


def compute_Y_running_max(
    x_grid: np.ndarray,
    W1: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Compute the FEH stochastic clock Y via the running maximum.

    Y_x = max_{x' <= x} (x' - gamma * W1_{x'})

    Parameters
    ----------
    x_grid : ndarray, shape (N+1,)
        Grid points 0, dx, ..., N*dx.
    W1 : ndarray, shape (N+1,)
        Standard Brownian motion on x_grid.
    gamma : float
        Volatility-of-time parameter (>= 0).

    Returns
    -------
    Y : ndarray, shape (N+1,)
        Nondecreasing stochastic clock process.
    """
    psi = x_grid - gamma * W1
    return np.maximum.accumulate(psi)


def compute_Z_from_Y(
    Y: np.ndarray,
    W_rho: np.ndarray,
    x_grid: np.ndarray,
    s: float,
    r: float,
    q: float,
    sigma: float,
) -> np.ndarray:
    """Compute the FEH price process Z from the clock Y and correlated BM.

    Z_x = s * exp((r - q) * Y_x + sigma * W_rho_x - 0.5 * sigma^2 * x)

    Parameters
    ----------
    Y : ndarray, shape (N+1,)
        Stochastic clock (nondecreasing).
    W_rho : ndarray, shape (N+1,)
        Correlated Brownian motion W_rho.
    x_grid : ndarray, shape (N+1,)
        Grid points.
    s : float
        Initial spot price.
    r : float
        Risk-free rate.
    q : float
        Continuous dividend yield.
    sigma : float
        Volatility parameter.

    Returns
    -------
    Z : ndarray, shape (N+1,)
        FEH price process.
    """
    log_Z = (r - q) * Y + sigma * W_rho - 0.5 * sigma ** 2 * x_grid
    return s * np.exp(log_Z)


def invert_monotone_function(
    Y: np.ndarray,
    x_grid: np.ndarray,
    t_grid: np.ndarray,
) -> np.ndarray:
    """Invert the nondecreasing function Y to obtain X_t for each t in t_grid.

    X_t = inf{x in x_grid : Y_x >= t}, computed by binary search followed
    by linear interpolation between adjacent grid points.

    Parameters
    ----------
    Y : ndarray, shape (N+1,)
        Nondecreasing stochastic clock.
    x_grid : ndarray, shape (N+1,)
        Grid points.
    t_grid : ndarray, shape (M,)
        Calendar-time values at which to evaluate the inverse.

    Returns
    -------
    X_t : ndarray, shape (M,)
        Inverse clock values; capped at x_grid[-1] when t > max(Y).
    """
    X_t = np.empty(len(t_grid))
    N = len(Y)

    for k, t in enumerate(t_grid):
        idx = np.searchsorted(Y, t, side="left")
        if idx == 0:
            X_t[k] = x_grid[0]
        elif idx >= N:
            X_t[k] = x_grid[-1]
        else:
            dy = Y[idx] - Y[idx - 1]
            if dy == 0.0:
                X_t[k] = x_grid[idx - 1]
            else:
                alpha = (t - Y[idx - 1]) / dy
                X_t[k] = x_grid[idx - 1] + alpha * (x_grid[idx] - x_grid[idx - 1])

    return X_t


def _invert_to_indices(Y: np.ndarray, t_grid: np.ndarray) -> np.ndarray:
    """Return raw searchsorted indices for each t in t_grid."""
    indices = np.searchsorted(Y, t_grid, side="left")
    return np.clip(indices, 0, len(Y) - 1)


def extract_ohlc(
    Y: np.ndarray,
    Z: np.ndarray,
    x_grid: np.ndarray,
    t_vals: np.ndarray,
) -> dict:
    """Extract OHLC bars from the FEH path over a set of time epochs.

    For each epoch t in t_vals the bar covers the x-slice
    (X_{t_prev}, X_t], where t_prev is the preceding element of t_vals
    (or 0 for the first bar).

    Parameters
    ----------
    Y : ndarray, shape (N+1,)
        Stochastic clock.
    Z : ndarray, shape (N+1,)
        Price process.
    x_grid : ndarray, shape (N+1,)
        Grid points.
    t_vals : ndarray, shape (M,)
        Epoch times; should be increasing.

    Returns
    -------
    ohlc : dict with keys 'open', 'high', 'low', 'close', 't'
        Each value is an ndarray of length M.
    """
    M = len(t_vals)
    opens = np.empty(M)
    highs = np.empty(M)
    lows = np.empty(M)
    closes = np.empty(M)

    # Build an extended list of epochs including 0 as the initial level
    t_all = np.concatenate(([0.0], t_vals))
    idx_all = _invert_to_indices(Y, t_all)

    for k in range(M):
        i_start = idx_all[k]       # index corresponding to t_{k-1} (or 0)
        i_end = idx_all[k + 1]     # index corresponding to t_k

        if i_start >= i_end:
            # Degenerate slice: all bars equal the last value
            val = Z[i_end]
            opens[k] = val
            highs[k] = val
            lows[k] = val
            closes[k] = val
        else:
            slice_Z = Z[i_start: i_end + 1]
            opens[k] = slice_Z[0]
            closes[k] = slice_Z[-1]
            highs[k] = np.max(slice_Z)
            lows[k] = np.min(slice_Z)

    return {
        "t": t_vals,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
    }


def frh_close_process(
    Y: np.ndarray,
    Z: np.ndarray,
    x_grid: np.ndarray,
    t_grid: np.ndarray,
) -> np.ndarray:
    """Evaluate the FRH close process C_t = Z_{X_t} on a calendar-time grid.

    The inverse map X_t is obtained from Y, then Z is evaluated at X_t
    using log-linear interpolation (linear interpolation of log Z).

    Parameters
    ----------
    Y : ndarray, shape (N+1,)
        Stochastic clock.
    Z : ndarray, shape (N+1,)
        Price process.
    x_grid : ndarray, shape (N+1,)
        Grid points.
    t_grid : ndarray, shape (M,)
        Calendar-time values.

    Returns
    -------
    C_t : ndarray, shape (M,)
        Close process values.
    """
    X_t = invert_monotone_function(Y, x_grid, t_grid)
    log_Z = np.log(np.maximum(Z, 1e-300))
    log_C = np.interp(X_t, x_grid, log_Z)
    return np.exp(log_C)


def simulate_feh_path(
    params: dict,
    T: float,
    dx: float,
    seed: int | None = None,
) -> dict:
    """Run a single FEH simulation up to horizon T.

    Parameters
    ----------
    params : dict
        Model parameters with keys: s, r, q, sigma, rho, gamma.
    T : float
        Time horizon.
    dx : float
        BM step size.
    seed : int or None
        Optional RNG seed.

    Returns
    -------
    result : dict with keys:
        'x_grid', 'W0', 'W1', 'W_rho', 'Y', 'Z'
    """
    s = params["s"]
    r = params["r"]
    q = params["q"]
    sigma = params["sigma"]
    rho = params["rho"]
    gamma = params["gamma"]

    n_steps = int(np.ceil(T / dx))
    x_grid, W0, W1 = simulate_brownian_xgrid(n_steps, dx, seed=seed)
    W_rho = build_correlated_brownian(W0, W1, rho)
    Y = compute_Y_running_max(x_grid, W1, gamma)
    Z = compute_Z_from_Y(Y, W_rho, x_grid, s, r, q, sigma)

    return {
        "x_grid": x_grid,
        "W0": W0,
        "W1": W1,
        "W_rho": W_rho,
        "Y": Y,
        "Z": Z,
    }
