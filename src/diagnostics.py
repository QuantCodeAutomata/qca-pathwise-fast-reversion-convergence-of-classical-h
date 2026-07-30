"""Diagnostic checks for FEH/FRH model outputs.

Each function validates a specific mathematical or numerical property of
the simulation and returns a scalar or boolean that can be logged or asserted.
"""

import numpy as np

from .feh import invert_monotone_function, frh_close_process
from .cf_feh_frh import bs_call_price


# ---------------------------------------------------------------------------
# Structural / monotonicity checks
# ---------------------------------------------------------------------------

def check_Y_nondecreasing(Y: np.ndarray, tol: float = 1e-10) -> bool:
    """Verify that the FEH clock Y is numerically nondecreasing.

    Parameters
    ----------
    Y : ndarray
        Stochastic clock array.
    tol : float
        Tolerance for floating-point decrements.

    Returns
    -------
    bool
        True if Y[n+1] >= Y[n] - tol for all n.
    """
    diffs = np.diff(Y)
    return bool(np.all(diffs >= -tol))


def check_X_nondecreasing(X_t: np.ndarray, tol: float = 1e-10) -> bool:
    """Verify that the inverse clock X_t is numerically nondecreasing.

    Parameters
    ----------
    X_t : ndarray
        Inverse clock values on a calendar-time grid.
    tol : float
        Tolerance for floating-point decrements.

    Returns
    -------
    bool
        True if X_t[k+1] >= X_t[k] - tol for all k.
    """
    diffs = np.diff(X_t)
    return bool(np.all(diffs >= -tol))


def check_ohlc_ordering(ohlc: dict, tol: float = 1e-10) -> bool:
    """Verify OHLC ordering: L <= min(O, C) <= max(O, C) <= H.

    Parameters
    ----------
    ohlc : dict
        Keys: 'open', 'high', 'low', 'close'.
    tol : float
        Tolerance for comparisons.

    Returns
    -------
    bool
        True if the ordering holds at every time step.
    """
    O = ohlc["open"]
    H = ohlc["high"]
    L = ohlc["low"]
    C = ohlc["close"]

    ok = (
        np.all(L <= np.minimum(O, C) + tol)
        and np.all(np.maximum(O, C) <= H + tol)
        and np.all(L <= H + tol)
    )
    return bool(ok)


# ---------------------------------------------------------------------------
# Stochastic-clock moment checks
# ---------------------------------------------------------------------------

def check_clock_moments(
    X_samples: np.ndarray,
    t: float,
    gamma: float,
) -> dict:
    """Compare empirical moments of X_t against theoretical values.

    Under FEH dynamics with drift-1 BM psi_x = x - gamma*W1_x:
        E[X_t] = t
        Var[X_t] = gamma^2 * t

    Parameters
    ----------
    X_samples : ndarray, shape (n_paths,)
        Realised values of X_t from multiple simulations.
    t : float
        Calendar-time level.
    gamma : float
        Vol-of-time parameter.

    Returns
    -------
    dict with keys:
        'empirical_mean', 'theoretical_mean', 'mean_error',
        'empirical_var', 'theoretical_var', 'var_error'.
    """
    emp_mean = float(np.mean(X_samples))
    emp_var = float(np.var(X_samples, ddof=1))
    th_mean = t
    th_var = gamma ** 2 * t

    return {
        "empirical_mean": emp_mean,
        "theoretical_mean": th_mean,
        "mean_error": abs(emp_mean - th_mean),
        "empirical_var": emp_var,
        "theoretical_var": th_var,
        "var_error": abs(emp_var - th_var),
    }


# ---------------------------------------------------------------------------
# Boundary-case checks
# ---------------------------------------------------------------------------

def check_gamma_zero_bs(
    feh_data: dict,
    params: dict,
    T: float,
) -> float:
    """At gamma=0 the FEH Z process is pure GBM; verify agreement with BS.

    The maximum absolute deviation between the FEH log Z_x and the
    corresponding GBM log price (r-q)*x + sigma*W_rho_x - 0.5*sigma^2*x
    is returned.  At gamma=0, Y_x = x exactly, so the two coincide up to
    floating-point rounding.

    Parameters
    ----------
    feh_data : dict
        Output of :func:`feh.simulate_feh_path` with keys
        'x_grid', 'W_rho', 'Y', 'Z'.
    params : dict
        Model parameters: s, r, q, sigma, rho, gamma.
    T : float
        Time horizon (used to mask the grid to [0, T]).

    Returns
    -------
    float
        max |log(Z_feh) - log(Z_bs_path)| over x in [0, T].
    """
    s = params["s"]
    r = params["r"]
    q = params["q"]
    sigma = params["sigma"]

    x_grid = feh_data["x_grid"]
    W_rho = feh_data["W_rho"]
    Z = feh_data["Z"]

    mask = x_grid <= T
    x_m = x_grid[mask]
    W_m = W_rho[mask]
    Z_m = Z[mask]

    # At gamma=0: Y_x = x, so the GBM path is:
    log_Z_gBM = np.log(s) + (r - q) * x_m + sigma * W_m - 0.5 * sigma ** 2 * x_m
    log_Z_feh = np.log(np.maximum(Z_m, 1e-300))

    return float(np.max(np.abs(log_Z_feh - log_Z_gBM)))


def check_rho_minus_one_ohlc(ohlc: dict, tol: float = 1e-6) -> bool:
    """At rho=-1, verify O == H (open equals high) for all bars.

    When rho=-1 the correlated BM W_rho = -W1 so the price moves
    in opposition to the clock increments; the maximum in each bar
    is attained at the bar's opening.

    Parameters
    ----------
    ohlc : dict
        Keys: 'open', 'high', 'low', 'close'.
    tol : float
        Relative tolerance for comparison.

    Returns
    -------
    bool
        True if |O - H| / max(|H|, 1) < tol for all bars.
    """
    O = ohlc["open"]
    H = ohlc["high"]
    rel_err = np.abs(O - H) / np.maximum(np.abs(H), 1.0)
    return bool(np.all(rel_err < tol))


def check_rho_plus_one_ohlc(ohlc: dict, tol: float = 1e-6) -> bool:
    """At rho=+1, verify O == L (open equals low) for all bars.

    When rho=+1 the correlated BM W_rho = W1, and the price attains its
    minimum at the bar's opening.

    Parameters
    ----------
    ohlc : dict
        Keys: 'open', 'high', 'low', 'close'.
    tol : float
        Relative tolerance for comparison.

    Returns
    -------
    bool
        True if |O - L| / max(|L|, 1) < tol for all bars.
    """
    O = ohlc["open"]
    L = ohlc["low"]
    rel_err = np.abs(O - L) / np.maximum(np.abs(L), 1.0)
    return bool(np.all(rel_err < tol))


def check_digital_feh_frh_equality(
    feh_prices: np.ndarray,
    frh_prices: np.ndarray,
    tol: float = 5e-3,
) -> bool:
    """Verify that FEH and FRH digital prices agree within the given tolerance.

    For the FEH model the digital put prices computed from the full
    path-space distribution and from the close-process distribution should
    coincide (they both equal the CF-based price).

    Parameters
    ----------
    feh_prices : ndarray
        FEH digital put prices over a strike grid.
    frh_prices : ndarray
        FRH digital put prices over the same strike grid.
    tol : float
        Maximum allowed absolute deviation.

    Returns
    -------
    bool
        True if max |feh_prices - frh_prices| <= tol.
    """
    return bool(np.max(np.abs(feh_prices - frh_prices)) <= tol)
