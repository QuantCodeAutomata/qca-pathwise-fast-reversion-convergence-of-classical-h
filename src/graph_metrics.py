"""Graph-distance metrics comparing FEH and Heston parametric paths."""

import numpy as np
import pandas as pd

from .feh import invert_monotone_function, _invert_to_indices


def max_vertical_distance(
    Y_heston: np.ndarray,
    Z_heston: np.ndarray,
    Y_feh: np.ndarray,
    Z_feh: np.ndarray,
    T_plot: float,
) -> float:
    """Maximum vertical distance between the Heston and FEH price curves.

    Both paths are viewed as parametric curves (Y_n, Z_n) in
    (calendar-time, price) space.  For each Heston sample point with
    Y_heston[n] <= T_plot, the FEH price at the same Y level is obtained
    by linear interpolation; the maximum absolute deviation is returned.

    Parameters
    ----------
    Y_heston : ndarray, shape (N+1,)
        Heston stochastic clock.
    Z_heston : ndarray, shape (N+1,)
        Heston parametric price process.
    Y_feh : ndarray, shape (N+1,)
        FEH stochastic clock.
    Z_feh : ndarray, shape (N+1,)
        FEH parametric price process.
    T_plot : float
        Maximum calendar-time level to include.

    Returns
    -------
    float
        max |Z_heston[n] - Z_feh_interp(Y_heston[n])| for Y_heston[n] <= T_plot.
    """
    mask = Y_heston <= T_plot
    if not np.any(mask):
        return 0.0

    y_query = Y_heston[mask]
    z_h = Z_heston[mask]

    # Interpolate Z_feh as a function of Y_feh (using log-linear interpolation)
    log_Z_feh = np.log(np.maximum(Z_feh, 1e-300))
    log_Z_interp = np.interp(y_query, Y_feh, log_Z_feh)
    z_feh_interp = np.exp(log_Z_interp)

    return float(np.max(np.abs(z_h - z_feh_interp)))


def fraction_feh_intervals_containing_heston(
    Y_heston: np.ndarray,
    Z_heston: np.ndarray,
    Y_feh: np.ndarray,
    Z_feh: np.ndarray,
    t_grid: np.ndarray,
) -> float:
    """Fraction of time steps where the FEH price interval contains the Heston close.

    For each t in t_grid:
      * The FEH interval [L_t, H_t] is the min/max of Z_feh over the
        x-slice that maps to calendar time t (see extract_ohlc).
      * The Heston close Z_heston(t) is the price at the corresponding
        x-index obtained by inverting Y_heston.
      * The fraction of t values where Z_heston(t) in [L_t, H_t] is returned.

    Parameters
    ----------
    Y_heston : ndarray, shape (N+1,)
        Heston stochastic clock.
    Z_heston : ndarray, shape (N+1,)
        Heston parametric price process.
    Y_feh : ndarray, shape (N+1,)
        FEH stochastic clock.
    Z_feh : ndarray, shape (N+1,)
        FEH parametric price process.
    t_grid : ndarray, shape (M,)
        Calendar-time grid.

    Returns
    -------
    float
        Fraction in [0, 1].
    """
    M = len(t_grid)
    if M == 0:
        return 0.0

    t_all = np.concatenate(([0.0], t_grid))

    # FEH indices
    feh_idx_all = _invert_to_indices(Y_feh, t_all)
    # Heston indices
    heston_idx_all = _invert_to_indices(Y_heston, t_grid)

    inside = 0
    for k in range(M):
        i_feh_start = feh_idx_all[k]
        i_feh_end = feh_idx_all[k + 1]

        if i_feh_start >= i_feh_end:
            L_t = Z_feh[i_feh_end]
            H_t = Z_feh[i_feh_end]
        else:
            slice_feh = Z_feh[i_feh_start: i_feh_end + 1]
            L_t = np.min(slice_feh)
            H_t = np.max(slice_feh)

        z_h = Z_heston[heston_idx_all[k]]
        if L_t <= z_h <= H_t:
            inside += 1

    return inside / M


def compute_graph_distances(
    a_values: list,
    results: dict,
    feh_data: dict,
    T_plot: float,
) -> pd.DataFrame:
    """Compute graph-distance metrics for each Heston mean-reversion speed a.

    Parameters
    ----------
    a_values : list of float
        Mean-reversion speed values (Heston kappa).
    results : dict
        Keyed by a; each value is a dict with keys 'Y' and 'Z' for the
        Heston parametric path (and any additional fields).
    feh_data : dict
        FEH simulation output with keys 'Y', 'Z', 'x_grid'.
    T_plot : float
        Calendar-time horizon for distance calculations.

    Returns
    -------
    pd.DataFrame
        Columns: 'a', 'max_vertical_distance', 'fraction_inside'.
        One row per element of a_values.
    """
    Y_feh = feh_data["Y"]
    Z_feh = feh_data["Z"]

    t_grid = np.linspace(0.0, T_plot, 200)

    rows = []
    for a in a_values:
        path = results[a]
        Y_h = path["Y"]
        Z_h = path["Z"]

        dist = max_vertical_distance(Y_h, Z_h, Y_feh, Z_feh, T_plot)
        frac = fraction_feh_intervals_containing_heston(
            Y_h, Z_h, Y_feh, Z_feh, t_grid
        )
        rows.append({"a": a, "max_vertical_distance": dist, "fraction_inside": frac})

    return pd.DataFrame(rows)
