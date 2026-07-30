"""Visualization utilities for FEH/FRH Heston experiments.

All functions produce matplotlib figures.  If *save_path* is provided the
figure is saved as a PNG and then closed; otherwise it remains open for
interactive inspection.
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _save_or_show(fig: plt.Figure, save_path: str | None) -> None:
    """Save the figure to *save_path* (PNG) or leave it open."""
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Public plotting functions
# ---------------------------------------------------------------------------

def plot_pathwise_convergence(
    feh_data: dict,
    heston_paths: dict,
    a_values: list,
    T_plot: float,
    save_path: str | None = None,
) -> None:
    """Overlay the FEH graph and Heston close paths in (calendar-time, price) space.

    The FEH curve (Y_x, Z_x) is plotted as the reference graph.  Each Heston
    path for a given mean-reversion speed *a* is shown as the close process
    S_t on the same axes.

    Parameters
    ----------
    feh_data : dict
        FEH simulation output with keys 'Y', 'Z'.
    heston_paths : dict
        Keyed by a; each value must have keys 'Y', 'Z', 'x_grid' and
        optionally 't_grid'/'S_t' (close process).
    a_values : list of float
        Mean-reversion speeds to overlay.
    T_plot : float
        Maximum calendar-time to display.
    save_path : str or None
        If given, save PNG to this path.
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    Y_feh = feh_data["Y"]
    Z_feh = feh_data["Z"]
    mask_feh = Y_feh <= T_plot

    ax.plot(
        Y_feh[mask_feh],
        Z_feh[mask_feh],
        color="black",
        linewidth=1.2,
        label="FEH graph",
        zorder=3,
    )

    cmap = plt.cm.viridis
    colors = cmap(np.linspace(0.15, 0.85, len(a_values)))

    for color, a in zip(colors, a_values):
        path = heston_paths[a]
        if "S_t" in path and "t_grid" in path:
            t_vals = path["t_grid"]
            s_vals = path["S_t"]
            mask_h = t_vals <= T_plot
            ax.plot(
                t_vals[mask_h],
                s_vals[mask_h],
                color=color,
                linewidth=0.9,
                alpha=0.85,
                label=f"Heston a={a}",
            )
        else:
            Y_h = path["Y"]
            Z_h = path["Z"]
            mask_h = Y_h <= T_plot
            ax.plot(
                Y_h[mask_h],
                Z_h[mask_h],
                color=color,
                linewidth=0.9,
                alpha=0.85,
                label=f"Heston a={a}",
            )

    ax.set_xlabel("Calendar time t")
    ax.set_ylabel("Price S")
    ax.set_title(f"Pathwise convergence: FEH graph vs Heston close process (T={T_plot})")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save_or_show(fig, save_path)


def plot_ohlc_feh(
    ohlc: dict,
    t_vals: np.ndarray,
    save_path: str | None = None,
) -> None:
    """Plot FEH OHLC candlestick bars.

    Each bar spans [low, high] with a body segment from open to close.
    Bullish bars (close >= open) are drawn in green; bearish in red.

    Parameters
    ----------
    ohlc : dict
        Keys: 'open', 'high', 'low', 'close'.
    t_vals : ndarray
        Time values for the bar centres.
    save_path : str or None
        If given, save PNG to this path.
    """
    opens = ohlc["open"]
    highs = ohlc["high"]
    lows = ohlc["low"]
    closes = ohlc["close"]

    fig, ax = plt.subplots(figsize=(10, 5))

    bar_width = 0.4 * (t_vals[1] - t_vals[0]) if len(t_vals) > 1 else 0.02

    for i, t in enumerate(t_vals):
        color = "green" if closes[i] >= opens[i] else "red"
        # Wick
        ax.plot([t, t], [lows[i], highs[i]], color=color, linewidth=1.0)
        # Body
        ax.fill_between(
            [t - bar_width, t + bar_width],
            min(opens[i], closes[i]),
            max(opens[i], closes[i]),
            color=color,
            alpha=0.7,
        )

    ax.set_xlabel("Calendar time t")
    ax.set_ylabel("Price S")
    ax.set_title("FEH OHLC bars")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save_or_show(fig, save_path)


def plot_vanilla_prices(
    results_df: pd.DataFrame,
    save_path: str | None = None,
) -> None:
    """Plot vanilla option prices from a results DataFrame.

    Expected columns: one of ('strike', 'maturity') as the x-axis variable,
    then 'price_feh' and optionally 'price_bs', 'price_frh'.

    Parameters
    ----------
    results_df : pd.DataFrame
        DataFrame with price columns and a strike or maturity column.
    save_path : str or None
        If given, save PNG to this path.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    x_col = "strike" if "strike" in results_df.columns else "maturity"
    x = results_df[x_col].values

    price_cols = [c for c in ("price_feh", "price_frh", "price_bs") if c in results_df.columns]
    labels = {"price_feh": "FEH", "price_frh": "FRH", "price_bs": "Black-Scholes"}
    styles = {"price_feh": "-", "price_frh": "--", "price_bs": ":"}
    colors = {"price_feh": "steelblue", "price_frh": "darkorange", "price_bs": "black"}

    for col in price_cols:
        ax.plot(
            x,
            results_df[col].values,
            linestyle=styles[col],
            color=colors[col],
            linewidth=1.8,
            label=labels[col],
        )

    ax.set_xlabel(x_col.capitalize())
    ax.set_ylabel("Option price")
    ax.set_title("Vanilla option prices")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save_or_show(fig, save_path)


def plot_barrier_prices(
    barriers: np.ndarray,
    prices_feh: np.ndarray,
    prices_frh: np.ndarray,
    title: str,
    xlabel: str,
    save_path: str | None = None,
) -> None:
    """Plot FEH vs FRH barrier option prices as a function of barrier level.

    Parameters
    ----------
    barriers : ndarray
        Barrier levels.
    prices_feh : ndarray
        FEH Monte Carlo prices.
    prices_frh : ndarray
        FRH Monte Carlo prices.
    title : str
        Figure title.
    xlabel : str
        x-axis label (e.g. 'Barrier level K').
    save_path : str or None
        If given, save PNG to this path.
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(barriers, prices_feh, "o-", color="steelblue", linewidth=1.8,
            markersize=4, label="FEH")
    ax.plot(barriers, prices_frh, "s--", color="darkorange", linewidth=1.8,
            markersize=4, label="FRH")

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Option price")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save_or_show(fig, save_path)


def plot_convergence_study(
    distances_df: pd.DataFrame,
    save_path: str | None = None,
) -> None:
    """Log-log plot of graph distance vs Heston mean-reversion speed a.

    Parameters
    ----------
    distances_df : pd.DataFrame
        Output of :func:`graph_metrics.compute_graph_distances`;
        must have columns 'a' and 'max_vertical_distance'.
    save_path : str or None
        If given, save PNG to this path.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    a_vals = distances_df["a"].values
    dist_vals = distances_df["max_vertical_distance"].values

    ax.loglog(a_vals, dist_vals, "o-", color="steelblue", linewidth=1.8, markersize=5)

    if "fraction_inside" in distances_df.columns:
        ax2 = ax.twinx()
        ax2.semilogx(
            a_vals,
            distances_df["fraction_inside"].values,
            "s--",
            color="darkorange",
            linewidth=1.4,
            markersize=4,
            label="Fraction inside FEH interval",
        )
        ax2.set_ylabel("Fraction inside FEH interval", color="darkorange")
        ax2.tick_params(axis="y", labelcolor="darkorange")
        ax2.set_ylim(0, 1.05)

    ax.set_xlabel("Mean-reversion speed a")
    ax.set_ylabel("Max vertical distance")
    ax.set_title("Convergence of Heston graph to FEH graph as a → ∞")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    _save_or_show(fig, save_path)


def plot_scenario_comparison(
    scenario_results: dict,
    save_path: str | None = None,
) -> None:
    """Multi-panel comparison of FEH OHLC / close paths across scenarios.

    Parameters
    ----------
    scenario_results : dict
        Keyed by scenario name; each value is a dict with keys
        'Y', 'Z', 'x_grid' (and optionally 't_vals', 'ohlc').
        The close process (Y_x, Z_x) is plotted for each scenario.
    save_path : str or None
        If given, save PNG to this path.
    """
    names = list(scenario_results.keys())
    n_scenarios = len(names)
    ncols = min(3, n_scenarios)
    nrows = (n_scenarios + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(5 * ncols, 4 * nrows),
        squeeze=False,
    )

    for ax_idx, name in enumerate(names):
        row, col = divmod(ax_idx, ncols)
        ax = axes[row][col]
        data = scenario_results[name]

        Y = data["Y"]
        Z = data["Z"]

        ax.plot(Y, Z, color="steelblue", linewidth=0.9, alpha=0.85)
        ax.set_title(name, fontsize=9)
        ax.set_xlabel("t = Y_x", fontsize=8)
        ax.set_ylabel("S = Z_x", fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=7)

    # Hide unused subplots
    for ax_idx in range(n_scenarios, nrows * ncols):
        row, col = divmod(ax_idx, ncols)
        axes[row][col].set_visible(False)

    fig.suptitle("Scenario comparison: FEH parametric paths", fontsize=11, y=1.01)
    fig.tight_layout()
    _save_or_show(fig, save_path)
