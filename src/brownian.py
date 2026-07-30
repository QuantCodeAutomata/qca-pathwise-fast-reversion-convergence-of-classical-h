"""Brownian motion simulation utilities for FEH/FRH Heston experiments."""

import numpy as np


def simulate_brownian_xgrid(
    n_steps: int,
    dx: float,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate two independent standard Brownian motions on the x-grid.

    The x-grid is x_n = n * dx for n = 0, 1, ..., n_steps.
    Increments dW ~ N(0, dx) are drawn independently for W0 and W1.

    Parameters
    ----------
    n_steps:
        Number of steps; the grid has n_steps + 1 points.
    dx:
        Step size.
    seed:
        Optional RNG seed for reproducibility.

    Returns
    -------
    x_grid : ndarray, shape (n_steps + 1,)
        Grid points 0, dx, 2*dx, ..., n_steps*dx.
    W0 : ndarray, shape (n_steps + 1,)
        First independent standard Brownian motion.
    W1 : ndarray, shape (n_steps + 1,)
        Second independent standard Brownian motion.
    """
    rng = np.random.default_rng(seed)
    x_grid = np.arange(n_steps + 1, dtype=float) * dx

    increments0 = rng.normal(0.0, np.sqrt(dx), size=n_steps)
    increments1 = rng.normal(0.0, np.sqrt(dx), size=n_steps)

    W0 = np.empty(n_steps + 1)
    W1 = np.empty(n_steps + 1)
    W0[0] = 0.0
    W1[0] = 0.0
    W0[1:] = np.cumsum(increments0)
    W1[1:] = np.cumsum(increments1)

    return x_grid, W0, W1


def build_correlated_brownian(
    W0: np.ndarray,
    W1: np.ndarray,
    rho: float,
) -> np.ndarray:
    """Construct a Brownian motion correlated with W1 via W_rho = sqrt(1-rho^2)*W0 + rho*W1.

    The cases rho = +/-1 are handled exactly, returning +/-W1 without
    any numerical mixing that would introduce floating-point noise.

    Parameters
    ----------
    W0 : ndarray
        First independent standard Brownian motion.
    W1 : ndarray
        Second independent standard Brownian motion.
    rho : float
        Correlation coefficient in [-1, 1].

    Returns
    -------
    W_rho : ndarray
        Brownian motion with instantaneous correlation rho to W1.
    """
    if rho == 1.0:
        return W1.copy()
    if rho == -1.0:
        return -W1.copy()
    return np.sqrt(1.0 - rho ** 2) * W0 + rho * W1
