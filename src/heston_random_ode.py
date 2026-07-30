"""Classical Heston model in random-ODE form.

The Heston stochastic clock is represented as the solution to an
inverse ODE driven by the same Brownian motions as the FEH model,
allowing pathwise comparison with the FEH graph.
"""

import numpy as np

from .feh import invert_monotone_function


def solve_inverse_ode(
    a: float,
    v: float,
    gamma: float,
    W1: np.ndarray,
    x_grid: np.ndarray,
    epsilon: float = 1e-8,
    use_implicit: bool = False,
) -> np.ndarray:
    """Solve the Heston inverse-ODE to obtain the stochastic clock Y.

    The ODE is:
        dY/dx = 1 / max(f(Y_x, x), epsilon)    [explicit Euler]
        Y_0 = 0

    where  f(t, x) = a * (t - x + gamma * W1_x) + v.

    For large ``a`` (stiff regime) the explicit Euler scheme may produce
    catastrophic blow-ups when f crosses zero on a single step.  Set
    ``use_implicit=True`` to use an implicit Euler step instead:

        Y[n+1] = Y[n] + dx / f(Y[n+1], x[n+1])

    The implicit step is computed analytically from a quadratic whose
    discriminant = (f_{n+1} evaluated at Y[n])^2 + 4·a·dx > 0 always,
    so no epsilon clamp is ever needed.

    Parameters
    ----------
    a : float
        Mean-reversion speed (kappa in classical Heston).
    v : float
        Long-run variance level (theta * kappa in classical Heston).
    gamma : float
        Vol-of-vol parameter.
    W1 : ndarray, shape (N+1,)
        Driving Brownian motion on x_grid.
    x_grid : ndarray, shape (N+1,)
        Grid points 0, dx, ..., N*dx.
    epsilon : float
        Floor on f in the explicit Euler scheme (ignored when use_implicit=True).
    use_implicit : bool
        If True use the unconditionally stable implicit Euler step; if False
        (default) use the paper's explicit Euler with epsilon floor.

    Returns
    -------
    Y : ndarray, shape (N+1,)
        Nondecreasing Heston stochastic clock.
    """
    N = len(x_grid) - 1
    dx = x_grid[1] - x_grid[0]
    Y = np.empty(N + 1)
    Y[0] = 0.0

    if use_implicit:
        # Implicit Euler: solve (a*u + b)*(u - Y_n) = dx, where
        #   b = a*(-x[n+1] + gamma*W1[n+1]) + v
        # Quadratic a*u^2 + (b - a*Y_n)*u - (b*Y_n + dx) = 0
        # Discriminant = (b + a*Y_n)^2 + 4*a*dx  [always > 0]
        # Positive root: u = (a*Y_n - b + sqrt(disc)) / (2*a)
        for n in range(N):
            b = a * (-x_grid[n + 1] + gamma * W1[n + 1]) + v
            f_at_Yn = a * Y[n] + b          # = f(Y[n], x[n+1])
            disc = f_at_Yn ** 2 + 4.0 * a * dx
            # a*Y[n] - b = f_at_Yn - 2*b
            Y[n + 1] = (f_at_Yn - 2.0 * b + np.sqrt(disc)) / (2.0 * a)
            # Equivalent to Y[n] + dx / f_implicit where f_implicit > 0
    else:
        for n in range(N):
            f_n = a * (Y[n] - x_grid[n] + gamma * W1[n]) + v
            Y[n + 1] = Y[n] + dx / max(f_n, epsilon)

    return Y


def build_Z_heston_parametric(
    Y: np.ndarray,
    W_rho: np.ndarray,
    x_grid: np.ndarray,
    s: float,
    r: float,
    q: float,
    sigma: float,
) -> np.ndarray:
    """Compute the Heston price process in the parametric representation.

    Z_n = s * exp((r - q) * Y_n + sigma * W_rho_n - 0.5 * sigma^2 * x_n)

    Parameters
    ----------
    Y : ndarray, shape (N+1,)
        Heston stochastic clock from :func:`solve_inverse_ode`.
    W_rho : ndarray, shape (N+1,)
        Correlated Brownian motion.
    x_grid : ndarray, shape (N+1,)
        Grid points.
    s, r, q, sigma : float
        Spot price, risk-free rate, dividend yield, and volatility.

    Returns
    -------
    Z : ndarray, shape (N+1,)
        Parametric Heston price process.
    """
    log_Z = (r - q) * Y + sigma * W_rho - 0.5 * sigma ** 2 * x_grid
    # Overflow is benign here: blow-up paths (large-a epsilon-floor) yield inf,
    # which is handled downstream by callers that clip or filter them.
    with np.errstate(over="ignore"):
        return s * np.exp(log_Z)


def compose_close_process(
    Y: np.ndarray,
    Z: np.ndarray,
    x_grid: np.ndarray,
    t_grid: np.ndarray,
) -> np.ndarray:
    """Evaluate the Heston close process S_t = Z_{X_t} on a calendar-time grid.

    The inverse map X_t is obtained from the (nondecreasing) clock Y, then
    Z is evaluated at X_t via log-linear interpolation.

    Parameters
    ----------
    Y : ndarray, shape (N+1,)
        Heston stochastic clock (nondecreasing by construction).
    Z : ndarray, shape (N+1,)
        Heston parametric price process.
    x_grid : ndarray, shape (N+1,)
        Grid points.
    t_grid : ndarray, shape (M,)
        Calendar-time values.

    Returns
    -------
    S_t : ndarray, shape (M,)
        Heston close process on the calendar-time grid.
    """
    X_t = invert_monotone_function(Y, x_grid, t_grid)
    log_Z = np.log(np.maximum(Z, 1e-300))
    log_S = np.interp(X_t, x_grid, log_Z)
    return np.exp(log_S)
