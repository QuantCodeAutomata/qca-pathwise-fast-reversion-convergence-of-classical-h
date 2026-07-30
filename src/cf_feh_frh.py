"""FEH/FRH characteristic-function pricing via the Lewis formula.

The FEH log-price characteristic exponent is zeta_N(p); the full
T-maturity characteristic function is phi_T(p) = exp(zeta_N(p) * T).
Vanilla calls use the Lewis formula; digitals use the Gil-Pelaez formula.
"""

import numpy as np
from scipy.special import ndtr  # N(x) = standard normal CDF


# ---------------------------------------------------------------------------
# Characteristic function components
# ---------------------------------------------------------------------------

def zeta_N(
    p: complex,
    sigma: float,
    rho: float,
    gamma: float,
) -> complex:
    """Per-unit-time characteristic exponent of the FEH log-price.

    zeta_N(p) = -(sigma*rho/gamma)*1j*p
                + (1/gamma^2) * (1 - sqrt(D(p)))

    where  D(p) = (1 - 1j*sigma*rho*gamma*p)^2
                  + (sigma*gamma)^2 * (p^2 + 1j*p).

    At gamma = 0 the function returns the Black-Scholes limit
    -0.5 * sigma^2 * (p^2 + 1j*p).

    Parameters
    ----------
    p : complex
        Fourier / Laplace variable.
    sigma : float
        Volatility parameter.
    rho : float
        Correlation parameter.
    gamma : float
        Vol-of-time parameter.

    Returns
    -------
    complex
        Characteristic exponent value.
    """
    if gamma == 0.0:
        return -0.5 * sigma ** 2 * (p ** 2 + 1j * p)

    sg = sigma * gamma
    srg = sigma * rho * gamma

    D = (1.0 - 1j * srg * p) ** 2 + sg ** 2 * (p ** 2 + 1j * p)
    return -(sigma * rho / gamma) * 1j * p + (1.0 / gamma ** 2) * (1.0 - np.sqrt(D))


def phi_T(
    p: complex,
    T: float,
    sigma: float,
    rho: float,
    gamma: float,
) -> complex:
    """T-maturity characteristic function phi_T(p) = exp(zeta_N(p) * T).

    Parameters
    ----------
    p : complex
        Fourier / Laplace variable.
    T : float
        Time to maturity.
    sigma, rho, gamma : float
        FEH model parameters.

    Returns
    -------
    complex
        Characteristic function value.
    """
    return np.exp(zeta_N(p, sigma, rho, gamma) * T)


# ---------------------------------------------------------------------------
# Vanilla option pricing
# ---------------------------------------------------------------------------

def call_forward_price(
    K: float,
    T: float,
    params: dict,
    U_max: float = 200.0,
    n_quad: int = 2000,
) -> float:
    """Undiscounted European call price via the Lewis formula.

    V(K, T) = F - (1/pi) * sqrt(F*K)
              * integral_0^U_max Re[exp(-i*u*k) * phi_T(u - 0.5j) / (u^2 + 0.25)] du

    where  F = s * exp((r - q) * T)  and  k = log(K / F).

    Parameters
    ----------
    K : float
        Strike price.
    T : float
        Time to maturity.
    params : dict
        Keys: s, r, q, sigma, rho, gamma.
    U_max : float
        Upper truncation for the integral.
    n_quad : int
        Number of quadrature nodes.

    Returns
    -------
    float
        Undiscounted call forward price.
    """
    s = params["s"]
    r = params["r"]
    q = params["q"]
    sigma = params["sigma"]
    rho = params["rho"]
    gamma = params["gamma"]

    F = s * np.exp((r - q) * T)
    k = np.log(K / F)

    u_grid = np.linspace(0.0, U_max, n_quad)
    # Vectorised: pass complex array directly to zeta_N / phi_T
    p_vec = u_grid.astype(complex) - 0.5j
    cf_vals = np.exp(zeta_N(p_vec, sigma, rho, gamma) * T)
    kernel = np.exp(-1j * u_grid * k) * cf_vals / (u_grid ** 2 + 0.25)
    integral = np.trapz(np.real(kernel), u_grid)
    return F - (1.0 / np.pi) * np.sqrt(F * K) * integral


def digital_put_forward_price(
    K: float,
    T: float,
    params: dict,
    U_max: float = 200.0,
    n_quad: int = 2000,
) -> float:
    """Undiscounted digital put forward price via the Gil-Pelaez formula.

    V(K, T) = 0.5 - (1/pi)
              * integral_{epsilon_u}^{U_max} Re[exp(-i*u*k) * phi_T(u) / (i*u)] du

    where k = log(K / F).  The integrand singularity at u = 0 is avoided by
    starting the grid at epsilon_u = 1e-8.

    Parameters
    ----------
    K : float
        Strike price.
    T : float
        Time to maturity.
    params : dict
        Keys: s, r, q, sigma, rho, gamma.
    U_max : float
        Upper truncation for the integral.
    n_quad : int
        Number of quadrature nodes.

    Returns
    -------
    float
        Undiscounted digital-put forward price (probability S_T <= K).
    """
    s = params["s"]
    r = params["r"]
    q = params["q"]
    sigma = params["sigma"]
    rho = params["rho"]
    gamma = params["gamma"]

    F = s * np.exp((r - q) * T)
    k = np.log(K / F)

    epsilon_u = 1e-8
    u_grid = np.linspace(epsilon_u, U_max, n_quad)
    # Vectorised: pass real array as complex to zeta_N
    p_vec = u_grid.astype(complex)
    cf_vals = np.exp(zeta_N(p_vec, sigma, rho, gamma) * T)
    kernel = np.exp(-1j * u_grid * k) * cf_vals / (1j * u_grid)
    integral = np.trapz(np.real(kernel), u_grid)
    return 0.5 - (1.0 / np.pi) * integral


# ---------------------------------------------------------------------------
# Black-Scholes benchmarks
# ---------------------------------------------------------------------------

def bs_call_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma_bs: float,
) -> float:
    """Black-Scholes undiscounted call forward price.

    Parameters
    ----------
    S, K : float
        Spot and strike.
    T : float
        Time to maturity.
    r, q : float
        Risk-free rate and dividend yield.
    sigma_bs : float
        Black-Scholes implied volatility.

    Returns
    -------
    float
        Undiscounted call price S*exp(-q*T)*N(d1) - K*exp(-r*T)*N(d2)
        (present-valued).
    """
    if T <= 0.0 or sigma_bs <= 0.0:
        return max(S - K, 0.0)

    F = S * np.exp((r - q) * T)
    sqrt_T = np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sigma_bs ** 2 * T) / (sigma_bs * sqrt_T)
    d2 = d1 - sigma_bs * sqrt_T

    call = F * ndtr(d1) - K * ndtr(d2)
    return call


def bs_digital_put_price(
    S: float,
    K: float,
    T: float,
    r: float,
    q: float,
    sigma_bs: float,
) -> float:
    """Black-Scholes undiscounted digital put (cash-or-nothing) forward price.

    Returns the forward probability P(S_T <= K) under BS dynamics.

    Parameters
    ----------
    S, K : float
        Spot and strike.
    T : float
        Time to maturity.
    r, q : float
        Risk-free rate and dividend yield.
    sigma_bs : float
        Black-Scholes implied volatility.

    Returns
    -------
    float
        N(-d2), the risk-neutral probability that S_T <= K.
    """
    if T <= 0.0 or sigma_bs <= 0.0:
        return 1.0 if S <= K else 0.0

    F = S * np.exp((r - q) * T)
    d2 = (np.log(F / K) - 0.5 * sigma_bs ** 2 * T) / (sigma_bs * np.sqrt(T))
    return ndtr(-d2)


# ---------------------------------------------------------------------------
# Consistency checks and parameter conversion
# ---------------------------------------------------------------------------

def check_martingale(params: dict) -> float:
    """Verify the FEH martingale condition by checking |zeta_N(-1j)| ≈ 0.

    The condition phi_T(-1j) = 1 (i.e., E[S_T / F] = 1) is equivalent
    to zeta_N(-1j) = 0.

    Parameters
    ----------
    params : dict
        Keys: sigma, rho, gamma.

    Returns
    -------
    float
        Absolute value |zeta_N(-1j)|; should be near machine epsilon.
    """
    sigma = params["sigma"]
    rho = params["rho"]
    gamma = params["gamma"]
    val = zeta_N(-1j, sigma, rho, gamma)
    return abs(val)


def nig_to_feh_params(
    alpha: float,
    beta: float,
    delta_NIG: float,
) -> dict:
    """Convert NIG Lévy parameters to FEH model parameters.

    Formulae:
        mu   = -delta_NIG * (sqrt(alpha^2 - beta^2)
                             - sqrt(alpha^2 - (beta + 1)^2))
        sigma^2 = 1 / (delta_NIG * (delta_NIG^2 + mu^2)
                        * sqrt(alpha^2 - beta^2))
        rho  = -mu / sqrt(delta_NIG^2 + mu^2)
        gamma^2 = 1 / (delta_NIG * sqrt(alpha^2 - beta^2))

    Parameters
    ----------
    alpha : float
        NIG steepness parameter (alpha > |beta|).
    beta : float
        NIG asymmetry parameter.
    delta_NIG : float
        NIG scale parameter (delta > 0).

    Returns
    -------
    dict with keys: sigma, rho, gamma.
    """
    psi0 = np.sqrt(alpha ** 2 - beta ** 2)
    psi1 = np.sqrt(alpha ** 2 - (beta + 1.0) ** 2)

    mu = -delta_NIG * (psi0 - psi1)

    denom_sq = delta_NIG ** 2 + mu ** 2
    sigma_sq = 1.0 / (delta_NIG * denom_sq * psi0)
    rho = -mu / np.sqrt(denom_sq)
    gamma_sq = 1.0 / (delta_NIG * psi0)

    return {
        "sigma": float(np.sqrt(sigma_sq)),
        "rho": float(rho),
        "gamma": float(np.sqrt(gamma_sq)),
    }
