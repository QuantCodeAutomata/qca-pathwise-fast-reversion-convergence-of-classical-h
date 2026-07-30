"""Scenario management for FEH/FRH Heston experiments.

Defines a standard set of named parameter configurations that span the
interesting corners of the FEH model parameter space.
"""

from dataclasses import dataclass

from .cf_feh_frh import nig_to_feh_params


@dataclass
class Scenario:
    """Container for a single FEH model parameter configuration.

    Attributes
    ----------
    name : str
        Human-readable identifier.
    s : float
        Initial spot price.
    r : float
        Risk-free rate.
    q : float
        Continuous dividend yield.
    sigma : float
        Volatility parameter.
    rho : float
        Correlation between the price and clock Brownian motions.
    gamma : float
        Vol-of-time parameter (>= 0).
    """

    name: str
    s: float
    r: float
    q: float
    sigma: float
    rho: float
    gamma: float

    def to_params(self) -> dict:
        """Return a plain dict suitable for model functions."""
        return {
            "s": self.s,
            "r": self.r,
            "q": self.q,
            "sigma": self.sigma,
            "rho": self.rho,
            "gamma": self.gamma,
        }


# ---------------------------------------------------------------------------
# NIG-implied FEH parameters (computed once at module load)
# ---------------------------------------------------------------------------
_nig_feh = nig_to_feh_params(alpha=40.0, beta=6.0, delta_NIG=11.0)

# ---------------------------------------------------------------------------
# Named scenarios
# ---------------------------------------------------------------------------

BASELINE = Scenario(
    name="BASELINE",
    s=1.16,
    r=0.05,
    q=0.02,
    sigma=0.07,
    rho=0.05,
    gamma=0.2,
)

NEG_CORR = Scenario(
    name="NEG_CORR",
    s=1.16,
    r=0.05,
    q=0.02,
    sigma=0.07,
    rho=-0.7,
    gamma=0.2,
)

NIG_IMPLIED = Scenario(
    name="NIG_IMPLIED",
    s=1.0,
    r=0.05,
    q=0.0,
    sigma=_nig_feh["sigma"],
    rho=_nig_feh["rho"],
    gamma=_nig_feh["gamma"],
)

RHO_MINUS_ONE = Scenario(
    name="RHO_MINUS_ONE",
    s=1.16,
    r=0.05,
    q=0.02,
    sigma=0.07,
    rho=-1.0,
    gamma=0.2,
)

RHO_PLUS_ONE = Scenario(
    name="RHO_PLUS_ONE",
    s=1.16,
    r=0.05,
    q=0.02,
    sigma=0.07,
    rho=1.0,
    gamma=0.2,
)

GAMMA_ZERO = Scenario(
    name="GAMMA_ZERO",
    s=1.16,
    r=0.05,
    q=0.02,
    sigma=0.07,
    rho=0.05,
    gamma=0.0,
)

GAMMA_LARGE = Scenario(
    name="GAMMA_LARGE",
    s=1.16,
    r=0.05,
    q=0.02,
    sigma=0.07,
    rho=0.05,
    gamma=2.0,
)

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_REGISTRY: dict[str, Scenario] = {
    sc.name: sc
    for sc in (
        BASELINE,
        NEG_CORR,
        NIG_IMPLIED,
        RHO_MINUS_ONE,
        RHO_PLUS_ONE,
        GAMMA_ZERO,
        GAMMA_LARGE,
    )
}


def get_scenario(name: str) -> Scenario:
    """Look up a scenario by name.

    Parameters
    ----------
    name : str
        Scenario name (case-sensitive).

    Returns
    -------
    Scenario

    Raises
    ------
    KeyError
        If *name* is not a registered scenario.
    """
    if name not in _REGISTRY:
        raise KeyError(
            f"Unknown scenario '{name}'. "
            f"Available: {list(_REGISTRY)}"
        )
    return _REGISTRY[name]


def get_all_scenarios() -> list[Scenario]:
    """Return all registered scenarios in definition order.

    Returns
    -------
    list of Scenario
    """
    return list(_REGISTRY.values())
