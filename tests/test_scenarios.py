"""Tests for src/scenarios.py."""

import pytest
from dataclasses import fields

from src.scenarios import (
    BASELINE,
    NIG_IMPLIED,
    get_scenario,
    get_all_scenarios,
    Scenario,
)

_EXPECTED_SCENARIO_NAMES = {
    "BASELINE", "NEG_CORR", "NIG_IMPLIED",
    "RHO_MINUS_ONE", "RHO_PLUS_ONE", "GAMMA_ZERO", "GAMMA_LARGE",
}

_REQUIRED_FIELDS = {"name", "s", "r", "q", "sigma", "rho", "gamma"}


def test_get_scenario_baseline():
    sc = get_scenario("BASELINE")
    assert sc.s == pytest.approx(1.16)
    assert sc.r == pytest.approx(0.05)
    assert sc.q == pytest.approx(0.02)
    assert sc.sigma == pytest.approx(0.07)
    assert sc.rho == pytest.approx(0.05)
    assert sc.gamma == pytest.approx(0.2)


def test_nig_scenario_params():
    sc = NIG_IMPLIED
    assert sc.sigma > 0, f"NIG sigma={sc.sigma} must be positive"
    assert -1.0 < sc.rho < 1.0, f"NIG rho={sc.rho} must be in (-1, 1)"
    assert sc.gamma > 0, f"NIG gamma={sc.gamma} must be positive"


def test_get_all_scenarios():
    all_sc = get_all_scenarios()
    assert len(all_sc) == 7, f"Expected 7 scenarios, got {len(all_sc)}"
    names = {sc.name for sc in all_sc}
    assert names == _EXPECTED_SCENARIO_NAMES, (
        f"Unexpected scenario names: {names ^ _EXPECTED_SCENARIO_NAMES}"
    )


def test_scenario_dataclass_fields():
    all_sc = get_all_scenarios()
    field_names = {f.name for f in fields(Scenario)}
    assert field_names == _REQUIRED_FIELDS, (
        f"Scenario fields {field_names} do not match expected {_REQUIRED_FIELDS}"
    )
    for sc in all_sc:
        for fname in _REQUIRED_FIELDS:
            assert hasattr(sc, fname), f"Scenario {sc.name} missing field '{fname}'"
