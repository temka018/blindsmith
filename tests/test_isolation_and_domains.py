"""Process isolation, constant-time metronome, entity bundling, and 5-domain tests."""

from __future__ import annotations

from fractions import Fraction

import pytest

from blindsmith.examples.benchmark import run_benchmark_suite
from blindsmith.examples.rbac import (
    RBAC_ERRORS,
    RBACSchema,
    SOLVER_V4_COMPLETE,
    make_synthetic_rbac_dataset,
    verify_rbac,
)
from blindsmith.oracle import Decision, PopulationTooSmallError, PrivateOracle
from blindsmith.tabular import TABULAR_ERRORS, TabularSchema, build_tabular_verifier, bundle_by_entity

CYCLIC_LIST_BOMB = """
def solve(record):
    a = []
    a.append(a)
    b = []
    b.append(b)
    eq = (a == b)
    return {"kept_roles": [], "certificate": {"blocking_conflicts": {}}}
"""

HEAVY_SOLVER = SOLVER_V4_COMPLETE.replace(
    "def solve(record):",
    """def solve(record):
    acc = 0
    for i in range(1500):
        acc = acc + i
""",
)


def test_process_worker_contains_cyclic_container_recursion() -> None:
    ds = make_synthetic_rbac_dataset(n=300, seed=11)
    oracle = PrivateOracle.hardened(
        entities=ds,
        schema=RBACSchema(),
        verifier=verify_rbac,
        cert_codes=RBAC_ERRORS,
        metronome_sec=0.8,
        verifier_module="blindsmith.examples.rbac",
        verifier_func="verify_rbac",
    )
    oracle.use_preshield = False
    res = oracle.evaluate(CYCLIC_LIST_BOMB, seed=5)
    assert res.decision == Decision.COUNTEREXAMPLE
    assert res.signature is not None and res.signature.code == "FuelExhausted"


def test_metronome_equalizes_response_latency() -> None:
    ds = make_synthetic_rbac_dataset(n=300, seed=12)
    period = 1.40
    oracle = PrivateOracle.hardened(
        entities=ds,
        schema=RBACSchema(),
        verifier=verify_rbac,
        cert_codes=RBAC_ERRORS,
        eps_max=Fraction(2, 1),
        metronome_sec=period,
        verifier_module="blindsmith.examples.rbac",
        verifier_func="verify_rbac",
    )
    r_bad = oracle.evaluate("import sys\ndef solve(r): pass")
    r_fast = oracle.evaluate(SOLVER_V4_COMPLETE)
    r_heavy = oracle.evaluate(HEAVY_SOLVER)

    assert abs(r_bad.elapsed_sec - period) < 0.080
    assert abs(r_fast.elapsed_sec - period) < 0.080
    assert abs(r_heavy.elapsed_sec - period) < 0.080
    assert abs(r_heavy.elapsed_sec - r_fast.elapsed_sec) < 0.060


def test_population_floor_rejects_small_datasets() -> None:
    small = make_synthetic_rbac_dataset(n=25, seed=99)
    with pytest.raises(PopulationTooSmallError):
        PrivateOracle.hardened(
            entities=small,
            schema=RBACSchema(),
            verifier=verify_rbac,
            cert_codes=RBAC_ERRORS,
            verifier_module="blindsmith.examples.rbac",
            verifier_func="verify_rbac",
        )


def test_entity_bundling_caps_multi_row_customer_influence() -> None:
    contract = {
        "columns": {"amount": {"type": "float", "nullable": False, "allow_negative": False}},
        "allow_empty_rows": False,
        "output_spec": {"required_keys": ["total"], "non_negative_keys": ["total"]},
    }
    rows = [{"customer_id": "WHALE", "amount": 77777.77} for _ in range(120)]
    for i in range(349):
        rows.append({"customer_id": f"C_{i}", "amount": 50.0})
        rows.append({"customer_id": f"C_{i}", "amount": 75.0})

    _, bundles = bundle_by_entity(rows, entity_col="customer_id", max_rows_per_entity=50)
    assert len(bundles) == 350
    assert len(bundles[0]["rows"]) == 50
    assert "customer_id" not in bundles[0]["rows"][0]

    probe = """
def solve(record):
    s = 0.0
    for r in record["rows"]:
        if r["amount"] == 77777.77:
            assert False
        s = s + r["amount"]
    return {"total": s}
"""
    oracle = PrivateOracle.hardened(
        entities=bundles,
        schema=TabularSchema(contract),
        verifier=build_tabular_verifier(contract),
        cert_codes=TABULAR_ERRORS,
        metronome_sec=0.6,
        verifier_module="blindsmith.tabular",
        verifier_func="build_tabular_verifier",
        verifier_config=contract,
    )
    assert oracle.evaluate(probe, seed=3).decision == Decision.ACCEPTED


def test_five_domain_benchmark_converges() -> None:
    rows = run_benchmark_suite(n_entities=320, metronome_sec=1.4)
    assert len(rows) == 5
    for r in rows:
        assert r.converged is True
        assert r.certified == 320
        assert r.jitter_ms < 85.0
