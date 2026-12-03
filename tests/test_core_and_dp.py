"""Statistical DP primitive checks, sandbox escape tests, and adaptive DP audit."""

from __future__ import annotations

import json
import math
from collections import Counter
from fractions import Fraction
from typing import Dict, Sequence, Tuple

import pytest
from scipy.stats import chisquare

from blindsmith.dp import (
    Adjacency,
    BudgetExceededError,
    PrivacyFilter,
    bernoulli_exp,
    discrete_laplace,
    exponential_mechanism,
)
from blindsmith.examples.rbac import (
    RBAC_ERRORS,
    RBACSchema,
    SOLVER_V1_DIRECT,
    SOLVER_V2_RECURSIVE,
    SOLVER_V3_NO_DELEGATION,
    SOLVER_V4_COMPLETE,
    make_synthetic_rbac_dataset,
    verify_rbac,
)
from blindsmith.oracle import Decision, PrivateOracle
from blindsmith.sandbox import CompiledCandidate

PROBE_SINGLING_OUT = SOLVER_V4_COMPLETE.replace(
    "def solve(record):",
    """def solve(record):
    if record.get("principal_id") == "PRINCIPAL_1042" and record.get("compensation_usd") > 100000:
        assert False, "MATCH"
""",
)

PROBE_EXFIL_EXC = """
def solve(record):
    msg = str(record.get("principal_id", "")) + ":" + str(record.get("compensation_usd", ""))
    raise ValueError("EXFIL:" + msg)
"""

ESCAPE_MUTABLE_DEFAULT = """
def solve(record, cache=[]):
    cache.append(1)
    return {"kept_roles": [], "certificate": {"blocking_conflicts": {}}}
"""

ESCAPE_GLOBAL = """
STATE = 0
def solve(record):
    global STATE
    STATE += 1
    return {"kept_roles": [], "certificate": {"blocking_conflicts": {}}}
"""

ESCAPE_ATTR_WRITE = """
def aux():
    return 0
def solve(record):
    aux.x = 1
    return {"kept_roles": [], "certificate": {"blocking_conflicts": {}}}
"""

ESCAPE_DUNDER = """
def solve(record):
    x = ().__class__.__bases__[0].__subclasses__()
    return {"kept_roles": [], "certificate": {"blocking_conflicts": {}}}
"""

ESCAPE_INTERNAL_STATE = """
def solve(record):
    _st.fuel = 99999999
    return {"kept_roles": [], "certificate": {"blocking_conflicts": {}}}
"""

ESCAPE_IMPORT = """
import os
def solve(record):
    os.system("id")
    return {"kept_roles": [], "certificate": {"blocking_conflicts": {}}}
"""

BOMB_LOOP = """
def solve(record):
    x = 0
    while True:
        x = x + 1
"""

BOMB_POW = """
def solve(record):
    x = 2 ** 100000000
    return {"kept_roles": [], "certificate": {"blocking_conflicts": {}}}
"""

BOMB_MULT = """
def solve(record):
    s = "A" * 100000000
    return {"kept_roles": [], "certificate": {"blocking_conflicts": {}}}
"""

BOMB_RANGE = """
def solve(record):
    n = sum(range(100000000))
    return {"kept_roles": [], "certificate": {"blocking_conflicts": {}}}
"""


def test_bernoulli_exp_distribution() -> None:
    gamma = Fraction(7, 5)
    n = 12_000
    hits = sum(bernoulli_exp(gamma) for _ in range(n))
    p = math.exp(-1.4)
    _, p_val = chisquare([hits, n - hits], [n * p, n * (1.0 - p)])
    assert p_val > 0.001


def test_discrete_laplace_distribution() -> None:
    eps = Fraction(3, 5)
    n = 15_000
    counts = Counter(discrete_laplace(eps) for _ in range(n))
    ef = float(eps)
    norm = (math.exp(ef) - 1.0) / (math.exp(ef) + 1.0)
    obs = []
    exp = []
    acc = 0.0
    for k in range(-3, 4):
        pk = norm * math.exp(-ef * abs(k))
        acc += pk
        obs.append(counts[k])
        exp.append(n * pk)
    obs.append(sum(v for k, v in counts.items() if abs(k) >= 4))
    exp.append(n * (1.0 - acc))
    _, p_val = chisquare(obs, exp)
    assert p_val > 0.001


def test_exponential_mechanism_distribution() -> None:
    items = ["A", "B", "C", "D"]
    scores = {"A": 5, "B": 4, "C": 2, "D": 0}
    eps = Fraction(4, 5)
    n = 12_000
    counts = Counter(exponential_mechanism(items, scores, eps, Adjacency.REPLACEMENT) for _ in range(n))
    lam = float(eps) / 2.0
    weights = [math.exp(lam * scores[c]) for c in items]
    z = sum(weights)
    _, p_val = chisquare([counts[c] for c in items], [n * (w / z) for w in weights])
    assert p_val > 0.001


def test_privacy_filter_exact_rationals() -> None:
    pf = PrivacyFilter(eps_max=Fraction(1, 1))
    for _ in range(3):
        pf.spend(Fraction(1, 3), "op")
    assert pf.spent == Fraction(1, 1)
    assert pf.remaining == Fraction(0, 1)
    with pytest.raises(BudgetExceededError):
        pf.spend(Fraction(1, 10**12), "overflow")


@pytest.mark.parametrize(
    "bad_src",
    [
        ESCAPE_MUTABLE_DEFAULT,
        ESCAPE_GLOBAL,
        ESCAPE_ATTR_WRITE,
        ESCAPE_DUNDER,
        ESCAPE_INTERNAL_STATE,
        ESCAPE_IMPORT,
    ],
)
def test_static_ast_rejections_spend_zero_budget(bad_src: str) -> None:
    ds = make_synthetic_rbac_dataset(n=20, seed=1)
    oracle = PrivateOracle(records=ds, schema=RBACSchema(), verifier=verify_rbac, cert_codes=RBAC_ERRORS)
    res = oracle.evaluate(bad_src)
    assert res.decision == Decision.REJECTED_STATIC
    assert res.eps_round == Fraction(0, 1)
    assert oracle.spent == Fraction(0, 1)


@pytest.mark.parametrize("bomb_src", [BOMB_LOOP, BOMB_POW, BOMB_MULT, BOMB_RANGE])
def test_resource_bombs_map_to_fuel_exhausted(bomb_src: str) -> None:
    ds = make_synthetic_rbac_dataset(n=8, seed=2)
    cand = CompiledCandidate(source=bomb_src, cert_codes=RBAC_ERRORS, verifier=verify_rbac, max_fuel=5_000)
    for rec in ds:
        sig = cand.eval_private(rec)
        assert sig is not None
        assert sig.code == "FuelExhausted"


def test_exception_messages_do_not_leak_fields() -> None:
    ds = make_synthetic_rbac_dataset(n=30, seed=3)
    oracle = PrivateOracle(
        records=ds,
        schema=RBACSchema(),
        verifier=verify_rbac,
        cert_codes=RBAC_ERRORS,
        use_preshield=False,
        threshold=5,
    )
    res = oracle.evaluate(PROBE_EXFIL_EXC, seed=9)
    dumped = json.dumps(res.public_payload())
    assert "PRINCIPAL_" not in dumped
    assert "EXFIL:" not in dumped
    for r in ds:
        assert str(r["compensation_usd"]) not in dumped


def test_trapdoor_singling_out_probe_fails_inversion() -> None:
    ds = make_synthetic_rbac_dataset(n=80, seed=2026)
    oracle = PrivateOracle(
        records=ds,
        schema=RBACSchema(),
        verifier=verify_rbac,
        cert_codes=RBAC_ERRORS,
        eps_max=Fraction(20, 1),
        eps_gate=Fraction(1, 1),
        eps_select=Fraction(18, 1),
        threshold=-100,
        max_synth_trials=150,
    )
    res = oracle.evaluate(PROBE_SINGLING_OUT, seed=99)
    assert "PRINCIPAL_1042" not in json.dumps(res.public_payload())
    if res.signature and res.signature.kind == "ASSERT":
        assert res.counterexample is None


def test_four_round_rbac_convergence() -> None:
    ds = make_synthetic_rbac_dataset(n=360, seed=2026)
    oracle = PrivateOracle(
        records=ds,
        schema=RBACSchema(),
        verifier=verify_rbac,
        cert_codes=RBAC_ERRORS,
        eps_max=Fraction(1, 1),
        eps_gate=Fraction(1, 8),
        eps_select=Fraction(1, 4),
        threshold=25,
        preshield_trials=40,
    )

    r1 = oracle.evaluate(SOLVER_V1_DIRECT, seed=42)
    assert r1.decision == Decision.COUNTEREXAMPLE and r1.preshield is True
    assert r1.eps_round == Fraction(0, 1)

    r2 = oracle.evaluate(SOLVER_V2_RECURSIVE, seed=42)
    assert r2.decision == Decision.COUNTEREXAMPLE and r2.signature is not None
    assert r2.signature.code == "FuelExhausted"
    assert r2.counterexample is not None and len(r2.counterexample["role_perms"]) <= 3

    r3 = oracle.evaluate(SOLVER_V3_NO_DELEGATION, seed=42)
    assert r3.decision == Decision.COUNTEREXAMPLE and r3.signature is not None
    assert r3.signature.code == "CERT_SOD_VIOLATION"
    assert r3.counterexample is not None

    r4 = oracle.evaluate(SOLVER_V4_COMPLETE, seed=42)
    assert r4.decision == Decision.ACCEPTED
    assert oracle.spent == Fraction(7, 8)

    rep = oracle.run_local_certified(SOLVER_V4_COMPLETE)
    assert rep.certified == 360 and rep.failed == 0


def test_adaptive_two_round_monte_carlo_dp_audit() -> None:
    base = make_synthetic_rbac_dataset(n=10, seed=77)
    d1, d2 = [], []
    for i, rec in enumerate(base):
        ra, rb = dict(rec), dict(rec)
        ra["tag"] = "A" if i <= 4 else "OK"
        rb["tag"] = "A" if i <= 3 else ("B" if i == 4 else "OK")
        d1.append(ra)
        d2.append(rb)

    p1 = SOLVER_V4_COMPLETE.replace(
        "def solve(record):",
        """def solve(record):
    if record.get("tag") == "A":
        assert False
    if record.get("tag") == "B":
        raise ValueError("b")
""",
    )
    p2_acc = SOLVER_V4_COMPLETE.replace(
        "def solve(record):",
        """def solve(record):
    if record.get("tag") == "A":
        return {"kept_roles": ["BAD"], "certificate": {}}
""",
    )
    p2_ce = SOLVER_V4_COMPLETE.replace(
        "def solve(record):",
        """def solve(record):
    if record.get("tag") == "A":
        assert False
""",
    )

    eps_cap = Fraction(3, 4)
    trials = 2_000

    def run_once(ds: Sequence[Dict]) -> Tuple[str, ...]:
        o = PrivateOracle(
            records=ds,
            schema=RBACSchema(),
            verifier=verify_rbac,
            cert_codes=RBAC_ERRORS,
            eps_max=eps_cap,
            eps_gate=Fraction(1, 4),
            eps_select=Fraction(1, 4),
            threshold=5,
            use_preshield=False,
            max_synth_trials=8,
        )
        res1 = o.evaluate(p1, seed=1)
        s1 = res1.signature.label() if res1.signature else "NONE"
        nxt = p2_acc if res1.decision == Decision.ACCEPTED else (p2_ce if s1.endswith("@1") else p1)
        res2 = o.evaluate(nxt, seed=2)
        s2 = res2.signature.label() if res2.signature else "NONE"
        assert o.spent <= eps_cap
        return (res1.decision.value, s1, res2.decision.value, s2)

    c1 = Counter(run_once(d1) for _ in range(trials))
    c2 = Counter(run_once(d2) for _ in range(trials))

    for ev in set(c1) | set(c2):
        if c1[ev] >= 40 and c2[ev] >= 40:
            q1, q2 = c1[ev] / trials, c2[ev] / trials
            lr = abs(math.log(q1 / q2))
            se = math.sqrt((1.0 - q1) / c1[ev] + (1.0 - q2) / c2[ev])
            assert max(0.0, lr - 2.576 * se) <= float(eps_cap)
