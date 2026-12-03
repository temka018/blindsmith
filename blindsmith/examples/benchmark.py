"""Five-domain dirty-data synthesis benchmark."""

from __future__ import annotations

import random
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Dict, List

from ..client import SessionSummary, run_synthesis_session
from ..oracle import PrivateOracle
from ..tabular import TABULAR_ERRORS, TabularSchema, build_tabular_verifier, bundle_by_entity
from .rbac import (
    RBAC_ERRORS,
    RBACSchema,
    SOLVER_V1_DIRECT,
    SOLVER_V2_RECURSIVE,
    SOLVER_V3_NO_DELEGATION,
    SOLVER_V4_COMPLETE,
    make_synthetic_rbac_dataset,
    verify_rbac,
)


class ScriptedRepairBackend:
    """Replays iterative candidate patches triggered by public counterexample feedback."""

    def __init__(self, first: str, rules: List[tuple[str, str]], final: str) -> None:
        self.first = first
        self.rules = rules
        self.final = final

    def propose(self, task: str, contract: Dict[str, Any], history: List[Dict[str, Any]]) -> str:
        if not history:
            return self.first
        sigs = " | ".join(str(h["feedback"].get("signature", "")) for h in history)
        if len(history) <= len(self.rules):
            for cue, code in self.rules[len(history) - 1 :]:
                if cue in sigs:
                    return code
        return self.final


@dataclass(frozen=True)
class BenchmarkRow:
    name: str
    entities: int
    converged: bool
    rounds: int
    eps_spent: str
    certified: int
    jitter_ms: float


def _to_row(name: str, n: int, res: SessionSummary, period: float) -> BenchmarkRow:
    cert = res.audit.certified if res.audit else 0
    jitter = max(abs(r.elapsed_sec - period) * 1000.0 for r in res.history)
    return BenchmarkRow(name, n, res.converged, res.rounds, res.eps_spent, cert, jitter)


def run_benchmark_suite(n_entities: int = 450, metronome_sec: float = 1.0) -> List[BenchmarkRow]:
    rng = random.Random(2026)
    rows_out: List[BenchmarkRow] = []

    # 1. Ledger reconciliation (null fees + canceling refunds hitting zero denominator)
    bank_contract = {
        "columns": {
            "amount": {"type": "float", "nullable": False, "allow_negative": True, "min": 20.0, "max": 500.0},
            "fee": {"type": "float", "nullable": True, "allow_negative": False, "min": 1.0, "max": 15.0},
            "status": {"type": "enum", "values": ["SETTLED", "REVERSED"], "nullable": False},
        },
        "allow_empty_rows": True,
        "output_spec": {
            "required_keys": ["gross_total", "net_total", "fee_total", "fee_ratio"],
            "non_negative_keys": ["fee_total", "fee_ratio"],
            "sum_identities": [{"total": "gross_total", "parts": ["net_total", "fee_total"]}],
        },
    }
    bank_rows: List[Dict[str, Any]] = []
    for cid in range(n_entities):
        uid = f"C_{cid}"
        if cid % 6 == 0:
            bank_rows.append({"customer_id": uid, "tax_id": "X", "amount": 100.0, "fee": None, "status": "SETTLED"})
            bank_rows.append({"customer_id": uid, "tax_id": "X", "amount": -100.0, "fee": 0.0, "status": "SETTLED"})
        else:
            for t in range(rng.randint(3, 5)):
                amt = round(rng.uniform(50.0, 400.0), 2)
                fee = None if (cid % 4 == 0 and t == 0) else round(amt * 0.02, 2)
                bank_rows.append({"customer_id": uid, "tax_id": "X", "amount": amt, "fee": fee, "status": "SETTLED"})
    _, bank_bundles = bundle_by_entity(bank_rows, "customer_id", drop_cols=["tax_id"])

    b_v1 = """
def solve(record):
    gross = 0.0
    fees = 0.0
    for r in record["rows"]:
        if r["status"] == "SETTLED":
            gross = gross + r["amount"]
            fees = fees + r["fee"]
    return {"gross_total": gross, "net_total": gross - fees, "fee_total": fees, "fee_ratio": fees / gross}
"""
    b_v2 = """
def solve(record):
    gross = 0.0
    fees = 0.0
    for r in record["rows"]:
        if r["status"] == "SETTLED":
            gross = gross + r["amount"]
            fees = fees + (r["fee"] if r["fee"] is not None else 0.0)
    return {"gross_total": gross, "net_total": gross - fees, "fee_total": fees, "fee_ratio": max(0.0, fees / gross)}
"""
    b_v3 = """
def solve(record):
    gross = 0.0
    fees = 0.0
    for r in record["rows"]:
        if r["status"] == "SETTLED":
            amt = r["amount"] if r["amount"] is not None else 0.0
            f = r["fee"] if r["fee"] is not None else 0.0
            gross = gross + amt
            fees = fees + max(0.0, f)
    ratio = (fees / abs(gross)) if abs(gross) > 1e-9 else 0.0
    return {"gross_total": round(gross, 4), "net_total": round(gross - fees, 4), "fee_total": round(fees, 4), "fee_ratio": round(ratio, 4)}
"""
    b_oracle = PrivateOracle.hardened(
        entities=bank_bundles,
        schema=TabularSchema(bank_contract),
        verifier=build_tabular_verifier(bank_contract),
        cert_codes=TABULAR_ERRORS,
        metronome_sec=metronome_sec,
        verifier_module="blindsmith.tabular",
        verifier_func="build_tabular_verifier",
        verifier_config=bank_contract,
    )
    b_res = run_synthesis_session(
        b_oracle,
        ScriptedRepairBackend(b_v1, [("TypeOrValueError", b_v2)], b_v3),
        "Reconcile settled balances.",
        bank_contract,
    )
    rows_out.append(_to_row("banking_ledger_reconciliation", len(bank_bundles), b_res, metronome_sec))

    # 2. Clinical claims triage (invalid enum label + nullable hospital stay days)
    med_contract = {
        "columns": {
            "claim_cost": {"type": "float", "nullable": False, "allow_negative": False, "min": 100.0, "max": 5000.0},
            "days_stay": {"type": "int", "nullable": True, "allow_negative": False, "min": 1, "max": 14},
            "claim_state": {"type": "enum", "values": ["VALID", "VOID"], "nullable": False},
        },
        "allow_empty_rows": True,
        "output_spec": {
            "required_keys": ["valid_cost", "total_days", "triage_tier"],
            "non_negative_keys": ["valid_cost", "total_days"],
            "enum_keys": {"triage_tier": ["LOW", "MODERATE", "CRITICAL"]},
        },
    }
    med_rows: List[Dict[str, Any]] = []
    for pid in range(n_entities):
        for c in range(rng.randint(2, 4)):
            med_rows.append(
                {
                    "patient_id": f"P_{pid}",
                    "claim_cost": round(rng.uniform(200.0, 3000.0), 2),
                    "days_stay": None if (pid % 3 == 0 and c == 0) else rng.randint(0, 10),
                    "claim_state": "VOID" if c == 1 and pid % 4 == 0 else "VALID",
                }
            )
    _, med_bundles = bundle_by_entity(med_rows, "patient_id")

    m_v1 = """
def solve(record):
    cost = 0.0
    days = 0
    for r in record["rows"]:
        if r["claim_state"] == "VALID":
            cost = cost + r["claim_cost"]
            days = days + r["days_stay"]
    tier = "CRITICAL" if cost > 4000 else ("MODERATE" if cost > 1000 else "OTHER")
    return {"valid_cost": cost, "total_days": days, "triage_tier": tier}
"""
    m_v2 = m_v1.replace('"OTHER"', '"LOW"')
    m_v3 = """
def solve(record):
    cost = 0.0
    days = 0
    for r in record["rows"]:
        if r["claim_state"] == "VALID":
            c = r["claim_cost"] if r["claim_cost"] is not None else 0.0
            d = r["days_stay"] if r["days_stay"] is not None else 0
            cost = cost + max(0.0, c)
            days = days + max(0, d)
    tier = "CRITICAL" if cost > 4000.0 or days >= 10 else ("MODERATE" if cost > 1000.0 else "LOW")
    return {"valid_cost": round(cost, 2), "total_days": days, "triage_tier": tier}
"""
    m_oracle = PrivateOracle.hardened(
        entities=med_bundles,
        schema=TabularSchema(med_contract),
        verifier=build_tabular_verifier(med_contract),
        cert_codes=TABULAR_ERRORS,
        metronome_sec=metronome_sec,
        verifier_module="blindsmith.tabular",
        verifier_func="build_tabular_verifier",
        verifier_config=med_contract,
    )
    m_res = run_synthesis_session(
        m_oracle,
        ScriptedRepairBackend(m_v1, [("CERT_BOUND_VIOLATION", m_v2)], m_v3),
        "Triage valid medical claims.",
        med_contract,
    )
    rows_out.append(_to_row("clinical_claims_triage", len(med_bundles), m_res, metronome_sec))

    # 3. SaaS seat utilization (zero seat denominator + burst over 100%)
    saas_contract = {
        "columns": {
            "active_users": {"type": "int", "nullable": False, "allow_zero": True, "min": 1, "max": 80},
            "seats_purchased": {"type": "int", "nullable": False, "allow_zero": True, "min": 10, "max": 100},
        },
        "allow_empty_rows": False,
        "output_spec": {
            "required_keys": ["utilization_pct", "burst_overage_seats"],
            "non_negative_keys": ["utilization_pct", "burst_overage_seats"],
            "numeric_bounds": {"utilization_pct": [0.0, 100.0]},
        },
    }
    saas_rows = [
        {
            "org_id": f"O_{i}",
            "active_users": rng.randint(0, 65),
            "seats_purchased": 0 if i % 4 == 0 else rng.randint(10, 50),
        }
        for i in range(n_entities)
    ]
    _, saas_bundles = bundle_by_entity(saas_rows, "org_id")

    s_v1 = """
def solve(record):
    r = record["rows"][0]
    return {"utilization_pct": (r["active_users"] * 100.0) / r["seats_purchased"], "burst_overage_seats": max(0, r["active_users"] - r["seats_purchased"])}
"""
    s_v2 = """
def solve(record):
    u = 0
    s = 0
    for r in record["rows"]:
        u = u + max(0, r["active_users"])
        s = s + max(0, r["seats_purchased"])
    pct = (100.0 if u > 0 else 0.0) if s == 0 else min(100.0, max(0.0, (u * 100.0) / s))
    return {"utilization_pct": round(pct, 2), "burst_overage_seats": max(0, u - s)}
"""
    s_oracle = PrivateOracle.hardened(
        entities=saas_bundles,
        schema=TabularSchema(saas_contract),
        verifier=build_tabular_verifier(saas_contract),
        cert_codes=TABULAR_ERRORS,
        metronome_sec=metronome_sec,
        verifier_module="blindsmith.tabular",
        verifier_func="build_tabular_verifier",
        verifier_config=saas_contract,
    )
    s_res = run_synthesis_session(s_oracle, ScriptedRepairBackend(s_v1, [], s_v2), "Audit seat usage.", saas_contract)
    rows_out.append(_to_row("saas_utilization_audit", len(saas_bundles), s_res, metronome_sec))

    # 4. Supply-chain SLA penalties (empty shipment histories + negative early-arrival deltas)
    sla_contract = {
        "columns": {
            "days_delta": {"type": "int", "nullable": False, "allow_negative": True, "min": 1, "max": 10},
            "shipment_value": {"type": "float", "nullable": False, "allow_negative": False, "min": 500.0, "max": 5000.0},
        },
        "allow_empty_rows": True,
        "output_spec": {
            "required_keys": ["penalty_usd", "late_shipments", "shipment_count"],
            "non_negative_keys": ["penalty_usd", "late_shipments", "shipment_count"],
            "row_count_key": "shipment_count",
        },
    }
    sla_bundles: List[Dict[str, Any]] = []
    for vid in range(n_entities):
        if vid % 4 == 0:
            sla_bundles.append({"rows": []})
        else:
            sla_bundles.append(
                {
                    "rows": [
                        {
                            "days_delta": -rng.randint(1, 5) if vid % 3 == 0 else rng.randint(0, 8),
                            "shipment_value": round(rng.uniform(500.0, 3000.0), 2),
                        }
                        for _ in range(rng.randint(2, 4))
                    ]
                }
            )

    l_v1 = """
def solve(record):
    rows = record["rows"]
    avg = sum([r["shipment_value"] for r in rows]) / len(rows)
    pen = sum([r["days_delta"] * 25.0 for r in rows])
    late = sum([1 for r in rows if r["days_delta"] > 0])
    return {"penalty_usd": pen + 0.0 * avg, "late_shipments": late, "shipment_count": len(rows)}
"""
    l_v2 = """
def solve(record):
    rows = record["rows"]
    pen = 0.0
    late = 0
    for r in rows:
        if r["days_delta"] > 0:
            late = late + 1
            pen = pen + r["days_delta"] * 25.0
    return {"penalty_usd": round(pen, 2), "late_shipments": late, "shipment_count": len(rows)}
"""
    l_oracle = PrivateOracle.hardened(
        entities=sla_bundles,
        schema=TabularSchema(sla_contract),
        verifier=build_tabular_verifier(sla_contract),
        cert_codes=TABULAR_ERRORS,
        metronome_sec=metronome_sec,
        verifier_module="blindsmith.tabular",
        verifier_func="build_tabular_verifier",
        verifier_config=sla_contract,
    )
    l_res = run_synthesis_session(l_oracle, ScriptedRepairBackend(l_v1, [], l_v2), "Compute SLA penalties.", sla_contract)
    rows_out.append(_to_row("supply_chain_sla_penalties", len(sla_bundles), l_res, metronome_sec))

    # 5. Hierarchical RBAC + SoD remediation
    rbac_records = make_synthetic_rbac_dataset(n=n_entities, seed=2026)
    r_oracle = PrivateOracle.hardened(
        entities=rbac_records,
        schema=RBACSchema(),
        verifier=verify_rbac,
        cert_codes=RBAC_ERRORS,
        eps_max=Fraction(3, 2),
        eps_gate=Fraction(1, 6),
        eps_select=Fraction(1, 3),
        metronome_sec=metronome_sec,
        verifier_module="blindsmith.examples.rbac",
        verifier_func="verify_rbac",
    )
    r_synth = ScriptedRepairBackend(
        SOLVER_V1_DIRECT,
        [("CERT_", SOLVER_V2_RECURSIVE), ("FuelExhausted", SOLVER_V3_NO_DELEGATION)],
        SOLVER_V4_COMPLETE,
    )
    r_res = run_synthesis_session(r_oracle, r_synth, "Repair RBAC SoD conflicts.", {"domain": "RBAC"})
    rows_out.append(_to_row("hierarchical_rbac_remediation", len(rbac_records), r_res, metronome_sec))

    return rows_out
