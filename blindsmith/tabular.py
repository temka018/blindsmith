"""Entity-level row bundling and declarative schema/verifier builder for tabular data."""

from __future__ import annotations

import copy
import math
import random
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .fuzzer import DomainSchema

TABULAR_ERRORS: Tuple[str, ...] = (
    "CERT_MALFORMED_OUTPUT",
    "CERT_NAN_OR_INF",
    "CERT_MISSING_KEYS",
    "CERT_BOUND_VIOLATION",
    "CERT_INVARIANT_MISMATCH",
)


def bundle_by_entity(
    rows: Sequence[Dict[str, Any]],
    entity_col: str,
    max_rows_per_entity: int = 50,
    drop_cols: Sequence[str] = (),
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Group flat rows into per-entity `{"rows": [...]}` records and strip ID columns."""
    if not entity_col:
        raise ValueError("entity_col is required")
    if max_rows_per_entity < 1:
        raise ValueError("max_rows_per_entity must be >= 1")

    excluded = set(drop_cols) | {entity_col}
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    ids: List[str] = []

    for i, row in enumerate(rows):
        if entity_col not in row or row[entity_col] in (None, ""):
            raise ValueError(f"row {i} missing entity identifier {entity_col!r}")
        key = str(row[entity_col])
        if key not in buckets:
            ids.append(key)
        if len(buckets[key]) < max_rows_per_entity:
            buckets[key].append({k: copy.deepcopy(v) for k, v in row.items() if k not in excluded})

    return ids, [{"rows": buckets[k]} for k in ids]


def build_tabular_verifier(contract: Dict[str, Any]) -> Callable[[Dict[str, Any], Any], Optional[str]]:
    spec = contract.get("output_spec", {})
    req = list(spec.get("required_keys", []))
    non_neg = list(spec.get("non_negative_keys", []))
    bounds: Dict[str, List[float]] = spec.get("numeric_bounds", {})
    enums: Dict[str, List[str]] = spec.get("enum_keys", {})
    sums: List[Dict[str, Any]] = spec.get("sum_identities", [])
    count_key: Optional[str] = spec.get("row_count_key")

    def verify(record: Dict[str, Any], out: Any) -> Optional[str]:
        if not isinstance(out, dict):
            return "CERT_MALFORMED_OUTPUT"

        for k in req:
            if k not in out or out[k] is None:
                return "CERT_MISSING_KEYS"

        for v in out.values():
            if not isinstance(v, bool) and isinstance(v, (int, float)):
                if math.isnan(v) or math.isinf(v):
                    return "CERT_NAN_OR_INF"

        for k in non_neg:
            v = out.get(k)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v < -1e-9:
                return "CERT_BOUND_VIOLATION"

        for k, lim in bounds.items():
            v = out.get(k)
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                return "CERT_BOUND_VIOLATION"
            if v < lim[0] - 1e-9 or v > lim[1] + 1e-9:
                return "CERT_BOUND_VIOLATION"

        for k, allowed in enums.items():
            if out.get(k) not in allowed:
                return "CERT_BOUND_VIOLATION"

        if count_key is not None and out.get(count_key) != len(record.get("rows", [])):
            return "CERT_INVARIANT_MISMATCH"

        for item in sums:
            tot = out.get(item["total"])
            if not isinstance(tot, (int, float)):
                return "CERT_MALFORMED_OUTPUT"
            acc = 0.0
            for part_k in item["parts"]:
                pv = out.get(part_k)
                if not isinstance(pv, (int, float)):
                    return "CERT_MALFORMED_OUTPUT"
                acc += float(pv)
            if abs(float(tot) - acc) > 1e-4:
                return "CERT_INVARIANT_MISMATCH"

        return None

    return verify


class TabularSchema(DomainSchema):
    def __init__(self, contract: Dict[str, Any]) -> None:
        self.contract = copy.deepcopy(contract)
        self.columns: Dict[str, Dict[str, Any]] = self.contract.get("columns", {})
        self.allow_empty: bool = bool(self.contract.get("allow_empty_rows", True))

    def _clean_val(self, spec: Dict[str, Any], rng: random.Random) -> Any:
        kind = spec.get("type", "float")
        if kind == "int":
            return rng.randint(int(spec.get("min", 1)), int(spec.get("max", 50)))
        if kind == "float":
            return round(rng.uniform(float(spec.get("min", 10.0)), float(spec.get("max", 500.0))), 2)
        if kind == "enum":
            return rng.choice(spec.get("values", ["A", "B"]))
        if kind == "bool":
            return rng.choice([True, False])
        return "VAL"

    def _dirty_val(self, spec: Dict[str, Any], rng: random.Random) -> Any:
        if spec.get("nullable", False) and rng.random() < 0.28:
            return None

        kind = spec.get("type", "float")
        if kind == "int":
            vals = [0, 1, 2, 10]
            if spec.get("allow_negative", False):
                vals.extend([-1, -10])
            if not spec.get("allow_zero", True):
                vals = [x for x in vals if x != 0] or [1]
            return rng.choice(vals)
        if kind == "float":
            vals_f = [0.0, 0.01, 10.0, 100.0]
            if spec.get("allow_negative", False):
                vals_f.extend([-25.0, -100.0])
            if not spec.get("allow_zero", True):
                vals_f = [x for x in vals_f if x != 0.0] or [1.0]
            return rng.choice(vals_f)
        if kind == "enum":
            opts = list(spec.get("values", ["A", "B"]))
            if spec.get("allow_unknown_enum", False) and rng.random() < 0.25:
                opts.append("UNKNOWN")
            return rng.choice(opts)
        if kind == "bool":
            return rng.choice([True, False])
        return rng.choice(["", "ITEM", " item "])

    def sample_baseline(self, rng: random.Random) -> Dict[str, Any]:
        n = rng.randint(2, 4)
        return {
            "rows": [
                {col: self._clean_val(spec, rng) for col, spec in self.columns.items()}
                for _ in range(n)
            ]
        }

    def sample_exploratory(self, rng: random.Random) -> Dict[str, Any]:
        if self.allow_empty and rng.random() < 0.18:
            return {"rows": []}
        n = rng.randint(1, 5)
        return {
            "rows": [
                {col: self._dirty_val(spec, rng) for col, spec in self.columns.items()}
                for _ in range(n)
            ]
        }

    def mutate(self, instance: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
        inst = copy.deepcopy(instance)
        rows: List[Dict[str, Any]] = inst.get("rows", [])
        op = rng.choice(["empty", "append", "cell", "cancel"])

        if op == "empty" and self.allow_empty:
            return {"rows": []}
        if op == "append" or not rows:
            if len(rows) < 6:
                rows.append({c: self._dirty_val(s, rng) for c, s in self.columns.items()})
        elif op == "cell" and self.columns:
            idx = rng.randrange(len(rows))
            col = rng.choice(list(self.columns.keys()))
            rows[idx][col] = self._dirty_val(self.columns[col], rng)
        elif op == "cancel" and rows:
            dup = copy.deepcopy(rows[0])
            for c, s in self.columns.items():
                if s.get("type") in ("float", "int") and s.get("allow_negative", False):
                    v = rows[0].get(c)
                    if isinstance(v, (int, float)):
                        dup[c] = -v
            if len(rows) < 6:
                rows.append(dup)
        return {"rows": rows}

    def size_key(self, instance: Dict[str, Any]) -> Tuple[int, ...]:
        rows = instance.get("rows", [])
        populated = 0
        weight = 0
        for r in rows:
            for v in r.values():
                if v not in (None, 0, 0.0, "", False):
                    populated += 1
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    weight += int(abs(v))
        return (len(rows), populated, weight)

    def shrink_candidates(self, instance: Dict[str, Any]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        rows = instance.get("rows", [])
        if self.allow_empty and rows:
            out.append({"rows": []})
        if len(rows) > 1:
            for i in range(len(rows)):
                out.append({"rows": copy.deepcopy(rows[:i] + rows[i + 1 :])})
        for i, r in enumerate(rows):
            for col, v in r.items():
                spec = self.columns.get(col, {})
                if isinstance(v, (int, float)) and not isinstance(v, bool) and v not in (0, 1, 0.0, 1.0):
                    sub = copy.deepcopy(instance)
                    zero_ok = spec.get("allow_zero", True)
                    is_int = spec.get("type") == "int"
                    sub["rows"][i][col] = (0 if is_int else 0.0) if zero_ok else (1 if is_int else 1.0)
                    out.append(sub)
        return out
