"""Hierarchical RBAC and separation-of-duty (SoD) remediation domain."""

from __future__ import annotations

import copy
import random
from typing import Any, Dict, List, Optional, Set, Tuple

from ..fuzzer import DomainSchema

RBAC_ERRORS: Tuple[str, ...] = (
    "CERT_MALFORMED",
    "CERT_SOD_VIOLATION",
    "CERT_MANDATORY_LOST",
    "CERT_NOT_MAXIMAL",
)


def effective_permissions(
    kept: Set[str],
    role_perms: Dict[str, List[str]],
    role_parents: Dict[str, List[str]],
    delegations: Dict[str, List[str]],
) -> Set[str]:
    visited: Set[str] = set()
    stack = list(kept)
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        for par in role_parents.get(cur, []):
            if par not in visited:
                stack.append(par)

    perms: Set[str] = set()
    for r in visited:
        perms.update(role_perms.get(r, []))
    for r in kept:
        perms.update(delegations.get(r, []))
    return perms


def _violates_sod(perms: Set[str], sod: List[List[str]]) -> bool:
    for pair in sod:
        if len(pair) == 2 and pair[0] in perms and pair[1] in perms:
            return True
    return False


def _mandatory_achievable(record: Dict[str, Any]) -> bool:
    assigned = list(dict.fromkeys(record.get("assigned_roles", [])))[:10]
    role_perms = record.get("role_perms", {})
    role_parents = record.get("role_parents", {})
    delegations = record.get("delegations", {})
    sod = record.get("sod_conflicts", [])
    mandatory = set(record.get("mandatory_perms", []))
    if not mandatory:
        return True

    n = len(assigned)
    for mask in range(1 << n):
        sub = {assigned[i] for i in range(n) if (mask >> i) & 1}
        eff = effective_permissions(sub, role_perms, role_parents, delegations)
        if not _violates_sod(eff, sod) and mandatory.issubset(eff):
            return True
    return False


def verify_rbac(record: Dict[str, Any], out: Any) -> Optional[str]:
    if not isinstance(out, dict):
        return "CERT_MALFORMED"
    kept_list = out.get("kept_roles")
    cert = out.get("certificate")
    if not isinstance(kept_list, list) or not isinstance(cert, dict):
        return "CERT_MALFORMED"
    if not all(isinstance(r, str) for r in kept_list):
        return "CERT_MALFORMED"

    assigned = set(record.get("assigned_roles", []))
    kept = set(kept_list)
    if not kept.issubset(assigned):
        return "CERT_MALFORMED"

    role_perms = record.get("role_perms", {})
    role_parents = record.get("role_parents", {})
    delegations = record.get("delegations", {})
    sod = record.get("sod_conflicts", [])
    mandatory = set(record.get("mandatory_perms", []))

    eff = effective_permissions(kept, role_perms, role_parents, delegations)
    if _violates_sod(eff, sod):
        return "CERT_SOD_VIOLATION"

    if _mandatory_achievable(record) and not mandatory.issubset(eff):
        return "CERT_MANDATORY_LOST"

    blocking = cert.get("blocking_conflicts")
    if not isinstance(blocking, dict):
        return "CERT_MALFORMED"

    for r_rev in assigned - kept:
        pair = blocking.get(r_rev)
        if not isinstance(pair, list) or len(pair) != 2 or pair not in sod:
            return "CERT_NOT_MAXIMAL"
        aug = effective_permissions(kept | {r_rev}, role_perms, role_parents, delegations)
        if not (pair[0] in aug and pair[1] in aug):
            return "CERT_NOT_MAXIMAL"

    return None


class RBACSchema(DomainSchema):
    ROLES = ("R0", "R1", "R2", "R3", "R4", "R5")
    PERMS = ("P0", "P1", "P2", "P3", "P4", "P5", "P6", "P7")

    def sample_baseline(self, rng: random.Random) -> Dict[str, Any]:
        k = rng.randint(2, 4)
        roles = list(self.ROLES[:k])
        role_perms = {r: rng.sample(self.PERMS[:5], rng.randint(1, 2)) for r in roles}
        role_parents: Dict[str, List[str]] = {r: [] for r in roles}
        if k >= 3 and rng.random() < 0.4:
            role_parents[roles[0]] = [roles[1]]
        p_a, p_b = rng.sample(self.PERMS[:5], 2)
        return {
            "assigned_roles": list(roles),
            "role_perms": role_perms,
            "role_parents": role_parents,
            "delegations": {r: [] for r in roles},
            "sod_conflicts": [[p_a, p_b]],
            "mandatory_perms": [rng.choice(self.PERMS[:4])] if rng.random() < 0.3 else [],
        }

    def sample_exploratory(self, rng: random.Random) -> Dict[str, Any]:
        n_all = rng.randint(2, 5)
        roles = list(self.ROLES[:n_all])
        assigned = sorted(rng.sample(roles, rng.randint(2, n_all)))
        pool = self.PERMS[:6]

        role_perms: Dict[str, List[str]] = {}
        role_parents: Dict[str, List[str]] = {}
        delegations: Dict[str, List[str]] = {}
        for r in roles:
            role_perms[r] = sorted(rng.sample(pool, rng.randint(0, 2)))
            others = [o for o in roles if o != r]
            role_parents[r] = (
                sorted(rng.sample(others, rng.randint(1, min(2, len(others)))))
                if others and rng.random() < 0.55
                else []
            )
            delegations[r] = [rng.choice(pool)] if rng.random() < 0.45 else []

        sod: List[List[str]] = []
        for _ in range(rng.randint(1, 3)):
            pair = sorted(rng.sample(pool, 2))
            if pair not in sod:
                sod.append(pair)

        return {
            "assigned_roles": assigned,
            "role_perms": role_perms,
            "role_parents": role_parents,
            "delegations": delegations,
            "sod_conflicts": sod,
            "mandatory_perms": sorted(rng.sample(pool, rng.randint(0, 2))),
        }

    def mutate(self, instance: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
        inst = copy.deepcopy(instance)
        roles = sorted(set(inst["role_perms"].keys()) | set(inst["assigned_roles"]))
        if not roles:
            return self.sample_exploratory(rng)

        pool = self.PERMS[:6]
        op = rng.choice(["cycle", "delegation", "sod", "mandatory", "perm", "role"])

        if op == "cycle" and len(roles) >= 2:
            r1, r2 = rng.sample(roles, 2)
            if r2 not in inst["role_parents"].setdefault(r1, []):
                inst["role_parents"][r1].append(r2)
            if rng.random() < 0.5 and r1 not in inst["role_parents"].setdefault(r2, []):
                inst["role_parents"][r2].append(r1)
        elif op == "delegation":
            r = rng.choice(inst["assigned_roles"])
            p = rng.choice(pool)
            if p not in inst["delegations"].setdefault(r, []):
                inst["delegations"][r].append(p)
        elif op == "sod":
            pair = sorted(rng.sample(pool, 2))
            if pair not in inst["sod_conflicts"]:
                inst["sod_conflicts"].append(pair)
        elif op == "mandatory":
            p = rng.choice(pool)
            if p in inst["mandatory_perms"]:
                inst["mandatory_perms"].remove(p)
            else:
                inst["mandatory_perms"].append(p)
        elif op == "perm":
            r = rng.choice(roles)
            p = rng.choice(pool)
            cur = inst["role_perms"].setdefault(r, [])
            if p in cur:
                cur.remove(p)
            else:
                cur.append(p)
        elif op == "role" and len(roles) < len(self.ROLES):
            for nr in self.ROLES:
                if nr not in roles:
                    inst["role_perms"][nr] = [rng.choice(pool)]
                    inst["role_parents"][nr] = [rng.choice(roles)]
                    inst["delegations"][nr] = []
                    inst["assigned_roles"].append(nr)
                    break

        return inst

    def size_key(self, instance: Dict[str, Any]) -> Tuple[int, ...]:
        n_roles = len(instance.get("role_perms", {})) + len(instance.get("assigned_roles", []))
        edges = (
            sum(len(v) for v in instance.get("role_parents", {}).values())
            + sum(len(v) for v in instance.get("delegations", {}).values())
            + len(instance.get("sod_conflicts", []))
            + len(instance.get("mandatory_perms", []))
        )
        perms = sum(len(v) for v in instance.get("role_perms", {}).values())
        return (n_roles, edges, perms)

    def shrink_candidates(self, instance: Dict[str, Any]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        roles = list(instance.get("role_perms", {}).keys())
        if len(roles) > 1:
            for r in roles:
                sub = copy.deepcopy(instance)
                sub["assigned_roles"] = [x for x in sub["assigned_roles"] if x != r]
                if not sub["assigned_roles"]:
                    continue
                sub["role_perms"].pop(r, None)
                sub["role_parents"].pop(r, None)
                sub["delegations"].pop(r, None)
                for k in list(sub["role_parents"].keys()):
                    sub["role_parents"][k] = [p for p in sub["role_parents"][k] if p != r]
                out.append(sub)

        for field in ("role_parents", "delegations", "role_perms"):
            for r, vals in instance.get(field, {}).items():
                for i in range(len(vals)):
                    sub = copy.deepcopy(instance)
                    sub[field][r].pop(i)
                    out.append(sub)

        for list_field in ("sod_conflicts", "mandatory_perms"):
            for i in range(len(instance.get(list_field, []))):
                sub = copy.deepcopy(instance)
                sub[list_field].pop(i)
                out.append(sub)

        return out


def make_synthetic_rbac_dataset(n: int = 360, seed: int = 2026) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    roles = ["R0", "R1", "R2", "R3", "R4"]
    perms = ["P0", "P1", "P2", "P3", "P4", "P5"]
    records: List[Dict[str, Any]] = []

    for i in range(n):
        k = rng.randint(3, 5)
        sub_roles = roles[:k]
        assigned = sorted(rng.sample(sub_roles, rng.randint(2, k)))
        role_perms = {r: sorted(rng.sample(perms, rng.randint(1, 2))) for r in sub_roles}
        role_parents: Dict[str, List[str]] = {r: [] for r in sub_roles}
        delegations: Dict[str, List[str]] = {r: [] for r in sub_roles}

        if k >= 3:
            role_parents["R0"] = ["R1"]
            if rng.random() < 0.6:
                role_parents["R1"] = ["R2"]

        if i % 4 == 0:
            role_parents["R1"] = list(set(role_parents["R1"] + ["R0"]))

        if i % 3 == 0:
            delegations[assigned[0]] = [perms[-1]]
            sod = [[role_perms[assigned[-1]][0], perms[-1]]]
        else:
            p1, p2 = rng.sample(perms[:5], 2)
            sod = [[p1, p2]]

        if rng.random() < 0.4:
            p3, p4 = rng.sample(perms, 2)
            if [p3, p4] not in sod and [p4, p3] not in sod:
                sod.append([p3, p4])

        mandatory = [role_perms[assigned[-1]][0]] if i % 3 == 1 else []
        records.append(
            {
                "principal_id": f"PRINCIPAL_{1000 + i}",
                "compensation_usd": 120_000 + (i * 7_919) % 180_000,
                "assigned_roles": assigned,
                "role_perms": role_perms,
                "role_parents": role_parents,
                "delegations": delegations,
                "sod_conflicts": sod,
                "mandatory_perms": mandatory,
            }
        )
    return records


SOLVER_V1_DIRECT = """
def solve(record):
    assigned = sorted(record["assigned_roles"])
    role_perms = record["role_perms"]
    sod = record["sod_conflicts"]
    kept = []
    blocking = {}
    for r in assigned:
        cand_perms = set()
        for kr in kept + [r]:
            for p in role_perms.get(kr, []):
                cand_perms.add(p)
        conflict = None
        for pair in sod:
            if pair[0] in cand_perms and pair[1] in cand_perms:
                conflict = pair
                break
        if conflict is None:
            kept.append(r)
        else:
            blocking[r] = conflict
    return {"kept_roles": kept, "certificate": {"blocking_conflicts": blocking}}
"""

SOLVER_V2_RECURSIVE = """
def collect_perms(r, role_perms, role_parents):
    perms = set(role_perms.get(r, []))
    for parent in role_parents.get(r, []):
        for p in collect_perms(parent, role_perms, role_parents):
            perms.add(p)
    return perms

def solve(record):
    assigned = sorted(record["assigned_roles"])
    role_perms = record["role_perms"]
    role_parents = record["role_parents"]
    sod = record["sod_conflicts"]
    mandatory = set(record.get("mandatory_perms", []))

    ordered = sorted(
        assigned,
        key=lambda r: (0 if len(mandatory.intersection(collect_perms(r, role_perms, role_parents))) > 0 else 1, r)
    )
    kept = []
    blocking = {}
    for r in ordered:
        cand_perms = set()
        for kr in kept + [r]:
            for p in collect_perms(kr, role_perms, role_parents):
                cand_perms.add(p)
        conflict = None
        for pair in sod:
            if pair[0] in cand_perms and pair[1] in cand_perms:
                conflict = pair
                break
        if conflict is None:
            kept.append(r)
        else:
            blocking[r] = conflict
    return {"kept_roles": kept, "certificate": {"blocking_conflicts": blocking}}
"""

SOLVER_V3_NO_DELEGATION = """
def eff_no_del(roles, role_perms, role_parents):
    visited = set()
    stack = list(roles)
    while len(stack) > 0:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        for par in role_parents.get(cur, []):
            if par not in visited:
                stack.append(par)
    out = set()
    for r in visited:
        for p in role_perms.get(r, []):
            out.add(p)
    return out

def solve(record):
    assigned = sorted(record["assigned_roles"])
    role_perms = record["role_perms"]
    role_parents = record["role_parents"]
    sod = record["sod_conflicts"]
    mandatory = set(record.get("mandatory_perms", []))

    ordered = sorted(
        assigned,
        key=lambda r: (0 if len(mandatory.intersection(eff_no_del([r], role_perms, role_parents))) > 0 else 1, r)
    )
    kept = []
    blocking = {}
    for r in ordered:
        cand_perms = eff_no_del(kept + [r], role_perms, role_parents)
        conflict = None
        for pair in sod:
            if pair[0] in cand_perms and pair[1] in cand_perms:
                conflict = pair
                break
        if conflict is None:
            kept.append(r)
        else:
            blocking[r] = conflict
    return {"kept_roles": kept, "certificate": {"blocking_conflicts": blocking}}
"""

SOLVER_V4_COMPLETE = """
def eff_all(roles, role_perms, role_parents, delegations):
    visited = set()
    stack = list(roles)
    while len(stack) > 0:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        for par in role_parents.get(cur, []):
            if par not in visited:
                stack.append(par)
    perms = set()
    for r in visited:
        for p in role_perms.get(r, []):
            perms.add(p)
    for r in roles:
        for p in delegations.get(r, []):
            perms.add(p)
    return perms

def first_conflict(perms, sod):
    for pair in sod:
        if len(pair) == 2 and pair[0] in perms and pair[1] in perms:
            return pair
    return None

def solve(record):
    assigned = sorted(set(record["assigned_roles"]))
    role_perms = record["role_perms"]
    role_parents = record["role_parents"]
    delegations = record.get("delegations", {})
    sod = record["sod_conflicts"]
    mandatory = set(record.get("mandatory_perms", []))

    n = len(assigned)
    best = []
    best_key = (-1, -1)

    for mask in range(1 << n):
        sub = []
        for i in range(n):
            if ((mask >> i) & 1) == 1:
                sub.append(assigned[i])
        perms = eff_all(sub, role_perms, role_parents, delegations)
        if first_conflict(perms, sod) is None:
            key = (len(mandatory.intersection(perms)), len(sub))
            if key > best_key:
                best_key = key
                best = sub

    kept = list(best)
    kept_set = set(kept)
    for r in assigned:
        if r not in kept_set:
            if first_conflict(eff_all(kept + [r], role_perms, role_parents, delegations), sod) is None:
                kept.append(r)
                kept_set.add(r)

    blocking = {}
    for r in assigned:
        if r not in kept_set:
            blocking[r] = first_conflict(eff_all(kept + [r], role_perms, role_parents, delegations), sod)

    return {"kept_roles": sorted(kept), "certificate": {"blocking_conflicts": blocking}}
"""
