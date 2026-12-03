"""Command-line interface for blindsmith."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from fractions import Fraction
from typing import Any, Dict, List

from .client import OpenAISynthesizer, run_synthesis_session
from .examples.benchmark import run_benchmark_suite
from .oracle import PopulationTooSmallError, PrivateOracle
from .tabular import TABULAR_ERRORS, TabularSchema, build_tabular_verifier, bundle_by_entity


def _read_records(path: str) -> List[Dict[str, Any]]:
    if path.lower().endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if not isinstance(obj, list):
            raise ValueError("expected a JSON list of objects")
        return obj

    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            row: Dict[str, Any] = {}
            for k, v in raw.items():
                if v is None or v.strip() == "":
                    row[k] = None
                else:
                    s = v.strip()
                    try:
                        row[k] = int(s)
                    except ValueError:
                        try:
                            row[k] = float(s)
                        except ValueError:
                            row[k] = s
            out.append(row)
    return out


def _cmd_selftest(args: argparse.Namespace) -> int:
    results = run_benchmark_suite(n_entities=args.entities, metronome_sec=args.metronome)
    failed = False
    for r in results:
        ok = r.converged and r.certified == r.entities
        if not ok:
            failed = True
        tag = "PASS" if ok else "FAIL"
        print(
            f"[{tag}] {r.name:<34} entities={r.certified}/{r.entities} "
            f"rounds={r.rounds} eps={r.eps_spent:<4} jitter={r.jitter_ms:5.1f}ms"
        )
    return 1 if failed else 0


def _cmd_run(args: argparse.Namespace) -> int:
    with open(args.contract, "r", encoding="utf-8") as f:
        contract = json.load(f)

    rows = _read_records(args.input)
    drops = [c.strip() for c in args.drop_cols.split(",") if c.strip()]
    ids, bundles = bundle_by_entity(
        rows,
        entity_col=args.entity_col,
        max_rows_per_entity=args.max_rows,
        drop_cols=drops,
    )

    try:
        oracle = PrivateOracle.hardened(
            entities=bundles,
            schema=TabularSchema(contract),
            verifier=build_tabular_verifier(contract),
            cert_codes=TABULAR_ERRORS,
            eps_max=Fraction(args.eps_max),
            metronome_sec=args.metronome,
            verifier_module="blindsmith.tabular",
            verifier_func="build_tabular_verifier",
            verifier_config=contract,
        )
    except PopulationTooSmallError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    key = args.api_key or os.environ.get("OPENAI_API_KEY", "")
    if not key:
        print("error: missing --api-key or OPENAI_API_KEY", file=sys.stderr)
        return 2

    synth = OpenAISynthesizer(api_key=key, model=args.model, api_base=args.api_base)
    res = run_synthesis_session(
        oracle=oracle,
        synthesizer=synth,
        task=args.task,
        contract=contract,
        max_rounds=args.max_rounds,
    )

    if not res.converged or res.audit is None:
        print(
            f"synthesis did not converge within {res.rounds} rounds (eps={res.eps_spent}/{res.eps_max})",
            file=sys.stderr,
        )
        return 1

    payload = {
        "converged": True,
        "rounds": res.rounds,
        "budget": {"spent": res.eps_spent, "max": res.eps_max},
        "certified": res.audit.certified,
        "total": res.audit.total,
        "results": {eid: val for eid, val in zip(ids, res.audit.outputs)},
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(
        f"certified {res.audit.certified}/{res.audit.total} entities "
        f"in {res.rounds} rounds (eps={res.eps_spent}/{res.eps_max}) -> {args.output}"
    )
    return 0


def main() -> None:
    p = argparse.ArgumentParser(prog="blindsmith", description="Private CEGIS code synthesis engine")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("selftest", help="run 5-domain isolation and convergence suite")
    ps.add_argument("--entities", type=int, default=450)
    ps.add_argument("--metronome", type=float, default=1.0)
    ps.set_defaults(fn=_cmd_selftest)

    pr = sub.add_parser("run", help="synthesize and run a verified solver on local CSV/JSON data")
    pr.add_argument("--input", required=True)
    pr.add_argument("--entity-col", required=True)
    pr.add_argument("--drop-cols", default="")
    pr.add_argument("--max-rows", type=int, default=50)
    pr.add_argument("--contract", required=True)
    pr.add_argument("--task", required=True)
    pr.add_argument("--output", required=True)
    pr.add_argument("--eps-max", default="1")
    pr.add_argument("--metronome", type=float, default=2.0)
    pr.add_argument("--max-rounds", type=int, default=6)
    pr.add_argument("--api-key", default="")
    pr.add_argument("--api-base", default="https://api.openai.com/v1")
    pr.add_argument("--model", default="gpt-4o")
    pr.set_defaults(fn=_cmd_run)

    ns = p.parse_args()
    sys.exit(ns.fn(ns))


if __name__ == "__main__":
    main()
