# blindsmith

[![CI](https://github.com/temka018/blindsmith/actions/workflows/ci.yml/badge.svg)](https://github.com/temka018/blindsmith/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

`blindsmith` lets an untrusted cloud LLM synthesize and iteratively debug Python solvers, parsers, and audit rules against a sensitive local dataset without exposing raw rows, error tracebacks, or single-record predicates.

When LLM-generated code crashes or fails invariants on messy local data, existing agent workflows either leak failing records in stack traces or hide the error and leave the model guessing blindly. `blindsmith` closes that loop using differentially private failure selection paired with data-independent counterexample synthesis.

## How it works

1. **Public pre-shield (`eps = 0`):** Candidate `solve(record)` code is AST-validated and fuzzed against baseline synthetic inputs before reading private data.
2. **Per-entity kernel isolation:** Records are grouped by entity ID (`customer_id`, `patient_id`, `principal_id`) so each person or account contributes at most one unit (`Delta_1 = 1`). In hardened mode, an isolated worker spawns a disposable `os.fork()` child per entity with closed IPC pipes and `RLIMIT_NOFILE = (0, 0)`. Exception messages and return values are discarded inside the child, which emits only a static signature index.
3. **Exact float-free pure DP (`delta = 0`):** Total failure count passes through a `DiscreteLaplace(eps_gate)` gate (`fractions.Fraction` + `secrets.randbelow`, immune to IEEE-754 rounding leaks). If failures exceed threshold `tau`, an exact rejection-sampled Exponential Mechanism selects one static signature `s_hat` under a strict pay-as-you-go `PrivacyFilter`.
4. **Post-processing witness synthesis (`eps = 0`):** A coverage-guided mutator and delta-debugging shrinker (`ddmin`) operate solely on `(candidate_code, public_schema, s_hat)` with zero reference to the private dataset, returning a minimal synthetic counterexample (typically 1-2 rows or nodes). Trapdoor probes targeting specific individuals fail to invert over the public schema and return `None`.
5. **Constant-time metronome:** Round responses are padded to a fixed wall-clock period (`metronome_sec`) with synthesis capped prior to the tick to prevent timing side channels.

Formal proofs of sensitivity invariance and adaptive `(eps_max, 0)`-DP composition are in [`docs/privacy-proof.md`](docs/privacy-proof.md).

## Installation

Zero runtime dependencies outside the Python 3.10+ standard library (Unix/macOS/Linux required for `os.fork` and `resource` limits in hardened worker mode).

```bash
pip install -e .
```

## Quickstart

Run the 5-domain evaluation suite (banking ledger reconciliation, clinical claims triage, SaaS seat utilization, supply-chain SLA penalties, and cyclic RBAC remediation):

```bash
blindsmith selftest --entities 450 --metronome 1.0
```

Run synthesis against a local CSV or JSON file with any OpenAI-compatible endpoint:

```bash
blindsmith run \
  --input transactions.csv \
  --entity-col customer_id \
  --drop-cols ssn,email \
  --contract contract.json \
  --task "Compute settled gross, net, fee_total, and fee_ratio per customer" \
  --eps-max 1 \
  --api-key "$OPENAI_API_KEY" \
  --output local_certified_results.json
```

Example `contract.json`:

```json
{
  "columns": {
    "amount": {"type": "float", "nullable": false, "allow_negative": true},
    "fee": {"type": "float", "nullable": true, "allow_negative": false},
    "status": {"type": "enum", "values": ["SETTLED", "REVERSED"], "nullable": false}
  },
  "allow_empty_rows": true,
  "output_spec": {
    "required_keys": ["gross_total", "net_total", "fee_total", "fee_ratio"],
    "non_negative_keys": ["fee_total", "fee_ratio"],
    "sum_identities": [{"total": "gross_total", "parts": ["net_total", "fee_total"]}]
  }
}
```

## Operational boundaries

- **Minimum dataset size:** Differential privacy requires sufficient population size so noise does not swamp real failure modes. `PrivateOracle.hardened()` enforces this floor (`PopulationTooSmallError`, typically >= 280 unique entities at `eps_gate=1/6, eps_select=1/3`). Do not use this tool on single documents or small tables of 10-30 records.
- **Entity grouping is mandatory:** If one person can appear across multiple rows, always group by their identifier via `bundle_by_entity` (`--entity-col`) before evaluation.
- **Specification scope:** Local verification guarantees arithmetic invariants and certificate rules declared in `output_spec` or a custom verifier; it cannot verify unstated domain semantics.
- **Multi-tenant Linux deployments:** When running untrusted workloads on shared Linux servers, wrap worker processes in a `seccomp-bpf` profile or network-disabled container in addition to `RLIMIT_NOFILE = 0`.

## Running tests

```bash
pytest tests/ -v
```

## License

Apache License 2.0. See [`LICENSE`](LICENSE).
