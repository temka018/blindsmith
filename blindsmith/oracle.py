"""Core Private CEGIS oracle with constant-time metronome and population floor."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .dp import (
    Adjacency,
    BudgetExceededError,
    PrivacyFilter,
    as_fraction,
    discrete_laplace,
    exponential_mechanism,
)
from .fuzzer import DomainSchema, WitnessSynthesizer
from .sandbox import ASTValidationError, CompiledCandidate, Signature, VerifierFn
from .worker import ProcessWorker


class PopulationTooSmallError(ValueError):
    """Dataset has fewer unique entities than required by the configured DP noise scale."""


class Decision(str, Enum):
    ACCEPTED = "ACCEPTED"
    COUNTEREXAMPLE = "COUNTEREXAMPLE"
    REJECTED_STATIC = "REJECTED_STATIC"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"


def recommended_thresholds(
    eps_gate: Fraction,
    eps_select: Fraction,
    adjacency: Adjacency = Adjacency.REPLACEMENT,
    min_bug_rate: float = 0.15,
    max_sigs: int = 32,
) -> Tuple[int, int]:
    eg = float(eps_gate)
    lam = float(eps_select) if adjacency == Adjacency.ADD_REMOVE else float(eps_select) / 2.0
    tau = int(math.ceil(math.log(50.0) / eg)) + 2
    hits_sel = math.ceil(math.log(99.0 * max_sigs) / lam)
    hits_gate = tau + math.ceil(math.log(50.0) / eg)
    min_entities = int(math.ceil(max(hits_sel, hits_gate) / max(min_bug_rate, 0.01)))
    return tau, min_entities


def _align_deadline(deadline: Optional[float]) -> None:
    if deadline is None:
        return
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        if rem > 0.003:
            time.sleep(rem - 0.002)


@dataclass(frozen=True)
class RoundResult:
    round_num: int
    decision: Decision
    eps_round: Fraction
    eps_total: Fraction
    eps_remaining: Fraction
    signature: Optional[Signature] = None
    counterexample: Optional[Dict[str, Any]] = None
    preshield: bool = False
    note: str = ""
    elapsed_sec: float = 0.0

    def public_payload(self) -> Dict[str, Any]:
        return {
            "round": self.round_num,
            "decision": self.decision.value,
            "signature": self.signature.label() if self.signature else None,
            "counterexample": copy.deepcopy(self.counterexample),
            "budget": {
                "round": str(self.eps_round),
                "spent": str(self.eps_total),
                "remaining": str(self.eps_remaining),
            },
        }


@dataclass(frozen=True)
class LocalAuditReport:
    total: int
    certified: int
    failed: int
    outputs: List[Any]


class PrivateOracle:
    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        schema: DomainSchema,
        verifier: VerifierFn,
        cert_codes: Sequence[str],
        eps_max: int | float | str | Fraction = Fraction(1, 1),
        eps_gate: int | float | str | Fraction = Fraction(1, 8),
        eps_select: int | float | str | Fraction = Fraction(1, 4),
        threshold: int = 12,
        adjacency: Adjacency = Adjacency.REPLACEMENT,
        use_preshield: bool = True,
        preshield_trials: int = 32,
        max_synth_trials: int = 600,
        max_fuel: int = 10_000,
        isolate_processes: bool = False,
        verifier_module: Optional[str] = None,
        verifier_func: Optional[str] = None,
        verifier_config: Optional[Dict[str, Any]] = None,
        metronome_sec: Optional[float] = None,
        enforce_min_population: bool = False,
        min_bug_rate: float = 0.15,
    ) -> None:
        self.eps_gate = as_fraction(eps_gate)
        self.eps_select = as_fraction(eps_select)
        if self.eps_gate <= 0 or self.eps_select <= 0:
            raise ValueError("eps_gate and eps_select must be positive")

        if enforce_min_population:
            tau, min_n = recommended_thresholds(
                self.eps_gate,
                self.eps_select,
                adjacency=adjacency,
                min_bug_rate=min_bug_rate,
            )
            if len(records) < min_n:
                raise PopulationTooSmallError(
                    f"dataset has {len(records)} unique entities; configuration requires >= {min_n} "
                    f"(recommended threshold tau={tau})"
                )

        self._records: List[Dict[str, Any]] = [copy.deepcopy(r) for r in records]
        self.schema = schema
        self.verifier = verifier
        self.cert_codes = tuple(cert_codes)
        self.threshold = int(threshold)
        self.use_preshield = use_preshield
        self.max_fuel = max_fuel

        self.isolate_processes = isolate_processes
        self.verifier_module = verifier_module or getattr(verifier, "__module__", None)
        self.verifier_func = verifier_func or getattr(verifier, "__name__", None)
        self.verifier_config = verifier_config
        if self.isolate_processes and (
            not self.verifier_module or not self.verifier_func or self.verifier_func == "<lambda>"
        ):
            raise ValueError("process isolation requires an importable verifier function")

        self.metronome_sec = metronome_sec
        self.filter = PrivacyFilter(eps_max=as_fraction(eps_max), adjacency=adjacency)
        self.fuzzer = WitnessSynthesizer(
            schema=schema,
            preshield_trials=preshield_trials,
            max_trials=max_synth_trials,
        )
        self._round = 0

    @classmethod
    def hardened(
        cls,
        entities: Sequence[Dict[str, Any]],
        schema: DomainSchema,
        verifier: VerifierFn,
        cert_codes: Sequence[str],
        eps_max: int | float | str | Fraction = Fraction(1, 1),
        eps_gate: int | float | str | Fraction = Fraction(1, 6),
        eps_select: int | float | str | Fraction = Fraction(1, 3),
        adjacency: Adjacency = Adjacency.REPLACEMENT,
        metronome_sec: float = 1.5,
        min_bug_rate: float = 0.18,
        verifier_module: Optional[str] = None,
        verifier_func: Optional[str] = None,
        verifier_config: Optional[Dict[str, Any]] = None,
    ) -> "PrivateOracle":
        eg = as_fraction(eps_gate)
        es = as_fraction(eps_select)
        tau, _ = recommended_thresholds(eg, es, adjacency=adjacency, min_bug_rate=min_bug_rate)
        return cls(
            records=entities,
            schema=schema,
            verifier=verifier,
            cert_codes=cert_codes,
            eps_max=eps_max,
            eps_gate=eg,
            eps_select=es,
            threshold=tau,
            adjacency=adjacency,
            use_preshield=True,
            isolate_processes=True,
            verifier_module=verifier_module,
            verifier_func=verifier_func,
            verifier_config=verifier_config,
            metronome_sec=metronome_sec,
            enforce_min_population=True,
            min_bug_rate=min_bug_rate,
        )

    @property
    def spent(self) -> Fraction:
        return self.filter.spent

    @property
    def remaining(self) -> Fraction:
        return self.filter.remaining

    def _complete(self, start: float, deadline: Optional[float], res: RoundResult) -> RoundResult:
        _align_deadline(deadline)
        return RoundResult(
            round_num=res.round_num,
            decision=res.decision,
            eps_round=res.eps_round,
            eps_total=res.eps_total,
            eps_remaining=res.eps_remaining,
            signature=res.signature,
            counterexample=res.counterexample,
            preshield=res.preshield,
            note=res.note,
            elapsed_sec=time.monotonic() - start,
        )

    def evaluate(self, source: str, seed: Optional[int] = None) -> RoundResult:
        t0 = time.monotonic()
        deadline = (t0 + self.metronome_sec) if self.metronome_sec is not None else None
        synth_cap = (deadline - 0.025) if deadline is not None else None

        self._round += 1
        rn = self._round

        try:
            cand = CompiledCandidate(
                source=source,
                cert_codes=self.cert_codes,
                verifier=self.verifier,
                max_fuel=self.max_fuel,
            )
        except ASTValidationError as exc:
            return self._complete(
                t0,
                deadline,
                RoundResult(
                    round_num=rn,
                    decision=Decision.REJECTED_STATIC,
                    eps_round=Fraction(0, 1),
                    eps_total=self.filter.spent,
                    eps_remaining=self.filter.remaining,
                    note=str(exc),
                ),
            )

        if self.use_preshield:
            pre = self.fuzzer.preshield(cand, seed=seed, deadline=synth_cap)
            if pre.found and pre.signature is not None:
                return self._complete(
                    t0,
                    deadline,
                    RoundResult(
                        round_num=rn,
                        decision=Decision.COUNTEREXAMPLE,
                        eps_round=Fraction(0, 1),
                        eps_total=self.filter.spent,
                        eps_remaining=self.filter.remaining,
                        signature=pre.signature,
                        counterexample=pre.witness,
                        preshield=True,
                        note="caught on public baseline check",
                    ),
                )

        try:
            self.filter.spend(self.eps_gate, "DiscreteLaplaceGate", f"round={rn}")
        except BudgetExceededError:
            return self._complete(
                t0,
                deadline,
                RoundResult(
                    round_num=rn,
                    decision=Decision.BUDGET_EXHAUSTED,
                    eps_round=Fraction(0, 1),
                    eps_total=self.filter.spent,
                    eps_remaining=self.filter.remaining,
                    note="insufficient budget for threshold gate",
                ),
            )

        counts: Dict[Signature, int] = {s: 0 for s in cand.signatures}
        failures = 0

        if self.isolate_processes:
            assert self.verifier_module is not None and self.verifier_func is not None
            with ProcessWorker(
                candidate=cand,
                verifier_module=self.verifier_module,
                verifier_func=self.verifier_func,
                verifier_config=self.verifier_config,
            ) as worker:
                outcomes = worker.eval_many(self._records)
            for sig in outcomes:
                if sig is not None:
                    failures += 1
                    counts[sig] = counts.get(sig, 0) + 1
        else:
            for rec in self._records:
                sig = cand.eval_private(rec)
                if sig is not None:
                    failures += 1
                    counts[sig] = counts.get(sig, 0) + 1

        triggered = (failures + discrete_laplace(self.eps_gate)) >= self.threshold
        if not triggered:
            del counts, failures
            return self._complete(
                t0,
                deadline,
                RoundResult(
                    round_num=rn,
                    decision=Decision.ACCEPTED,
                    eps_round=self.eps_gate,
                    eps_total=self.filter.spent,
                    eps_remaining=self.filter.remaining,
                    note="below noisy failure threshold",
                ),
            )

        if not self.filter.can_spend(self.eps_select):
            del counts, failures
            return self._complete(
                t0,
                deadline,
                RoundResult(
                    round_num=rn,
                    decision=Decision.BUDGET_EXHAUSTED,
                    eps_round=self.eps_gate,
                    eps_total=self.filter.spent,
                    eps_remaining=self.filter.remaining,
                    note="insufficient budget for signature selection",
                ),
            )

        self.filter.spend(self.eps_select, "ExponentialMechanism", f"round={rn}")
        chosen = exponential_mechanism(
            candidates=cand.signatures,
            scores=counts,
            eps=self.eps_select,
            adjacency=self.filter.adjacency,
        )
        del counts, failures

        found_res = self.fuzzer.search_signature(
            candidate=cand,
            target=chosen,
            seed=seed,
            deadline=synth_cap,
        )
        msg = (
            f"witness found in {found_res.trials} trials ({found_res.shrink_steps} shrink steps)"
            if found_res.found
            else "no witness found in public schema within budget"
        )
        return self._complete(
            t0,
            deadline,
            RoundResult(
                round_num=rn,
                decision=Decision.COUNTEREXAMPLE,
                eps_round=self.eps_gate + self.eps_select,
                eps_total=self.filter.spent,
                eps_remaining=self.filter.remaining,
                signature=chosen,
                counterexample=found_res.witness,
                preshield=False,
                note=msg,
            ),
        )

    def run_local_certified(self, source: str) -> LocalAuditReport:
        cand = CompiledCandidate(
            source=source,
            cert_codes=self.cert_codes,
            verifier=self.verifier,
            max_fuel=self.max_fuel,
        )
        ok = 0
        bad = 0
        outputs: List[Any] = []
        for rec in self._records:
            tr = cand.eval_public_trace(rec)
            if tr.signature is None:
                ok += 1
                outputs.append(tr.output)
            else:
                bad += 1
                outputs.append(None)
        return LocalAuditReport(total=len(self._records), certified=ok, failed=bad, outputs=outputs)
