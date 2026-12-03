"""Coverage-guided synthetic counterexample search and delta-debugging minimization.

Operates strictly on public schema priors and compiled candidate code (post-processing).
"""

from __future__ import annotations

import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

from .sandbox import CompiledCandidate, Signature


class DomainSchema(ABC):
    @abstractmethod
    def sample_baseline(self, rng: random.Random) -> Dict[str, Any]:
        """Generate a clean baseline instance for zero-cost pre-checks."""

    @abstractmethod
    def sample_exploratory(self, rng: random.Random) -> Dict[str, Any]:
        """Generate an exploratory synthetic instance covering structural edge cases."""

    @abstractmethod
    def mutate(self, instance: Dict[str, Any], rng: random.Random) -> Dict[str, Any]:
        """Apply a random structural mutation to an existing synthetic instance."""

    @abstractmethod
    def shrink_candidates(self, instance: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Produce smaller candidate instances for delta-debugging minimization."""

    @abstractmethod
    def size_key(self, instance: Dict[str, Any]) -> Tuple[int, ...]:
        """Lexicographic complexity score used during shrinking."""


@dataclass(frozen=True)
class WitnessSearchResult:
    found: bool
    signature: Optional[Signature]
    witness: Optional[Dict[str, Any]]
    trials: int
    shrink_steps: int
    preshield: bool = False


class WitnessSynthesizer:
    def __init__(
        self,
        schema: DomainSchema,
        preshield_trials: int = 32,
        max_trials: int = 600,
        max_shrink_steps: int = 80,
    ) -> None:
        self.schema = schema
        self.preshield_trials = preshield_trials
        self.max_trials = max_trials
        self.max_shrink_steps = max_shrink_steps

    def shrink(
        self,
        candidate: CompiledCandidate,
        instance: Dict[str, Any],
        target: Signature,
        deadline: Optional[float] = None,
    ) -> Tuple[Dict[str, Any], int]:
        cur = instance
        cur_key = self.schema.size_key(cur)
        steps = 0

        while steps < self.max_shrink_steps:
            if deadline is not None and time.monotonic() >= deadline:
                break
            progressed = False
            options = self.schema.shrink_candidates(cur)
            options.sort(key=self.schema.size_key)
            for opt in options:
                if deadline is not None and time.monotonic() >= deadline:
                    break
                opt_key = self.schema.size_key(opt)
                if opt_key >= cur_key:
                    continue
                steps += 1
                if candidate.eval_public_trace(opt).signature == target:
                    cur = opt
                    cur_key = opt_key
                    progressed = True
                    break
                if steps >= self.max_shrink_steps:
                    break
            if not progressed:
                break

        return cur, steps

    def preshield(
        self,
        candidate: CompiledCandidate,
        seed: Optional[int] = None,
        deadline: Optional[float] = None,
    ) -> WitnessSearchResult:
        rng = random.Random(seed)
        for i in range(1, self.preshield_trials + 1):
            if deadline is not None and time.monotonic() >= deadline:
                break
            inst = self.schema.sample_baseline(rng)
            res = candidate.eval_public_trace(inst)
            if res.signature is not None:
                small, sh = self.shrink(candidate, inst, res.signature, deadline=deadline)
                return WitnessSearchResult(
                    found=True,
                    signature=res.signature,
                    witness=small,
                    trials=i,
                    shrink_steps=sh,
                    preshield=True,
                )
        return WitnessSearchResult(
            found=False,
            signature=None,
            witness=None,
            trials=self.preshield_trials,
            shrink_steps=0,
            preshield=True,
        )

    def search_signature(
        self,
        candidate: CompiledCandidate,
        target: Signature,
        seed: Optional[int] = None,
        deadline: Optional[float] = None,
    ) -> WitnessSearchResult:
        rng = random.Random(seed)
        seen_cov: set[FrozenSet[int]] = set()
        corpus: List[Tuple[int, Dict[str, Any]]] = []
        trials = 0

        warmup = min(48, max(12, self.max_trials // 6))
        for _ in range(warmup):
            if deadline is not None and time.monotonic() >= deadline:
                break
            trials += 1
            inst = self.schema.sample_exploratory(rng)
            res = candidate.eval_public_trace(inst)
            if res.signature == target:
                small, sh = self.shrink(candidate, inst, target, deadline=deadline)
                return WitnessSearchResult(True, target, small, trials, sh, False)
            if res.branches not in seen_cov:
                seen_cov.add(res.branches)
                weight = len(res.branches) * 10 + min(res.fuel_used, 200)
                corpus.append((weight, inst))

        if not corpus:
            corpus.append((1, self.schema.sample_exploratory(rng)))

        while trials < self.max_trials:
            if deadline is not None and time.monotonic() >= deadline:
                break
            trials += 1
            if trials % 8 == 0:
                mut = self.schema.sample_exploratory(rng)
            else:
                k = min(3, len(corpus))
                base = max(rng.sample(corpus, k), key=lambda x: x[0])[1]
                mut = self.schema.mutate(base, rng)
                if rng.random() < 0.35:
                    mut = self.schema.mutate(mut, rng)

            res = candidate.eval_public_trace(mut)
            if res.signature == target:
                small, sh = self.shrink(candidate, mut, target, deadline=deadline)
                return WitnessSearchResult(True, target, small, trials, sh, False)

            if res.branches not in seen_cov:
                seen_cov.add(res.branches)
                weight = len(res.branches) * 10 + min(res.fuel_used, 200)
                corpus.append((weight, mut))
                if len(corpus) > 64:
                    corpus.sort(key=lambda x: x[0], reverse=True)
                    corpus = corpus[:48]

        return WitnessSearchResult(False, target, None, trials, 0, False)
