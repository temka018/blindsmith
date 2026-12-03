"""Exact rational differential privacy primitives without floating-point arithmetic.

Implements exact discrete mechanisms over `fractions.Fraction` and `secrets.randbelow`
to avoid IEEE-754 mantissa rounding leaks (Mironov, CCS 2012).
Based on Canonne, Kamath, Steinke (NeurIPS 2020) and Rogers et al. (NeurIPS 2016).
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
from typing import Dict, Hashable, List, Sequence, TypeVar

T = TypeVar("T", bound=Hashable)


class Adjacency(str, Enum):
    ADD_REMOVE = "add_remove"
    REPLACEMENT = "replacement"


class BudgetExceededError(Exception):
    """Raised when an operation exceeds the configured privacy filter cap."""


def as_fraction(val: int | float | str | Fraction) -> Fraction:
    if isinstance(val, Fraction):
        return val
    if isinstance(val, (int, str)):
        return Fraction(val)
    if isinstance(val, float):
        return Fraction(str(val))
    raise TypeError(f"unsupported rational value: {type(val)!r}")


def bernoulli_rational(p: Fraction) -> int:
    if p < 0 or p > 1:
        raise ValueError(f"probability out of range [0, 1]: {p}")
    if p == 0:
        return 0
    if p == 1:
        return 1
    return 1 if secrets.randbelow(p.denominator) < p.numerator else 0


def bernoulli_exp(gamma: Fraction) -> int:
    """Sample exact Bernoulli(exp(-gamma)) for rational gamma >= 0."""
    gamma = as_fraction(gamma)
    if gamma < 0:
        raise ValueError(f"gamma must be non-negative, got {gamma}")
    if gamma == 0:
        return 1

    if gamma <= 1:
        k = 1
        while bernoulli_rational(gamma / k) == 1:
            k += 1
        return 1 if (k % 2 == 1) else 0

    whole = gamma.numerator // gamma.denominator
    rem = gamma - whole
    for _ in range(whole):
        if bernoulli_exp(Fraction(1, 1)) == 0:
            return 0
    return bernoulli_exp(rem)


def discrete_laplace(eps: Fraction) -> int:
    """Sample Z ~ DiscreteLaplace(1 / eps) with Pr[Z = z] proportional to exp(-eps * |z|)."""
    eps = as_fraction(eps)
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")

    s = eps.denominator
    t = eps.numerator

    while True:
        u = secrets.randbelow(s)
        if bernoulli_exp(Fraction(u, s)) == 0:
            continue

        v = 0
        while bernoulli_exp(Fraction(1, 1)) == 1:
            v += 1

        y = (u + s * v) // t
        neg = secrets.randbelow(2) == 1
        if neg and y == 0:
            continue
        return -y if neg else y


def exponential_mechanism(
    candidates: Sequence[T],
    scores: Dict[T, int],
    eps: Fraction,
    adjacency: Adjacency = Adjacency.REPLACEMENT,
) -> T:
    """Exact rejection-sampled Exponential Mechanism over a finite candidate set."""
    if not candidates:
        raise ValueError("candidates cannot be empty")
    eps = as_fraction(eps)
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")

    # Under add/remove, score vector is monotonic with unit sensitivity (factor eps).
    # Under replacement, one bucket drops by 1 and another rises by 1 (factor eps / 2).
    lam = eps if adjacency == Adjacency.ADD_REMOVE else eps / 2
    u_max = max(scores.get(c, 0) for c in candidates)
    n = len(candidates)

    while True:
        cand = candidates[secrets.randbelow(n)]
        gap = u_max - scores.get(cand, 0)
        if bernoulli_exp(lam * gap) == 1:
            return cand


@dataclass(frozen=True)
class LedgerItem:
    step: int
    mechanism: str
    cost: Fraction
    total: Fraction
    note: str = ""


@dataclass
class PrivacyFilter:
    """Pay-as-you-go pure (eps_max, 0)-DP filter and ledger."""

    eps_max: Fraction
    adjacency: Adjacency = Adjacency.REPLACEMENT
    _spent: Fraction = field(default=Fraction(0, 1), init=False)
    _items: List[LedgerItem] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.eps_max = as_fraction(self.eps_max)
        if self.eps_max < 0:
            raise ValueError("eps_max cannot be negative")

    @property
    def spent(self) -> Fraction:
        return self._spent

    @property
    def remaining(self) -> Fraction:
        return self.eps_max - self._spent

    @property
    def history(self) -> List[LedgerItem]:
        return list(self._items)

    def can_spend(self, cost: int | float | str | Fraction) -> bool:
        c = as_fraction(cost)
        if c < 0:
            raise ValueError("negative privacy cost")
        return (self._spent + c) <= self.eps_max

    def spend(self, cost: int | float | str | Fraction, mechanism: str, note: str = "") -> LedgerItem:
        c = as_fraction(cost)
        if c < 0:
            raise ValueError("negative privacy cost")
        if self._spent + c > self.eps_max:
            raise BudgetExceededError(
                f"budget exceeded: requested {c}, spent {self._spent}, cap {self.eps_max}"
            )
        self._spent += c
        item = LedgerItem(
            step=len(self._items) + 1,
            mechanism=mechanism,
            cost=c,
            total=self._spent,
            note=note,
        )
        self._items.append(item)
        return item
