"""OpenAI-compatible synthesizer client and iterative CEGIS driver."""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol

from .oracle import Decision, LocalAuditReport, PrivateOracle, RoundResult


class CodeSynthesizer(Protocol):
    def propose(
        self,
        task: str,
        contract: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> str: ...


def strip_code_fences(text: str) -> str:
    m = re.search(r"```(?:python)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text.strip()


class OpenAISynthesizer:
    SYSTEM_INSTRUCTIONS = (
        "Write a pure, deterministic Python solver function `def solve(record):`.\n"
        "Constraints:\n"
        "- Do not use import, try/except, class, global, nonlocal, mutable default args, "
        "attribute assignment, or identifiers/attributes starting with '_'.\n"
        "- Handle None values, empty lists, zero denominators, negative values, and graph cycles.\n"
        "- Return only a ```python ... ``` code block."
    )

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o",
        api_base: str = "https://api.openai.com/v1",
        timeout_sec: float = 45.0,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.api_base = api_base.rstrip("/")
        self.timeout_sec = timeout_sec

    def propose(
        self,
        task: str,
        contract: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> str:
        msgs: List[Dict[str, str]] = [
            {"role": "system", "content": self.SYSTEM_INSTRUCTIONS},
            {
                "role": "user",
                "content": f"Task:\n{task}\n\nContract:\n{json.dumps(contract, indent=2)}",
            },
        ]
        for h in history:
            msgs.append({"role": "assistant", "content": f"```python\n{h['code']}\n```"})
            msgs.append(
                {
                    "role": "user",
                    "content": f"Diagnostic failure on synthetic input:\n{json.dumps(h['feedback'], indent=2)}",
                }
            )

        body = json.dumps({"model": self.model, "messages": msgs, "temperature": 0.1}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.api_base}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return strip_code_fences(data["choices"][0]["message"]["content"])


@dataclass(frozen=True)
class SessionSummary:
    converged: bool
    accepted_code: Optional[str]
    rounds: int
    eps_spent: str
    eps_max: str
    history: List[RoundResult]
    audit: Optional[LocalAuditReport]


def run_synthesis_session(
    oracle: PrivateOracle,
    synthesizer: CodeSynthesizer,
    task: str,
    contract: Dict[str, Any],
    max_rounds: int = 6,
    seed: int = 2026,
) -> SessionSummary:
    chat_hist: List[Dict[str, Any]] = []
    rounds: List[RoundResult] = []

    for r in range(max_rounds):
        src = synthesizer.propose(task=task, contract=contract, history=chat_hist)
        res = oracle.evaluate(src, seed=seed + r)
        rounds.append(res)

        if res.decision == Decision.ACCEPTED:
            audit = oracle.run_local_certified(src)
            return SessionSummary(
                converged=True,
                accepted_code=src,
                rounds=r + 1,
                eps_spent=str(oracle.spent),
                eps_max=str(oracle.filter.eps_max),
                history=rounds,
                audit=audit,
            )

        if res.decision == Decision.BUDGET_EXHAUSTED:
            break

        fb = res.public_payload()
        if res.decision == Decision.REJECTED_STATIC:
            fb["ast_error"] = res.note
        chat_hist.append({"code": src, "feedback": fb})

    return SessionSummary(
        converged=False,
        accepted_code=None,
        rounds=len(rounds),
        eps_spent=str(oracle.spent),
        eps_max=str(oracle.filter.eps_max),
        history=rounds,
        audit=None,
    )
