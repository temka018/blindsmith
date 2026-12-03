"""Out-of-process per-record worker using disposable forked children and RLIMIT_NOFILE=0."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence

from .sandbox import CompiledCandidate, Signature

_WORKER_MAIN = r"""
import importlib
import json
import os
import resource
import select
import signal
import struct
import sys

from blindsmith.sandbox import CompiledCandidate, Signature


def run() -> None:
    header = sys.stdin.buffer.readline()
    if not header:
        return
    cfg = json.loads(header.decode("utf-8"))

    mod = importlib.import_module(cfg["verifier_module"])
    fn = getattr(mod, cfg["verifier_func"])
    verifier = fn(cfg["verifier_config"]) if cfg.get("verifier_config") is not None else fn

    cand = CompiledCandidate(
        source=cfg["source"],
        cert_codes=cfg["cert_codes"],
        verifier=verifier,
        max_fuel=int(cfg["max_fuel"]),
    )
    timeout = float(cfg.get("timeout_sec", 0.08))

    sig_map = {sig: i + 1 for i, sig in enumerate(cand.signatures)}
    fuel_idx = sig_map[Signature("TRAP", "FuelExhausted", 0)]

    sys.stdout.buffer.write((json.dumps({"ok": True}) + "\n").encode("utf-8"))
    sys.stdout.buffer.flush()

    in_fd = sys.stdin.fileno()
    out_fd = sys.stdout.fileno()

    while True:
        line = sys.stdin.buffer.readline()
        if not line or line == b"__STOP__\n":
            break

        r_fd, w_fd = os.pipe()
        pid = os.fork()
        if pid == 0:
            try:
                os.close(r_fd)
                for fd in (in_fd, out_fd):
                    try:
                        os.close(fd)
                    except OSError:
                        pass

                resource.setrlimit(resource.RLIMIT_NOFILE, (0, 0))
                resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
                sys.setrecursionlimit(160)

                rec = json.loads(line.decode("utf-8"))
                sig = cand.eval_private(rec)
                idx = 0 if sig is None else sig_map.get(sig, fuel_idx)
                os.write(w_fd, struct.pack(">I", idx))
                os.close(w_fd)
            except BaseException:
                try:
                    os.write(w_fd, struct.pack(">I", fuel_idx))
                    os.close(w_fd)
                except BaseException:
                    pass
            os._exit(0)
        else:
            os.close(w_fd)
            ready, _, _ = select.select([r_fd], [], [], timeout)
            buf = b""
            if ready:
                while len(buf) < 4:
                    chunk = os.read(r_fd, 4 - len(buf))
                    if not chunk:
                        break
                    buf += chunk
            else:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass

            os.close(r_fd)
            _, status = os.waitpid(pid, 0)

            if len(buf) == 4 and os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0:
                idx = struct.unpack(">I", buf)[0]
                if idx > len(cand.signatures):
                    idx = fuel_idx
            else:
                idx = fuel_idx

            sys.stdout.buffer.write(f"{idx}\n".encode("ascii"))
            sys.stdout.buffer.flush()


if __name__ == "__main__":
    run()
"""


class ProcessWorker:
    """Evaluates private records in one-shot forked OS processes outside the vault address space."""

    def __init__(
        self,
        candidate: CompiledCandidate,
        verifier_module: str,
        verifier_func: str,
        verifier_config: Optional[Dict[str, Any]] = None,
        timeout_sec: float = 0.08,
    ) -> None:
        self.candidate = candidate
        self.verifier_module = verifier_module
        self.verifier_func = verifier_func
        self.verifier_config = verifier_config
        self.timeout_sec = timeout_sec
        self._proc: Optional[subprocess.Popen[bytes]] = None

    def __enter__(self) -> "ProcessWorker":
        pkg_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        env = {"PYTHONPATH": pkg_root, "PYTHONDONTWRITEBYTECODE": "1"}
        self._proc = subprocess.Popen(
            [sys.executable, "-u", "-c", _WORKER_MAIN],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd="/tmp",
            close_fds=True,
        )
        assert self._proc.stdin is not None and self._proc.stdout is not None

        cfg = {
            "source": self.candidate.source,
            "cert_codes": list(self.candidate.cert_codes),
            "verifier_module": self.verifier_module,
            "verifier_func": self.verifier_func,
            "verifier_config": self.verifier_config,
            "max_fuel": self.candidate.max_fuel,
            "timeout_sec": self.timeout_sec,
        }
        self._proc.stdin.write((json.dumps(cfg) + "\n").encode("utf-8"))
        self._proc.stdin.flush()

        ack_line = self._proc.stdout.readline()
        if not ack_line:
            err = self._proc.stderr.read().decode("utf-8", errors="replace") if self._proc.stderr else ""
            self.close()
            raise RuntimeError(f"worker process failed during init: {err}")
        if not json.loads(ack_line.decode("utf-8")).get("ok"):
            self.close()
            raise RuntimeError("worker rejected initialization")
        return self

    def eval_one(self, record: Dict[str, Any]) -> Optional[Signature]:
        if self._proc is None or self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("worker not running")

        payload = json.dumps(record, separators=(",", ":")) + "\n"
        self._proc.stdin.write(payload.encode("utf-8"))
        self._proc.stdin.flush()

        line = self._proc.stdout.readline()
        if not line:
            return Signature("TRAP", "FuelExhausted", 0)
        code = int(line.strip())
        if code == 0:
            return None
        pos = code - 1
        if 0 <= pos < len(self.candidate.signatures):
            return self.candidate.signatures[pos]
        return Signature("TRAP", "FuelExhausted", 0)

    def eval_many(self, records: Sequence[Dict[str, Any]]) -> List[Optional[Signature]]:
        return [self.eval_one(r) for r in records]

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.write(b"__STOP__\n")
                    self._proc.stdin.flush()
                    self._proc.stdin.close()
            except BaseException:
                pass
            try:
                self._proc.wait(timeout=1.0)
            except BaseException:
                self._proc.kill()
                self._proc.wait()
            if self._proc.stdout:
                self._proc.stdout.close()
            if self._proc.stderr:
                self._proc.stderr.close()
            self._proc = None

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
