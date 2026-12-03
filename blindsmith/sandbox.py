"""Static AST validation and fuel-bounded single-record execution."""

from __future__ import annotations

import ast
import copy
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple


class ASTValidationError(Exception):
    """Candidate code failed static AST validation."""


class FuelExhausted(BaseException):
    """Step or allocation budget exceeded during candidate evaluation."""


@dataclass(frozen=True, order=True)
class Signature:
    kind: str
    code: str
    site: int

    def label(self) -> str:
        return f"{self.kind}:{self.code}@{self.site}"


def _bounded_range(*args: int) -> range:
    r = range(*args)
    if len(r) > 2_000:
        raise FuelExhausted()
    return r


SAFE_BUILTINS: Dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "filter": filter,
    "float": float,
    "frozenset": frozenset,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "map": map,
    "max": max,
    "min": min,
    "range": _bounded_range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "True": True,
    "False": False,
    "None": None,
    "AssertionError": AssertionError,
    "ValueError": ValueError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "TypeError": TypeError,
    "ZeroDivisionError": ZeroDivisionError,
}

TRAP_CODES: Tuple[str, ...] = (
    "LookupError",
    "ArithmeticError",
    "TypeOrValueError",
    "FuelExhausted",
    "InvalidOutput",
    "RuntimeError",
)


def _map_exception(exc: BaseException) -> str:
    if isinstance(exc, (FuelExhausted, RecursionError)):
        return "FuelExhausted"
    if isinstance(exc, (KeyError, IndexError)):
        return "LookupError"
    if isinstance(exc, (ZeroDivisionError, ArithmeticError)):
        return "ArithmeticError"
    if isinstance(exc, (TypeError, ValueError)):
        return "TypeOrValueError"
    return "RuntimeError"


class _EvalState:
    __slots__ = ("fuel", "branches", "ret_site", "assert_site")

    def __init__(self, max_fuel: int) -> None:
        self.fuel = max_fuel
        self.branches: Set[int] = set()
        self.ret_site = 0
        self.assert_site = 0

    def tick(self, branch: int = 0) -> bool:
        self.fuel -= 1
        if self.fuel < 0:
            raise FuelExhausted()
        if branch > 0:
            self.branches.add(branch)
        return True

    def on_return(self, site: int) -> None:
        self.tick(0)
        self.ret_site = site

    def on_assert(self, site: int) -> None:
        self.tick(0)
        self.assert_site = site

    def pow(self, base: Any, exp: Any) -> Any:
        self.tick(0)
        if isinstance(exp, (int, float)) and abs(exp) > 64:
            raise FuelExhausted()
        if isinstance(base, int) and abs(base) > (1 << 128) and isinstance(exp, int) and exp > 1:
            raise FuelExhausted()
        return base ** exp

    def lshift(self, left: Any, right: Any) -> Any:
        self.tick(0)
        if isinstance(right, int) and right > 64:
            raise FuelExhausted()
        return left << right

    def mult(self, left: Any, right: Any) -> Any:
        self.tick(0)
        if isinstance(left, (str, list, tuple, bytes)) and isinstance(right, int):
            if len(left) * max(right, 0) > 4_000:
                raise FuelExhausted()
        elif isinstance(right, (str, list, tuple, bytes)) and isinstance(left, int):
            if len(right) * max(left, 0) > 4_000:
                raise FuelExhausted()
        return left * right


def _immutable_default(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return isinstance(node.operand, ast.Constant)
    if isinstance(node, ast.Tuple):
        return all(_immutable_default(el) for el in node.elts)
    return False


class _ASTChecker(ast.NodeVisitor):
    DISALLOWED = (
        ast.Import,
        ast.ImportFrom,
        ast.Global,
        ast.Nonlocal,
        ast.ClassDef,
        ast.AsyncFunctionDef,
        ast.Await,
        ast.Yield,
        ast.YieldFrom,
        ast.With,
        ast.AsyncWith,
        ast.Try,
        ast.Delete,
    )

    ALLOWED_METHODS: FrozenSet[str] = frozenset(
        {
            "get",
            "keys",
            "values",
            "items",
            "copy",
            "update",
            "pop",
            "setdefault",
            "append",
            "extend",
            "insert",
            "remove",
            "sort",
            "reverse",
            "index",
            "count",
            "add",
            "discard",
            "union",
            "intersection",
            "difference",
            "issubset",
            "issuperset",
            "symmetric_difference",
            "split",
            "strip",
            "lower",
            "upper",
            "startswith",
            "endswith",
            "replace",
            "join",
        }
    )

    def __init__(self, max_nodes: int = 900) -> None:
        self.max_nodes = max_nodes
        self.nodes = 0
        self.found_solve = False

    def generic_visit(self, node: ast.AST) -> None:
        self.nodes += 1
        if self.nodes > self.max_nodes:
            raise ASTValidationError(f"AST exceeds {self.max_nodes} nodes")
        if isinstance(node, self.DISALLOWED):
            raise ASTValidationError(f"disallowed syntax: {type(node).__name__}")
        if hasattr(ast, "TryStar") and isinstance(node, getattr(ast, "TryStar")):
            raise ASTValidationError("disallowed syntax: TryStar")
        super().generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id.startswith("_"):
            raise ASTValidationError(f"leading underscore forbidden: {node.id!r}")
        self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> None:
        if node.arg.startswith("_"):
            raise ASTValidationError(f"leading underscore forbidden: {node.arg!r}")
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr.startswith("_"):
            raise ASTValidationError(f"private/dunder attribute forbidden: {node.attr!r}")
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            raise ASTValidationError(f"attribute mutation forbidden: {node.attr!r}")
        if node.attr not in self.ALLOWED_METHODS:
            raise ASTValidationError(f"method not in allowlist: {node.attr!r}")
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.name.startswith("_"):
            raise ASTValidationError(f"leading underscore forbidden: {node.name!r}")
        if node.decorator_list:
            raise ASTValidationError("decorators are not permitted")
        defaults = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
        for d in defaults:
            if not _immutable_default(d):
                raise ASTValidationError(f"mutable default argument in {node.name!r}")
        if node.name == "solve":
            self.found_solve = True
        self.generic_visit(node)


class _Instrumenter(ast.NodeTransformer):
    def __init__(self) -> None:
        self.branches = 0
        self.assert_sites: List[int] = []
        self.return_sites: List[int] = []

    def _next_branch(self) -> int:
        self.branches += 1
        return self.branches

    def _call_ctx(self, method: str, args: List[ast.expr]) -> ast.Call:
        return ast.Call(
            func=ast.Attribute(
                value=ast.Name(id="_st", ctx=ast.Load()),
                attr=method,
                ctx=ast.Load(),
            ),
            args=args,
            keywords=[],
        )

    def _tick_stmt(self, bid: int = 0) -> ast.stmt:
        return ast.Expr(value=self._call_ctx("tick", [ast.Constant(value=bid)]))

    def _tick_expr(self, bid: int = 0) -> ast.expr:
        return self._call_ctx("tick", [ast.Constant(value=bid)])

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        self.generic_visit(node)
        node.body = [self._tick_stmt(self._next_branch())] + node.body
        return node

    def visit_For(self, node: ast.For) -> ast.AST:
        self.generic_visit(node)
        node.body = [self._tick_stmt(self._next_branch())] + node.body
        return node

    def visit_While(self, node: ast.While) -> ast.AST:
        self.generic_visit(node)
        bid = self._next_branch()
        node.test = ast.BoolOp(op=ast.And(), values=[self._tick_expr(bid), node.test])
        node.body = [self._tick_stmt(bid)] + node.body
        return node

    def visit_If(self, node: ast.If) -> ast.AST:
        self.generic_visit(node)
        b_t = self._next_branch()
        b_f = self._next_branch()
        node.body = [self._tick_stmt(b_t)] + node.body
        node.orelse = [self._tick_stmt(b_f)] + node.orelse
        return node

    def visit_comprehension(self, node: ast.comprehension) -> ast.AST:
        self.generic_visit(node)
        node.ifs = [self._tick_expr(self._next_branch())] + node.ifs
        return node

    def visit_Assert(self, node: ast.Assert) -> List[ast.stmt]:
        self.generic_visit(node)
        sid = len(self.assert_sites) + 1
        self.assert_sites.append(sid)
        node.msg = None
        return [ast.Expr(value=self._call_ctx("on_assert", [ast.Constant(value=sid)])), node]

    def visit_Raise(self, node: ast.Raise) -> List[ast.stmt]:
        self.generic_visit(node)
        sid = len(self.assert_sites) + 1
        self.assert_sites.append(sid)
        bare_raise = ast.Raise(
            exc=ast.Call(func=ast.Name(id="AssertionError", ctx=ast.Load()), args=[], keywords=[]),
            cause=None,
        )
        return [ast.Expr(value=self._call_ctx("on_assert", [ast.Constant(value=sid)])), bare_raise]

    def visit_Return(self, node: ast.Return) -> List[ast.stmt]:
        self.generic_visit(node)
        sid = len(self.return_sites) + 1
        self.return_sites.append(sid)
        return [ast.Expr(value=self._call_ctx("on_return", [ast.Constant(value=sid)])), node]

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.Pow):
            return self._call_ctx("pow", [node.left, node.right])
        if isinstance(node.op, ast.LShift):
            return self._call_ctx("lshift", [node.left, node.right])
        if isinstance(node.op, ast.Mult):
            return self._call_ctx("mult", [node.left, node.right])
        return node


VerifierFn = Callable[[Dict[str, Any], Any], Optional[str]]


@dataclass(frozen=True)
class TraceOutcome:
    signature: Optional[Signature]
    branches: FrozenSet[int]
    fuel_used: int
    output: Any = None


class CompiledCandidate:
    """Validated and instrumented representation of an untrusted candidate solver."""

    def __init__(
        self,
        source: str,
        cert_codes: Sequence[str],
        verifier: VerifierFn,
        max_fuel: int = 10_000,
        max_nodes: int = 900,
        max_signatures: int = 64,
    ) -> None:
        self.source = source
        self.cert_codes = tuple(sorted(set(cert_codes)))
        self.verifier = verifier
        self.max_fuel = max_fuel

        try:
            tree = ast.parse(source, mode="exec")
        except SyntaxError as exc:
            raise ASTValidationError(f"syntax error: {exc.msg}") from exc

        checker = _ASTChecker(max_nodes=max_nodes)
        checker.visit(tree)
        if not checker.found_solve:
            raise ASTValidationError("missing required entrypoint `def solve(record):`")

        inst = _Instrumenter()
        tree = inst.visit(tree)
        ast.fix_missing_locations(tree)

        self.return_sites: Tuple[int, ...] = (0,) + tuple(inst.return_sites)
        sigs: List[Signature] = []
        for s in inst.assert_sites:
            sigs.append(Signature("ASSERT", "AssertionError", s))
        for r in self.return_sites:
            for c in self.cert_codes:
                sigs.append(Signature("CERT", c, r))
        for t in TRAP_CODES:
            sigs.append(Signature("TRAP", t, 0))

        if len(sigs) > max_signatures:
            raise ASTValidationError(f"signature count {len(sigs)} exceeds limit {max_signatures}")

        self.signatures: Tuple[Signature, ...] = tuple(sigs)
        self._sig_set: FrozenSet[Signature] = frozenset(sigs)
        self._code = compile(tree, filename="<candidate>", mode="exec")

    def _exec_one(self, record: Dict[str, Any]) -> Tuple[Optional[Signature], FrozenSet[int], int, Any]:
        rec_prog = copy.deepcopy(record)
        rec_ver = copy.deepcopy(record)
        st = _EvalState(self.max_fuel)
        ns: Dict[str, Any] = {"__builtins__": SAFE_BUILTINS, "_st": st}

        sig: Optional[Signature] = None
        out: Any = None
        prev_limit = sys.getrecursionlimit()

        try:
            sys.setrecursionlimit(min(prev_limit, 220))
            exec(self._code, ns, ns)
            fn = ns.get("solve")
            if not callable(fn):
                sig = Signature("TRAP", "InvalidOutput", 0)
            else:
                out = fn(rec_prog)
        except AssertionError:
            if st.assert_site > 0:
                sig = Signature("ASSERT", "AssertionError", st.assert_site)
            else:
                sig = Signature("TRAP", "RuntimeError", 0)
        except BaseException as exc:
            sig = Signature("TRAP", _map_exception(exc), 0)
        finally:
            sys.setrecursionlimit(prev_limit)

        if sig is None:
            try:
                err = self.verifier(rec_ver, out)
            except Exception:
                err = None
                sig = Signature("TRAP", "InvalidOutput", 0)

            if sig is None and err is not None:
                if err in self.cert_codes:
                    rs = st.ret_site if st.ret_site in self.return_sites else 0
                    sig = Signature("CERT", err, rs)
                else:
                    sig = Signature("TRAP", "InvalidOutput", 0)

        if sig is not None and sig not in self._sig_set:
            sig = Signature("TRAP", "RuntimeError", 0)

        used = self.max_fuel - max(st.fuel, 0)
        return sig, frozenset(st.branches), used, out

    def eval_private(self, record: Dict[str, Any]) -> Optional[Signature]:
        sig, _, _, _ = self._exec_one(record)
        return sig

    def eval_public_trace(self, synthetic_record: Dict[str, Any]) -> TraceOutcome:
        sig, branches, used, out = self._exec_one(synthetic_record)
        return TraceOutcome(signature=sig, branches=branches, fuel_used=used, output=out)
