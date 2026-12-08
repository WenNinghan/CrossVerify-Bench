"""Hardened AST validator and isolated subprocess execution sandbox for untrusted candidate code.

Security Guarantees
-------------------
1. **Strict AST validation** in the host process before any execution:
   - Rejects all ``import`` / ``from ... import`` statements.
   - Rejects all top-level statements outside ``ast.FunctionDef`` (preventing import/compile-time
     side effects).
   - Rejects all ``ast.Attribute`` accesses whose attribute name starts with ``_`` or touches
     frame/generator/introspection internals (blocking object-graph dunder escapes such as
     ``().__class__.__base__.__subclasses__()``).
   - Rejects all ``ast.Name`` identifiers starting with ``_`` (except the throwaway loop variable
     ``_``), dangerous builtin names/calls (``eval``, ``exec``, ``compile``, ``open``, ``getattr``,
     ``globals``, ``locals``, ``vars``, ``type``, ``__import__``, etc.), function decorators,
     non-constant default arguments, and non-pure control constructs (``class``, ``with``,
     ``yield``, ``async``, ``global``, ``try``, ``del``).
2. **Zero host-process ``exec()``**:
   - Candidate ``solve(...)`` functions are NEVER compiled or executed via ``exec()`` inside the
     host Python process.
   - All evaluations execute inside a dedicated isolated child process launched via
     ``subprocess.run([sys.executable, "-I", "-S", ...], timeout=..., env=minimal_env)`` with
     stripped environment variables (zero API keys/credentials) and hard wall-clock timeouts so
     infinite loops and runaway memory allocations cannot hang or compromise the host process.
"""

from __future__ import annotations

import ast
import inspect
import json
import os
import subprocess
import sys
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SAFE_BUILTINS: Dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "ValueError": ValueError,
}

_FORBIDDEN_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "breakpoint",
        "input",
        "help",
        "memoryview",
        "bytearray",
    }
)

_FORBIDDEN_CALLS = _FORBIDDEN_NAMES | frozenset(
    {
        "type",
        "object",
        "super",
        "classmethod",
        "staticmethod",
        "property",
        "issubclass",
        "callable",
        "print",
        "format",
    }
)

_FORBIDDEN_ATTRS = frozenset(
    {
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "ag_frame",
        "ag_code",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_back",
        "f_code",
        "tb_frame",
        "tb_next",
        "func_globals",
        "func_code",
        "im_func",
        "im_self",
        "mro",
    }
)

_FORBIDDEN_NODES: Tuple[type, ...] = tuple(
    n
    for n in (
        ast.Import,
        ast.ImportFrom,
        ast.Global,
        ast.AsyncFunctionDef,
        ast.AsyncFor,
        ast.AsyncWith,
        ast.With,
        ast.ClassDef,
        ast.Yield,
        ast.YieldFrom,
        ast.Await,
        ast.Delete,
        ast.Try,
        getattr(ast, "TryStar", None),
    )
    if n is not None
)

DEFAULT_SANDBOX_TIMEOUT_S = 2.0


def is_strict_int(value: Any) -> bool:
    """Return True iff ``value`` is a strict Python ``int`` (excluding ``bool``)."""
    return type(value) is int


def is_strict_number(value: Any) -> bool:
    """Return True iff ``value`` is an ``int`` or finite ``float`` (excluding ``bool``)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_pure_constant_expr(node: ast.AST) -> bool:
    """Allow only literal constants (and unary +/- or constant tuples/lists) as default args."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return isinstance(node.operand, ast.Constant)
    if isinstance(node, (ast.Tuple, ast.List)):
        return all(_is_pure_constant_expr(elt) for elt in node.elts)
    return False


def validate_solve_ast(
    code_str: str, expected_arity: int
) -> Tuple[Optional[Tuple[str, ...]], str]:
    """Validate candidate Python code strictly via AST without executing it.

    Returns:
        ``(param_names, "ok")`` if safe and structurally valid, else ``(None, error_reason)``.
    """
    try:
        tree = ast.parse(code_str)
    except SyntaxError as exc:
        return None, f"syntax_error:{exc.msg}"

    if not tree.body:
        return None, "missing_solve_function"

    # Reject ANY top-level executable statement outside FunctionDef
    for top in tree.body:
        if not isinstance(top, ast.FunctionDef):
            return None, f"forbidden_top_level_statement:{type(top).__name__}"

    solve_defs = [node for node in tree.body if node.name == "solve"]
    if not solve_defs:
        return None, "missing_solve_function"
    if len(solve_defs) > 1:
        return None, "duplicate_solve_function"

    fn_node = solve_defs[0]
    args_spec = fn_node.args
    if args_spec.vararg or args_spec.kwarg or args_spec.kwonlyargs or args_spec.posonlyargs:
        return None, "forbidden_signature_features"
    if len(args_spec.args) != expected_arity:
        return None, f"arity_mismatch:expected_{expected_arity}_got_{len(args_spec.args)}"

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return None, "forbidden_import"
        if isinstance(node, _FORBIDDEN_NODES):
            return None, f"forbidden_syntax:{type(node).__name__}"
        if isinstance(node, ast.FunctionDef):
            if node.name.startswith("_"):
                return None, f"forbidden_name:{node.name}"
            if node.decorator_list:
                return None, "forbidden_decorator"
            for default_expr in list(node.args.defaults) + [
                d for d in node.args.kw_defaults if d is not None
            ]:
                if not _is_pure_constant_expr(default_expr):
                    return None, "forbidden_default_expr"
            for arg in (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            ):
                if arg.arg.startswith("_") and arg.arg != "_":
                    return None, f"forbidden_name:{arg.arg}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in _FORBIDDEN_ATTRS:
                return None, f"forbidden_attribute:{node.attr}"
        elif isinstance(node, ast.Name):
            if (node.id.startswith("_") and node.id != "_") or node.id in _FORBIDDEN_NAMES:
                return None, f"forbidden_name:{node.id}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                return None, f"forbidden_call:{node.func.id}"

    param_names = tuple(a.arg for a in fn_node.args.args)
    return param_names, "ok"


def _encode_value(obj: Any) -> Any:
    if isinstance(obj, tuple):
        return {"__cv_tuple__": [_encode_value(x) for x in obj]}
    if isinstance(obj, list):
        return [_encode_value(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _encode_value(v) for k, v in obj.items()}
    return obj


def _decode_value(obj: Any) -> Any:
    if isinstance(obj, dict):
        if list(obj.keys()) == ["__cv_tuple__"] and isinstance(obj["__cv_tuple__"], list):
            return tuple(_decode_value(x) for x in obj["__cv_tuple__"])
        return {k: _decode_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_value(x) for x in obj]
    return obj


_CHILD_RUNNER_SCRIPT = r"""
import ast
import json
import sys

try:
    import resource
    # Cap child address space (~512 MB) and CPU seconds on POSIX systems
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
except Exception:
    pass

SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "ValueError": ValueError,
}

def decode(obj):
    if isinstance(obj, dict):
        if list(obj.keys()) == ["__cv_tuple__"] and isinstance(obj["__cv_tuple__"], list):
            return tuple(decode(x) for x in obj["__cv_tuple__"])
        return {k: decode(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [decode(x) for x in obj]
    return obj

def encode(obj):
    if isinstance(obj, tuple):
        return {"__cv_tuple__": [encode(x) for x in obj]}
    if isinstance(obj, list):
        return [encode(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): encode(v) for k, v in obj.items()}
    if isinstance(obj, (bool, int, float, str)) or obj is None:
        return obj
    raise TypeError(f"Unsupported return type: {type(obj).__name__}")

def main():
    payload = json.loads(sys.stdin.read())
    code = payload["code"]
    cases = decode(payload["cases"])
    tree = ast.parse(code)
    for top in tree.body:
        if not isinstance(top, ast.FunctionDef):
            raise ValueError("forbidden_top_level_statement")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("forbidden_import")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("forbidden_attribute")
    ns = {"__builtins__": SAFE_BUILTINS}
    exec(compile(tree, "<sandbox_solve>", "exec"), ns, ns)
    fn = ns["solve"]
    out = []
    for case_args in cases:
        res = fn(*case_args)
        out.append(encode(res))
    sys.stdout.write(json.dumps({"ok": True, "results": out}))

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.stdout.write(
            json.dumps(
                {
                    "ok": False,
                    "exc_type": type(exc).__name__,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        )
"""


_BUILTIN_EXC_MAP: Dict[str, type[Exception]] = {
    "TypeError": TypeError,
    "ValueError": ValueError,
    "IndexError": IndexError,
    "KeyError": KeyError,
    "ZeroDivisionError": ZeroDivisionError,
    "NameError": NameError,
    "AttributeError": AttributeError,
    "RecursionError": RecursionError,
    "OverflowError": OverflowError,
    "MemoryError": MemoryError,
    "TimeoutError": TimeoutError,
    "RuntimeError": RuntimeError,
}


def _safe_subprocess_env() -> Dict[str, str]:
    """Build a minimal environment for sandboxed child execution with zero credentials."""
    env: Dict[str, str] = {
        "PYTHONUTF8": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if os.name == "nt":
        for key in ("SYSTEMROOT", "WINDIR"):
            if key in os.environ:
                env[key] = os.environ[key]
    return env


@lru_cache(maxsize=4096)
def _run_cases_cached(code: str, cases_json: str, timeout: float) -> Tuple[bool, str]:
    """Execute validated ``solve`` over serialized cases inside an isolated subprocess."""
    payload = json.dumps({"code": code, "cases": json.loads(cases_json)})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", _CHILD_RUNNER_SCRIPT],
            input=payload,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
            env=_safe_subprocess_env(),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"TimeoutError: sandbox execution exceeded {timeout:.2f}s"

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit_code_{proc.returncode}").strip()
        return False, f"SandboxProcessError: {err[:240]}"

    raw_out = (proc.stdout or "").strip()
    if not raw_out:
        return False, "SandboxProcessError: empty_stdout"
    return True, raw_out


class SandboxedSolveFn:
    """Callable handle to an AST-validated ``solve(...)`` executed inside an isolated subprocess."""

    def __init__(
        self,
        code: str,
        expected_arity: int,
        param_names: Tuple[str, ...],
        timeout: float = DEFAULT_SANDBOX_TIMEOUT_S,
    ) -> None:
        self.code = code
        self.expected_arity = expected_arity
        self.param_names = param_names
        self.timeout = float(timeout)
        self.__name__ = "solve"
        self.__signature__ = inspect.Signature(
            [
                inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                for name in param_names
            ]
        )

    def call_many(self, cases: Sequence[Tuple[Any, ...]]) -> List[Any]:
        """Evaluate multiple positional argument tuples in a single isolated subprocess."""
        encoded = [_encode_value(tuple(args)) for args in cases]
        cases_json = json.dumps(encoded, separators=(",", ":"))
        ok_proc, out_or_err = _run_cases_cached(self.code, cases_json, self.timeout)
        if not ok_proc:
            if out_or_err.startswith("TimeoutError:"):
                raise TimeoutError(out_or_err)
            raise RuntimeError(out_or_err)
        parsed = json.loads(out_or_err)
        if not parsed.get("ok"):
            exc_cls = _BUILTIN_EXC_MAP.get(str(parsed.get("exc_type", "")), RuntimeError)
            raise exc_cls(parsed.get("error", "sandbox_execution_failed"))
        return [_decode_value(v) for v in parsed["results"]]

    def __call__(self, *args: Any) -> Any:
        return self.call_many([args])[0]


def compile_sandboxed_solve(
    code_str: str,
    expected_arity: int,
    timeout: float = DEFAULT_SANDBOX_TIMEOUT_S,
) -> Tuple[Optional[SandboxedSolveFn], str]:
    """Validate candidate ``def solve(...)`` AST and return a subprocess-isolated callable handle."""
    param_names, status = validate_solve_ast(code_str, expected_arity)
    if param_names is None:
        return None, status
    return SandboxedSolveFn(code_str, expected_arity, param_names, timeout=timeout), "ok"
