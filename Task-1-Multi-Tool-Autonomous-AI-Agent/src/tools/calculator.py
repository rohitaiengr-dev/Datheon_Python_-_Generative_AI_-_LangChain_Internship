"""Safe AST-backed Python math calculator tool for LangChain."""

from __future__ import annotations

import ast
import math
import operator
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field

_MAX_EXPONENT = 1000
_MAX_FACTORIAL = 500
_MAX_RANGE_LEN = 10000

_BINARY_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}

_COMPARE_OPS: dict[type[ast.cmpop], Any] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def _safe_factorial(n: int | float) -> int:
    if isinstance(n, float):
        if not n.is_integer():
            raise ValueError("factorial() requires an integer argument.")
        n = int(n)
    if n < 0 or n > _MAX_FACTORIAL:
        raise ValueError(f"factorial() argument must be between 0 and {_MAX_FACTORIAL}.")
    return math.factorial(n)


def _safe_range(*args: int) -> range:
    r = range(*args)
    if len(r) > _MAX_RANGE_LEN:
        raise ValueError(f"range() length exceeds safety limit ({_MAX_RANGE_LEN}).")
    return r


_SAFE_FUNCTIONS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "range": _safe_range,
    "zip": zip,
    "enumerate": enumerate,
    "pow": pow,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "degrees": math.degrees,
    "radians": math.radians,
    "ceil": math.ceil,
    "floor": math.floor,
    "factorial": _safe_factorial,
    "gcd": math.gcd,
    "comb": math.comb,
    "perm": math.perm,
}

_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "inf": math.inf,
}


def _assign_target(target: ast.AST, value: Any, env: dict[str, Any]) -> None:
    if isinstance(target, ast.Name):
        env[target.id] = value
        return
    if isinstance(target, (ast.Tuple, ast.List)):
        seq = list(value)
        if len(seq) != len(target.elts):
            raise ValueError("Unpacking length mismatch in assignment.")
        for sub_target, sub_val in zip(target.elts, seq):
            _assign_target(sub_target, sub_val, env)
        return
    raise ValueError("Only simple variable or tuple unpacking assignments are supported.")


def _eval_comprehensions(
    generators: list[ast.comprehension],
    elt_node: ast.AST,
    env: dict[str, Any],
    output_lines: list[str],
) -> list[Any]:
    results: list[Any] = []

    def _walk(gen_idx: int, local_env: dict[str, Any]) -> None:
        if gen_idx == len(generators):
            results.append(_eval_node(elt_node, local_env, output_lines))
            return
        gen = generators[gen_idx]
        iterable = _eval_node(gen.iter, local_env, output_lines)
        for item in iterable:
            next_env = dict(local_env)
            _assign_target(gen.target, item, next_env)
            if all(_eval_node(cond, next_env, output_lines) for cond in gen.ifs):
                _walk(gen_idx + 1, next_env)

    _walk(0, dict(env))
    return results


def _eval_node(node: ast.AST, env: dict[str, Any], output_lines: list[str]) -> Any:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, str, bool)):
            return node.value
        raise ValueError(f"Unsupported constant type: {type(node.value).__name__}")

    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[node.id]
        raise ValueError(f"Unknown variable or constant: '{node.id}'")

    if isinstance(node, ast.List):
        return [_eval_node(elt, env, output_lines) for elt in node.elts]

    if isinstance(node, ast.Tuple):
        return tuple(_eval_node(elt, env, output_lines) for elt in node.elts)

    if isinstance(node, ast.Subscript):
        container = _eval_node(node.value, env, output_lines)
        if isinstance(node.slice, ast.Slice):
            start = _eval_node(node.slice.lower, env, output_lines) if node.slice.lower else None
            stop = _eval_node(node.slice.upper, env, output_lines) if node.slice.upper else None
            step = _eval_node(node.slice.step, env, output_lines) if node.slice.step else None
            return container[slice(start, stop, step)]
        index = _eval_node(node.slice, env, output_lines)
        return container[index]

    if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
        return _eval_comprehensions(node.generators, node.elt, env, output_lines)

    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for val_node in node.values:
            if isinstance(val_node, ast.FormattedValue):
                val = _eval_node(val_node.value, env, output_lines)
                fmt = ""
                if val_node.format_spec is not None:
                    fmt = str(_eval_node(val_node.format_spec, env, output_lines))
                parts.append(format(val, fmt) if fmt else str(val))
            else:
                parts.append(str(_eval_node(val_node, env, output_lines)))
        return "".join(parts)

    if isinstance(node, ast.Compare):
        left = _eval_node(node.left, env, output_lines)
        for op, comparator in zip(node.ops, node.comparators):
            cmp_fn = _COMPARE_OPS.get(type(op))
            if cmp_fn is None:
                raise ValueError(f"Unsupported comparison operator: {type(op).__name__}")
            right = _eval_node(comparator, env, output_lines)
            if not cmp_fn(left, right):
                return False
            left = right
        return True

    if isinstance(node, ast.IfExp):
        test_val = _eval_node(node.test, env, output_lines)
        branch = node.body if test_val else node.orelse
        return _eval_node(branch, env, output_lines)

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_fn(_eval_node(node.operand, env, output_lines))

    if isinstance(node, ast.BinOp):
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _eval_node(node.left, env, output_lines)
        right = _eval_node(node.right, env, output_lines)
        if isinstance(node.op, ast.Pow) and isinstance(right, (int, float)) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"Exponent {right} exceeds safety limit ({_MAX_EXPONENT}).")
        return op_fn(left, right)

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only direct function calls are allowed (e.g., sqrt(16)).")
        if node.func.id == "print":
            if node.keywords:
                raise ValueError("Keyword arguments are not supported in math expressions.")
            args = [_eval_node(arg, env, output_lines) for arg in node.args]
            line = " ".join(str(a) for a in args)
            output_lines.append(line)
            return line
        fn = _SAFE_FUNCTIONS.get(node.func.id)
        if fn is None:
            raise ValueError(f"Function '{node.func.id}' is not permitted.")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported in math expressions.")
        args = [_eval_node(arg, env, output_lines) for arg in node.args]
        if fn is pow and len(args) >= 2 and isinstance(args[1], (int, float)) and abs(args[1]) > _MAX_EXPONENT:
            raise ValueError(f"Exponent {args[1]} exceeds safety limit ({_MAX_EXPONENT}).")
        return fn(*args)

    raise ValueError(f"Unsupported expression syntax: {type(node).__name__}")


def evaluate_math_expression(expression: str) -> str:
    """Safely evaluate one or more Python arithmetic/math statements.

    Supports operators (+, -, *, /, //, %, **), lists/tuples, indexing,
    comprehensions, f-strings, print(), math functions (sqrt, log, sin, cos,
    round, sum, min, max, etc.), constants (pi, e, tau), and intermediate
    variable assignments separated by semicolons or newlines.
    """
    cleaned = expression.strip()
    if not cleaned:
        return "Calculator Error: Empty expression provided."

    try:
        tree = ast.parse(cleaned, mode="exec")
    except SyntaxError as exc:
        return f"Calculator Error: Invalid syntax ({exc.msg})."

    if not tree.body:
        return "Calculator Error: No statements to evaluate."

    env: dict[str, Any] = {}
    output_lines: list[str] = []
    last_value: Any = None
    last_was_print = False

    try:
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                if len(stmt.targets) != 1:
                    return "Calculator Error: Chained assignments are not supported."
                val = _eval_node(stmt.value, env, output_lines)
                _assign_target(stmt.targets[0], val, env)
                last_value = val
                last_was_print = False
            elif isinstance(stmt, ast.Expr):
                last_was_print = (
                    isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Name)
                    and stmt.value.func.id == "print"
                )
                last_value = _eval_node(stmt.value, env, output_lines)
            else:
                return f"Calculator Error: Unsupported statement type '{type(stmt).__name__}'."
    except ZeroDivisionError:
        return "Calculator Error: Division by zero."
    except (ValueError, TypeError, OverflowError, IndexError) as exc:
        return f"Calculator Error: {exc}"

    if output_lines and last_was_print:
        return "Result:\n" + "\n".join(output_lines)

    if isinstance(last_value, float):
        formatted = f"{int(last_value)} (float: {last_value})" if last_value.is_integer() else f"{last_value:.10g}"
    else:
        formatted = str(last_value)

    if output_lines:
        return "\n".join(output_lines) + f"\nResult: {formatted}"
    return f"Result: {formatted}"


class CalculatorInput(BaseModel):
    expression: str = Field(
        description=(
            "A valid Python mathematical expression or multi-line calculation script. "
            "Examples: '(485000 + 312000) * 0.15', 'sqrt(144) + round(3.14159, 2)', "
            "'rev = 3873000; cost = 2311000; (rev - cost) / rev * 100'."
        )
    )


@tool("python_calculator", args_schema=CalculatorInput)
def python_calculator(expression: str) -> str:
    """Evaluate exact mathematical, financial, statistical, or scientific expressions safely in Python."""
    return evaluate_math_expression(expression)
