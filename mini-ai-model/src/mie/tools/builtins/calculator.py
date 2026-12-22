"""Calculator: arithmetic over a strict AST allowlist (never ``eval``).

No names beyond a small constant/function table, no attribute access, no
subscripts, no calls to arbitrary objects. Expression length, node count,
exponent size and result magnitude are bounded to stop resource exhaustion.
"""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable

from pydantic import Field

from mie.core.exceptions import ToolExecutionError, ToolTimeoutError, ToolValidationError
from mie.tools.builtins.common import sanitise_untrusted_text
from mie.tools.registry import ToolContext, make_tool
from mie.tools.schemas import ToolInput, ToolOutput

MAX_EXPRESSION_LENGTH = 512
MAX_NODES = 64
MAX_DEPTH = 24
MAX_POW_EXPONENT = 100
MAX_MAGNITUDE = 1e100

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_FUNCTIONS: dict[str, tuple[Callable[..., float], int, int]] = {
    "abs": (abs, 1, 1),
    "round": (round, 1, 2),
    "min": (min, 2, 8),
    "max": (max, 2, 8),
    "sqrt": (math.sqrt, 1, 1),
    "log": (math.log, 1, 2),
    "log10": (math.log10, 1, 1),
    "exp": (math.exp, 1, 1),
    "sin": (math.sin, 1, 1),
    "cos": (math.cos, 1, 1),
    "tan": (math.tan, 1, 1),
    "floor": (math.floor, 1, 1),
    "ceil": (math.ceil, 1, 1),
}
_CONSTANTS: dict[str, float] = {"pi": math.pi, "e": math.e, "tau": math.tau}


class CalculatorInput(ToolInput):
    expression: str = Field(min_length=1, max_length=MAX_EXPRESSION_LENGTH)


class CalculatorOutput(ToolOutput):
    expression: str
    result: float
    integer: bool


def _bounded(value: float) -> float:
    if isinstance(value, complex):
        raise ToolValidationError("Complex results are not supported")
    if not math.isfinite(value):
        raise ToolValidationError("Result is not a finite number")
    if abs(value) > MAX_MAGNITUDE:
        raise ToolValidationError("Result exceeds the allowed magnitude")
    return value


def _evaluate(node: ast.AST, depth: int, ctx: ToolContext) -> float:
    if depth > MAX_DEPTH:
        raise ToolValidationError("Expression is nested too deeply")
    ctx.raise_if_cancelled()
    if isinstance(node, ast.Expression):
        return _evaluate(node.body, depth + 1, ctx)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ToolValidationError("Only numeric literals are allowed")
        return _bounded(float(node.value))
    if isinstance(node, ast.Name):
        if node.id in _CONSTANTS:
            return _CONSTANTS[node.id]
        raise ToolValidationError(f"Unknown name: {node.id}")
    if isinstance(node, ast.UnaryOp):
        operand = _evaluate(node.operand, depth + 1, ctx)
        if isinstance(node.op, ast.UAdd):
            return operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise ToolValidationError("Only unary + and - are allowed")
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        function = _BIN_OPS.get(op_type)
        if function is None:
            raise ToolValidationError("Operator is not allowed")
        left = _evaluate(node.left, depth + 1, ctx)
        right = _evaluate(node.right, depth + 1, ctx)
        if op_type is ast.Pow:
            if abs(right) > MAX_POW_EXPONENT:
                raise ToolValidationError(f"Exponent magnitude is limited to {MAX_POW_EXPONENT}")
            if abs(left) > MAX_MAGNITUDE:
                raise ToolValidationError("Base magnitude is too large")
        try:
            result = function(left, right)
        except ZeroDivisionError as exc:
            raise ToolExecutionError("Division by zero") from exc
        except OverflowError as exc:
            raise ToolValidationError("Arithmetic overflow") from exc
        return _bounded(result)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCTIONS:
            raise ToolValidationError("Only allowlisted math functions may be called")
        if node.keywords:
            raise ToolValidationError("Keyword arguments are not allowed")
        spec = _FUNCTIONS[node.func.id]
        function, min_args, max_args = spec
        if not min_args <= len(node.args) <= max_args:
            raise ToolValidationError(
                f"Function '{node.func.id}' expects {min_args} to {max_args} arguments"
            )
        args = [_evaluate(arg, depth + 1, ctx) for arg in node.args]
        if node.func.id == "round" and len(args) == 2:
            digits = args[1]
            if not float(digits).is_integer() or abs(digits) > 10:
                raise ToolValidationError("round() digits must be an integer between -10 and 10")
            args[1] = int(digits)
        try:
            result = function(*args)
        except (ValueError, TypeError) as exc:
            raise ToolExecutionError(f"Math error in '{node.func.id}'") from exc
        except OverflowError as exc:
            raise ToolValidationError("Arithmetic overflow") from exc
        return _bounded(float(result))
    raise ToolValidationError("Expression contains an unsupported element")


def _handle(args: CalculatorInput, ctx: ToolContext) -> CalculatorOutput:
    expression = sanitise_untrusted_text(args.expression).strip()
    if not expression:
        raise ToolValidationError("expression must not be empty")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ToolValidationError("Expression is not valid arithmetic") from exc
    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > MAX_NODES:
        raise ToolValidationError(f"Expression is limited to {MAX_NODES} syntax nodes")
    try:
        result = _evaluate(tree, 0, ctx)
    except RecursionError as exc:
        raise ToolValidationError("Expression is nested too deeply") from exc
    except ToolTimeoutError:
        raise
    return CalculatorOutput(
        expression=expression,
        result=float(result),
        integer=float(result).is_integer() and abs(result) < 2**53,
    )


def build_calculator_tool():
    return make_tool(
        name="calculator",
        title="Calculator",
        description=(
            "Evaluate a bounded arithmetic expression with + - * / // % **, parentheses, "
            "numeric constants (pi, e, tau) and allowlisted math functions. No variables, "
            "code execution or string operations."
        ),
        handler=_handle,
        input_model=CalculatorInput,
        output_model=CalculatorOutput,
        scope="pure",
        timeout_seconds=2.0,
    )
