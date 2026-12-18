"""
tools/calculator.py
=====================
ESLABÓN: Tools / Function calling (herramienta local #1).

Una "tool" es simplemente una función de Python normal, más una
descripción en lenguaje natural + un JSON Schema de sus argumentos,
para que el LLM sepa que existe y cómo invocarla. Aquí la función y su
"tarjeta de presentación" (schema) viven juntas para que sea fácil de
leer, pero en registry.py se juntan todas las tools del proyecto.
"""

import ast
import math
import operator as op

# Evaluador seguro de expresiones aritméticas (evitamos eval() a secas,
# que ejecutaría código arbitrario si el LLM o el usuario mete algo raro).
_BIN_OPS = {
    ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv, ast.Mod: op.mod,
}
_UNARY_OPS = {ast.UAdd: op.pos, ast.USub: op.neg}

# Sin estos límites, algo como 9**9**9 bloquearía el proceso.
_MAX_EXPRESSION_CHARS = 500
_MAX_POW_BITS = 10_000


def _safe_pow(base, exponent):
    if isinstance(base, int) and isinstance(exponent, int):
        if base.bit_length() * abs(exponent) > _MAX_POW_BITS:
            raise ValueError("La potencia es demasiado grande.")
    return base ** exponent


def _eval(node):
    # type() exacto: descarta textos, None, números complejos y booleanos.
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Pow):
            return _safe_pow(_eval(node.left), _eval(node.right))
        if type(node.op) in _BIN_OPS:
            return _BIN_OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval(node.operand))
    raise ValueError(
        "Expresión no soportada por el evaluador seguro. Usa solo números, paréntesis y + - * / // % **."
    )


def calculator(expression: str) -> str:
    try:
        if len(expression) > _MAX_EXPRESSION_CHARS:
            raise ValueError(f"La expresión supera los {_MAX_EXPRESSION_CHARS} caracteres.")
        result = _eval(ast.parse(expression.strip(), mode="eval").body)
        if isinstance(result, complex) or (isinstance(result, float) and not math.isfinite(result)):
            raise ValueError("El resultado no es un número real finito.")
        return f"Resultado de '{expression}' = {result}"
    except Exception as e:
        return f"Error evaluando '{str(expression)[:100]}': {e}"


SCHEMA = {
    "name": "calculator",
    "description": "Evalúa una expresión aritmética simple (+, -, *, /, //, %, **) y devuelve el resultado.",
    "input_schema": {
        "type": "object",
        "properties": {
            "expression": {"type": "string", "description": "Expresión matemática, ej: '12 * (3 + 1)'"}
        },
        "required": ["expression"],
    },
    "required_args": ["expression"],
}
