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
import operator as op

# Evaluador seguro de expresiones aritméticas (evitamos eval() a secas,
# que ejecutaría código arbitrario si el LLM o el usuario mete algo raro).
_OPS = {
    ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
    ast.Pow: op.pow, ast.USub: op.neg, ast.Mod: op.mod,
}


def _eval(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp):
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp):
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("Expresión no soportada por el evaluador seguro.")


def calculator(expression: str) -> str:
    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval(tree.body)
        return f"Resultado de '{expression}' = {result}"
    except Exception as e:
        return f"Error evaluando '{expression}': {e}"


SCHEMA = {
    "name": "calculator",
    "description": "Evalúa una expresión aritmética simple (+, -, *, /, %, **) y devuelve el resultado.",
    "input_schema": {
        "type": "object",
        "properties": {
            "expression": {"type": "string", "description": "Expresión matemática, ej: '12 * (3 + 1)'"}
        },
        "required": ["expression"],
    },
    "required_args": ["expression"],
}
