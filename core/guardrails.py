from dataclasses import dataclass
from config import BANNED_WORDS, MAX_OUTPUT_CHARS, MAX_INPUT_CHARS

# Tipos de JSON Schema -> tipos de Python. Un tipo que no esté aquí no se valida.
_JSON_TYPES = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
}


@dataclass
class GuardrailResult:
    ok: bool
    reason: str = ""


def _find_banned_word(text: str) -> str | None:
    lowered = text.lower()
    return next((w for w in BANNED_WORDS if w.lower() in lowered), None)


def validate_input(user_text: str) -> GuardrailResult:
    if not user_text or not user_text.strip():
        return GuardrailResult(False, "La entrada está vacía.")
    word = _find_banned_word(user_text)
    if word:
        return GuardrailResult(False, f"La entrada contiene contenido no permitido: '{word}'.")
    if len(user_text) > MAX_INPUT_CHARS:
        return GuardrailResult(False, "La entrada es demasiado larga.")
    return GuardrailResult(True)


def validate_output(agent_text: str) -> GuardrailResult:
    if not agent_text or not agent_text.strip():
        return GuardrailResult(False, "La salida del agente está vacía.")
    if len(agent_text) > MAX_OUTPUT_CHARS:
        return GuardrailResult(False, "La salida excede el largo máximo permitido.")
    word = _find_banned_word(agent_text)
    if word:
        return GuardrailResult(False, f"La salida contiene contenido no permitido: '{word}'.")
    return GuardrailResult(True)


def validate_tool_call(tool_name: str, arguments: dict, known_tools: dict) -> GuardrailResult:
    if tool_name not in known_tools:
        return GuardrailResult(False, f"Tool desconocida: '{tool_name}'.")
    if not isinstance(arguments, dict):
        return GuardrailResult(False, f"Los argumentos de '{tool_name}' deben ser un objeto JSON.")
    spec = known_tools[tool_name]
    missing = [a for a in spec.get("required_args", []) if a not in arguments]
    if missing:
        return GuardrailResult(False, f"Faltan argumentos para '{tool_name}': {missing}")

    properties = spec.get("input_schema", {}).get("properties", {})
    for arg, value in arguments.items():
        type_name = properties.get(arg, {}).get("type")
        expected = _JSON_TYPES.get(type_name) if isinstance(type_name, str) else None
        if expected is None:
            continue
        # En Python bool es subclase de int, pero en JSON son tipos distintos.
        bool_as_number = isinstance(value, bool) and type_name != "boolean"
        if bool_as_number or not isinstance(value, expected):
            return GuardrailResult(
                False, f"El argumento '{arg}' de '{tool_name}' debe ser de tipo {type_name}."
            )
    return GuardrailResult(True)
