from dataclasses import dataclass
from config import BANNED_WORDS, MAX_OUTPUT_CHARS, MAX_INPUT_CHARS


@dataclass
class GuardrailResult:
    ok: bool
    reason: str = ""


def validate_input(user_text: str) -> GuardrailResult:
    if not user_text or not user_text.strip():
        return GuardrailResult(False, "La entrada está vacía.")
    for word in BANNED_WORDS:
        if word.lower() in user_text.lower():
            return GuardrailResult(False, f"La entrada contiene contenido no permitido: '{word}'.")
    if len(user_text) > MAX_INPUT_CHARS:
        return GuardrailResult(False, "La entrada es demasiado larga.")
    return GuardrailResult(True)


def validate_output(agent_text: str) -> GuardrailResult:
    if not agent_text or not agent_text.strip():
        return GuardrailResult(False, "La salida del agente está vacía.")
    if len(agent_text) > MAX_OUTPUT_CHARS:
        return GuardrailResult(False, "La salida excede el largo máximo permitido.")
    for word in BANNED_WORDS:
        if word.lower() in agent_text.lower():
            return GuardrailResult(False, f"La salida contiene contenido no permitido: '{word}'.")
    return GuardrailResult(True)


def validate_tool_call(tool_name: str, arguments: dict, known_tools: dict) -> GuardrailResult:
    if tool_name not in known_tools:
        return GuardrailResult(False, f"Tool desconocida: '{tool_name}'.")
    spec = known_tools[tool_name]
    required = spec.get("required_args", [])
    missing = [a for a in required if a not in arguments]
    if missing:
        return GuardrailResult(False, f"Faltan argumentos para '{tool_name}': {missing}")
    return GuardrailResult(True)
