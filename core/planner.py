import json

from core.llm_client import LLMClient

PLANNER_SYSTEM_PROMPT = """Eres un PLANNER. No ejecutas herramientas ni respondes la tarea tú mismo.
Tu único trabajo es leer el objetivo del usuario y devolver, en formato JSON estricto,
una lista de 2 a 4 subtareas concretas, accionables y ordenadas, que un agente 'worker'
(con acceso a búsqueda web, base de conocimiento local (RAG), calculadora, herramientas MCP
y capacidad de guardar archivos) debería ejecutar en orden para cumplir el objetivo.

Formato de salida EXACTO (sin texto adicional antes o después):
{"subtasks": ["subtarea 1", "subtarea 2", "subtarea 3"]}
"""

CRITIC_SYSTEM_PROMPT = """Eres un CRITIC. Recibes el objetivo original del usuario y un borrador
de respuesta final. Tu trabajo es decidir si el borrador cumple razonablemente el objetivo.
Responde SOLO con 'OK' si el borrador es aceptable, o con una frase corta indicando qué le falta."""


class Planner:
    def __init__(self, logger):
        self.llm = LLMClient()
        self.logger = logger

    def plan(self, goal: str) -> list[str]:
        messages = [{"role": "user", "content": goal}]
        response = self.llm.call(system=PLANNER_SYSTEM_PROMPT, messages=messages, tools=None)
        text = response["text"] or ""
        subtasks = self._parse_subtasks(text, goal)
        self.logger.log("planner_output", goal=goal, subtasks=subtasks)
        return subtasks

    @staticmethod
    def _parse_subtasks(text: str, goal: str) -> list[str]:
        result = Planner._try_parse_json(text)
        if result:
            return result
        raise RuntimeError(
            f"El LLM no devolvió JSON válido con subtareas.\n"
            f"Respuesta del modelo:\n{text[:500]}"
        )

    @staticmethod
    def _try_parse_json(text: str) -> list[str] | None:
        try:
            data = json.loads(text)
            subtasks = data.get("subtasks", [])
            if subtasks:
                return subtasks
        except (json.JSONDecodeError, AttributeError):
            pass
        start = text.find("{")
        if start == -1:
            return None
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        data = json.loads(text[start:i+1])
                        subtasks = data.get("subtasks", [])
                        if subtasks:
                            return subtasks
                    except (json.JSONDecodeError, TypeError):
                        return None
        return None

    def critique(self, goal: str, draft: str) -> str:
        messages = [{
            "role": "user",
            "content": f"Objetivo original: {goal}\n\nBorrador de respuesta:\n{draft}",
        }]
        response = self.llm.call(system=CRITIC_SYSTEM_PROMPT, messages=messages, tools=None)
        verdict = (response["text"] or "OK").strip()
        self.logger.log("critic_output", verdict=verdict)
        return verdict
