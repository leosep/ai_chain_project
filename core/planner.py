import json

from core.llm_client import LLMClient

MAX_PLAN_ATTEMPTS = 2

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
        text = ""
        for _ in range(MAX_PLAN_ATTEMPTS):
            response = self.llm.call(system=PLANNER_SYSTEM_PROMPT, messages=messages, tools=None)
            text = response["text"] or ""
            subtasks = self._try_parse_json(text)
            if subtasks:
                self.logger.log("planner_output", goal=goal, subtasks=subtasks)
                return subtasks
            self.logger.log("planner_invalid_output", text=text[:500], stop_reason=response["stop_reason"])
        raise RuntimeError(
            f"El LLM no devolvió JSON válido con subtareas tras {MAX_PLAN_ATTEMPTS} intentos.\n"
            f"Respuesta del modelo:\n{text[:500]}"
        )

    @staticmethod
    def _try_parse_json(text: str) -> list[str] | None:
        """Busca en el texto el primer objeto JSON con subtareas válidas.

        Tolera texto alrededor, bloques ```json y otros objetos previos.
        """
        decoder = json.JSONDecoder()
        start = text.find("{")
        while start != -1:
            try:
                data, _ = decoder.raw_decode(text, start)
            except (json.JSONDecodeError, RecursionError):
                data = None
            raw = data.get("subtasks") if isinstance(data, dict) else None
            if isinstance(raw, list):
                subtasks = [t.strip() for t in raw if isinstance(t, str) and t.strip()]
                if subtasks:
                    return subtasks
            start = text.find("{", start + 1)
        return None

    def critique(self, goal: str, draft: str) -> str:
        messages = [{
            "role": "user",
            "content": f"Objetivo original: {goal}\n\nBorrador de respuesta:\n{draft}",
        }]
        response = self.llm.call(system=CRITIC_SYSTEM_PROMPT, messages=messages, tools=None)
        verdict = (response["text"] or "").strip() or "Sin veredicto: el CRITIC no devolvió respuesta."
        self.logger.log("critic_output", verdict=verdict)
        return verdict
