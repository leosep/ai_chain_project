"""
core/agent.py
===============
ESLABÓN: El Agente (el "loop" que amarra todo lo demás).

Este es el corazón conceptual del proyecto. Un agente, en el sentido
moderno del término, NO es más que este bucle:

    while no_termine and pasos < limite:
        1) le muestro al modelo: objetivo + historial + tools disponibles
        2) el modelo responde: o bien texto final, o bien "quiero usar
           la tool X con estos argumentos"
        3) si pidió una tool: la ejecuto (validando con guardrails),
           agrego el resultado al historial, y vuelvo al paso 1
        4) si dio texto final: termino y devuelvo ese texto

Lo interesante de este proyecto es que las "tools" que ve el agente
pueden venir de TRES orígenes distintos, y desde el punto de vista del
loop se ven todas igual:
  - tools locales (tools/registry.py)
  - tools remotas vía MCP (mcp_stack/client.py)
  - contexto inyectado por una Skill (skills/*/SKILL.md) que se agrega
    al system prompt, no como tool, sino como instrucciones.
"""

from config import MAX_AGENT_STEPS, MAX_OUTPUT_CHARS
from core.guardrails import validate_input, validate_output, validate_tool_call
from core.llm_client import LLMClient
from tools.registry import LOCAL_TOOLS, get_anthropic_tool_schemas
from mcp_stack.client import list_mcp_tools, call_mcp_tool

TRUNCATED_NOTICE = "\n\n[Respuesta truncada por exceder el largo máximo]"


class Agent:
    def __init__(self, logger, memory_short, memory_long, role_name="worker"):
        self.llm = LLMClient()
        self.logger = logger
        self.short_mem = memory_short
        self.long_mem = memory_long
        self.role_name = role_name
        # False si la última llamada a run() no llegó a una respuesta válida.
        self.last_run_ok = False

        # Unimos tools locales + tools MCP en un solo "known_tools" para
        # los guardrails, y en un solo listado de schemas para el LLM.
        self.mcp_tool_specs = {
            # Dos tools con el mismo nombre harían fallar la API: gana la local.
            t["name"]: t for t in list_mcp_tools() if t["name"] not in LOCAL_TOOLS
        }
        self.known_tools = {**LOCAL_TOOLS, **self.mcp_tool_specs}
        self.tool_schemas = get_anthropic_tool_schemas(LOCAL_TOOLS) + [
            {"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]}
            for t in self.mcp_tool_specs.values()
        ]

    def _dispatch_tool(self, name: str, arguments: dict) -> str:
        spec = self.known_tools[name]
        if "fn" in spec:
            return spec["fn"](**arguments)
        return call_mcp_tool(name, arguments)

    def _execute_tool_call(self, call: dict, truncated: bool) -> tuple[str, bool]:
        """Ejecuta una tool y devuelve (resultado, es_error).

        Nunca lanza: un fallo se le devuelve al modelo como resultado para que
        pueda corregir los argumentos o seguir por otro camino.
        """
        if truncated:
            return ("Error: la llamada quedó cortada por el límite de tokens y no se ejecutó. "
                    "Repítela con argumentos más cortos."), True
        if call.get("input_error"):
            return f"Error: {call['input_error']}. Corrige los argumentos.", True
        guard = validate_tool_call(call["name"], call["input"], self.known_tools)
        if not guard.ok:
            return f"[Bloqueado por guardrail] {guard.reason}", True
        try:
            return str(self._dispatch_tool(call["name"], call["input"])), False
        except Exception as e:
            return f"Error ejecutando '{call['name']}': {type(e).__name__}: {e}", True

    def _finish(self, final_text: str, ok: bool) -> str:
        """Cierra el turno dejando siempre una respuesta en la memoria."""
        self.last_run_ok = ok
        self.short_mem.add("assistant", final_text)
        self.logger.log("agent_end", role=self.role_name, ok=ok, final_text=final_text)
        return final_text

    def run(self, user_text: str, system_prompt: str) -> str:
        self.last_run_ok = False
        guard_in = validate_input(user_text)
        self.logger.log("guardrail_input", ok=guard_in.ok, reason=guard_in.reason)
        if not guard_in.ok:
            return f"[Bloqueado por guardrail de entrada] {guard_in.reason}"

        self.short_mem.add("user", user_text)
        messages = self.short_mem.as_list()

        self.logger.log("agent_start", role=self.role_name, user_text=user_text)

        for step in range(MAX_AGENT_STEPS):
            response = self.llm.call(system=system_prompt, messages=messages, tools=self.tool_schemas)
            stop_reason = response["stop_reason"]
            self.logger.log("llm_response", step=step, stop_reason=stop_reason,
                             has_text=bool(response["text"]), n_tool_calls=len(response["tool_calls"]))

            if stop_reason == "refusal":
                return self._finish("[El modelo rechazó responder a esta solicitud]", ok=False)

            if response["tool_calls"]:
                # 1) Guardamos el turno del assistant con los tool_use
                messages.append({"role": "assistant", "content": self._assistant_content(response)})

                # 2) Ejecutamos cada tool solicitada, validando con guardrails antes
                tool_result_blocks = []
                for call in response["tool_calls"]:
                    result_text, is_error = self._execute_tool_call(call, truncated=stop_reason == "max_tokens")
                    self.logger.log("tool_call", name=call["name"], input=call["input"],
                                     is_error=is_error, result=result_text)
                    tool_result_blocks.append({
                        "type": "tool_result",
                        "tool_use_id": call["id"],
                        "content": result_text,
                        "is_error": is_error,
                    })
                messages.append({"role": "user", "content": tool_result_blocks})
                continue  # volvemos a llamar al LLM con los resultados ya incorporados

            # No pidió tools -> es la respuesta final de este agente
            final_text = (response["text"] or "").strip()
            if final_text and stop_reason == "max_tokens":
                final_text += TRUNCATED_NOTICE
            if len(final_text) > MAX_OUTPUT_CHARS:
                # Recortar es más útil que descartar toda la respuesta.
                final_text = final_text[:MAX_OUTPUT_CHARS - len(TRUNCATED_NOTICE)] + TRUNCATED_NOTICE
            guard_out = validate_output(final_text)
            self.logger.log("guardrail_output", ok=guard_out.ok, reason=guard_out.reason)
            if not guard_out.ok:
                final_text = f"[Salida bloqueada por guardrail: {guard_out.reason}]"
            return self._finish(final_text, ok=guard_out.ok)

        self.logger.log("agent_max_steps_reached", role=self.role_name)
        return self._finish("[El agente alcanzó el máximo de pasos sin llegar a una respuesta final]", ok=False)

    @staticmethod
    def _assistant_content(response: dict) -> list:
        if response.get("assistant_content"):
            return response["assistant_content"]
        content = []
        if response["text"]:
            content.append({"type": "text", "text": response["text"]})
        for call in response["tool_calls"]:
            content.append({
                "type": "tool_use",
                "id": call["id"],
                "name": call["name"],
                "input": call["input"],
            })
        return content
