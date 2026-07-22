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

from config import MAX_AGENT_STEPS
from core.guardrails import validate_input, validate_output, validate_tool_call
from core.llm_client import LLMClient
from tools.registry import LOCAL_TOOLS, get_anthropic_tool_schemas
from mcp_stack.client import list_mcp_tools, call_mcp_tool


class Agent:
    def __init__(self, logger, memory_short, memory_long, role_name="worker"):
        self.llm = LLMClient()
        self.logger = logger
        self.short_mem = memory_short
        self.long_mem = memory_long
        self.role_name = role_name

        # Unimos tools locales + tools MCP en un solo "known_tools" para
        # los guardrails, y en un solo listado de schemas para el LLM.
        self.mcp_tool_specs = {t["name"]: t for t in list_mcp_tools()}
        self.known_tools = {**LOCAL_TOOLS, **self.mcp_tool_specs}
        self.tool_schemas = get_anthropic_tool_schemas(LOCAL_TOOLS) + [
            {"name": t["name"], "description": t["description"], "input_schema": t["input_schema"]}
            for t in self.mcp_tool_specs.values()
        ]

    def _dispatch_tool(self, name: str, arguments: dict) -> str:
        spec = self.known_tools.get(name)
        if spec and "fn" in spec:
            return spec["fn"](**arguments)
        if spec and "_real_mcp_name" in spec:
            return call_mcp_tool(name, arguments)
        return f"Error: tool '{name}' no reconocida."

    def run(self, user_text: str, system_prompt: str) -> str:
        guard_in = validate_input(user_text)
        self.logger.log("guardrail_input", ok=guard_in.ok, reason=guard_in.reason)
        if not guard_in.ok:
            return f"[Bloqueado por guardrail de entrada] {guard_in.reason}"

        self.short_mem.add("user", user_text)
        messages = self.short_mem.as_list()

        self.logger.log("agent_start", role=self.role_name, user_text=user_text)

        for step in range(MAX_AGENT_STEPS):
            response = self.llm.call(system=system_prompt, messages=messages, tools=self.tool_schemas)
            self.logger.log("llm_response", step=step, stop_reason=response["stop_reason"],
                             has_text=bool(response["text"]), n_tool_calls=len(response["tool_calls"]))

            if response["tool_calls"]:
                # 1) Guardamos el turno del assistant con los tool_use (formato Anthropic real)
                assistant_content = []
                if response["text"]:
                    assistant_content.append({"type": "text", "text": response["text"]})
                for call in response["tool_calls"]:
                    assistant_content.append({
                        "type": "tool_use",
                        "id": call["id"],
                        "name": call["name"],
                        "input": call["input"],
                    })
                messages.append({"role": "assistant", "content": assistant_content})

                # 2) Ejecutamos cada tool solicitada, validando con guardrails antes
                tool_result_blocks = []
                for call in response["tool_calls"]:
                    guard = validate_tool_call(call["name"], call["input"], self.known_tools)
                    if not guard.ok:
                        result_text = f"[Bloqueado por guardrail] {guard.reason}"
                    else:
                        result_text = self._dispatch_tool(call["name"], call["input"])
                    self.logger.log("tool_call", name=call["name"], input=call["input"], result=result_text)
                    tool_result_blocks.append({
                        "type": "tool_result",
                        "tool_use_id": call["id"],
                        "content": result_text,
                    })
                messages.append({"role": "user", "content": tool_result_blocks})
                continue  # volvemos a llamar al LLM con los resultados ya incorporados

            # No pidió tools -> es la respuesta final de este agente
            final_text = response["text"] or ""
            guard_out = validate_output(final_text)
            self.logger.log("guardrail_output", ok=guard_out.ok, reason=guard_out.reason)
            if not guard_out.ok:
                final_text = f"[Salida bloqueada por guardrail: {guard_out.reason}]"

            self.short_mem.add("assistant", final_text)
            self.logger.log("agent_end", role=self.role_name, final_text=final_text)
            return final_text

        self.logger.log("agent_max_steps_reached", role=self.role_name)
        return "[El agente alcanzó el máximo de pasos sin llegar a una respuesta final]"
