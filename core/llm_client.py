import json
import re

from config import (
    AI_PROVIDER, ANTHROPIC_API_KEY, MAX_TOKENS, MODEL_NAME, OPENAI_API_KEY, TEMPERATURE,
)

# Los modelos de razonamiento de OpenAI (o1, o3, gpt-5...) rechazan `temperature`
# y exigen `max_completion_tokens` en lugar de `max_tokens`.
_OPENAI_REASONING_MODEL = re.compile(r"^(o\d|gpt-[5-9])")


class LLMClient:
    def __init__(self):
        if AI_PROVIDER == "anthropic":
            import anthropic
            self.client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
            self._provider = "anthropic"
        else:
            from openai import OpenAI
            self.client = OpenAI(api_key=OPENAI_API_KEY)
            self._provider = "openai"

    def call(self, system: str, messages: list, tools: list | None = None):
        """Devuelve {text, tool_calls, stop_reason, assistant_content}.

        - Cada tool_call trae {name, input, id}; si el modelo mandó argumentos
          que no son JSON válido, trae además `input_error`.
        - `assistant_content` es el turno tal como hay que reenviarlo en la
          siguiente llamada (None si se puede reconstruir con text + tool_calls).
        """
        if self._provider == "anthropic":
            return self._call_anthropic(system, messages, tools)
        return self._call_openai(system, messages, tools)

    # ------------------------------------------------------------------ #
    # Anthropic
    # ------------------------------------------------------------------ #
    def _call_anthropic(self, system: str, messages: list, tools: list | None):
        # Sin `temperature`: los modelos Claude actuales responden 400 si se envía.
        kwargs = dict(
            model=MODEL_NAME,
            max_tokens=MAX_TOKENS,
            system=system,
            messages=messages,
        )
        if tools:
            kwargs["tools"] = tools

        response = self.client.messages.create(**kwargs)

        text_parts = []
        tool_calls = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append({"name": block.name, "input": block.input, "id": block.id})

        return {
            "text": "\n".join(text_parts) if text_parts else None,
            "tool_calls": tool_calls,
            "stop_reason": response.stop_reason,
            # Incluye los bloques `thinking`, que la API exige devolver intactos.
            "assistant_content": response.content,
        }

    # ------------------------------------------------------------------ #
    # OpenAI
    # ------------------------------------------------------------------ #
    def _call_openai(self, system: str, messages: list, tools: list | None):
        openai_tools = None
        if tools:
            openai_tools = [
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t["description"],
                        "parameters": t["input_schema"],
                    },
                }
                for t in tools
            ]

        openai_messages = self._convert_to_openai(system, messages)

        kwargs = dict(
            model=MODEL_NAME,
            messages=openai_messages,
        )
        if _OPENAI_REASONING_MODEL.match(MODEL_NAME):
            kwargs["max_completion_tokens"] = MAX_TOKENS
        else:
            kwargs["max_tokens"] = MAX_TOKENS
            kwargs["temperature"] = TEMPERATURE
        if openai_tools:
            kwargs["tools"] = openai_tools

        response = self.client.chat.completions.create(**kwargs)
        return self._parse_openai_response(response)

    @staticmethod
    def _convert_to_openai(system: str, messages: list) -> list:
        result = [{"role": "system", "content": system}]
        for msg in messages:
            role = msg["role"]
            content = msg.get("content")

            if role == "user":
                if isinstance(content, str):
                    result.append({"role": "user", "content": content})
                elif isinstance(content, list):
                    for block in content:
                        if block.get("type") == "text":
                            result.append({"role": "user", "content": block["text"]})
                        elif block.get("type") == "tool_result":
                            result.append({
                                "role": "tool",
                                "tool_call_id": block["tool_use_id"],
                                "content": block["content"],
                            })

            elif role == "assistant":
                if isinstance(content, str):
                    result.append({"role": "assistant", "content": content})
                elif isinstance(content, list):
                    text_parts = []
                    tool_calls = []
                    for block in content:
                        if block.get("type") == "text":
                            text_parts.append(block["text"])
                        elif block.get("type") == "tool_use":
                            tool_calls.append({
                                "id": block["id"],
                                "type": "function",
                                "function": {
                                    "name": block["name"],
                                    "arguments": json.dumps(block["input"]),
                                },
                            })
                    msg = {"role": "assistant", "content": "\n".join(text_parts) or None}
                    if tool_calls:
                        msg["tool_calls"] = tool_calls
                    result.append(msg)
        return result

    @staticmethod
    def _parse_openai_response(response):
        if not response.choices:
            raise RuntimeError("OpenAI devolvió una respuesta sin contenido.")
        choice = response.choices[0]
        text = choice.message.content
        tool_calls = []
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                if tc.type != "function":
                    continue
                call = {"name": tc.function.name, "input": {}, "id": tc.id}
                try:
                    call["input"] = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError as e:
                    call["input_error"] = f"los argumentos no son JSON válido ({e})"
                tool_calls.append(call)
        stop_reason_map = {
            "stop": "end_turn",
            "tool_calls": "tool_use",
            "length": "max_tokens",
            "content_filter": "refusal",
        }
        stop_reason = stop_reason_map.get(choice.finish_reason, choice.finish_reason)
        if getattr(choice.message, "refusal", None):
            stop_reason = "refusal"
        return {
            "text": text,
            "tool_calls": tool_calls,
            "stop_reason": stop_reason,
            "assistant_content": None,
        }
