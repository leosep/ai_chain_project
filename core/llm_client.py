import json
from config import AI_PROVIDER, MODEL_NAME, MAX_TOKENS, TEMPERATURE


class LLMClient:
    def __init__(self):
        if AI_PROVIDER == "anthropic":
            import anthropic
            self.client = anthropic.Anthropic()
            self._provider = "anthropic"
        else:
            from openai import OpenAI
            self.client = OpenAI()
            self._provider = "openai"

    def call(self, system: str, messages: list, tools: list | None = None):
        if self._provider == "anthropic":
            return self._call_anthropic(system, messages, tools)
        return self._call_openai(system, messages, tools)

    # ------------------------------------------------------------------ #
    # Anthropic
    # ------------------------------------------------------------------ #
    def _call_anthropic(self, system: str, messages: list, tools: list | None):
        kwargs = dict(
            model=MODEL_NAME,
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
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
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            messages=openai_messages,
        )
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
        choice = response.choices[0]
        text = choice.message.content
        tool_calls = []
        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                tool_calls.append({
                    "name": tc.function.name,
                    "input": json.loads(tc.function.arguments),
                    "id": tc.id,
                })
        stop_reason_map = {
            "stop": "end_turn",
            "tool_calls": "tool_use",
            "length": "max_tokens",
        }
        return {
            "text": text,
            "tool_calls": tool_calls,
            "stop_reason": stop_reason_map.get(choice.finish_reason, choice.finish_reason),
        }
