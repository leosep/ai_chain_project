import json
import os
import subprocess
import sys
import unittest
from types import SimpleNamespace as NS
from unittest import mock

import tests
from config import MAX_OUTPUT_CHARS
from core import agent as agent_module, skills_loader
from core.guardrails import validate_tool_call
from core.llm_client import LLMClient
from core.logger import TraceLogger
from core.memory import LongTermMemory, ShortTermMemory
from core.planner import Planner
from tools.registry import LOCAL_TOOLS


class SilentLogger:
    def __init__(self):
        self.events = []

    def log(self, event, **payload):
        self.events.append((event, payload))


class ScriptedLLM:
    """Devuelve respuestas predefinidas y guarda los mensajes que recibió."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.seen = []

    def call(self, system, messages, tools=None):
        self.seen.append(list(messages))
        return self.responses.pop(0)


def reply(text=None, calls=(), stop="end_turn", content=None):
    return {"text": text, "tool_calls": list(calls), "stop_reason": stop, "assistant_content": content}


def tool(name="calculator", args=None, **extra):
    return {"name": name, "input": {"expression": "2+2"} if args is None else args, "id": "t1", **extra}


class AgentTest(unittest.TestCase):
    def run_agent(self, *responses):
        with mock.patch.object(agent_module, "list_mcp_tools", return_value=[]):
            agent = agent_module.Agent(SilentLogger(), ShortTermMemory(), None)
        agent.llm = ScriptedLLM(*responses)
        return agent, agent.run("hola", "sys")

    def tool_result(self, call, stop="tool_use"):
        agent, result = self.run_agent(reply(calls=[call], stop=stop), reply("listo"))
        self.assertEqual(result, "listo")
        return agent.llm.seen[1][-1]["content"][0]

    def test_tool_success(self):
        block = self.tool_result(tool())
        self.assertIn("= 4", block["content"])
        self.assertFalse(block["is_error"])

    def test_tool_failures_go_back_to_the_model(self):
        cases = [
            (tool(args={"expression": "1", "otro": 2}), "tool_use", "TypeError"),
            (tool(args={"expression": 5}), "tool_use", "string"),
            (tool(args=[]), "tool_use", "objeto JSON"),
            (tool("inventada"), "tool_use", "desconocida"),
            (tool(args={}, input_error="JSON roto"), "tool_use", "JSON roto"),
            (tool(), "max_tokens", "cortada"),
        ]
        for call, stop, expected in cases:
            with self.subTest(expected):
                block = self.tool_result(call, stop)
                self.assertTrue(block["is_error"])
                self.assertIn(expected, block["content"])

    def test_provider_content_is_replayed_untouched(self):
        content = [object()]
        agent, _ = self.run_agent(reply(calls=[tool()], content=content), reply("ok"))
        self.assertIs(agent.llm.seen[1][1]["content"], content)

    def test_long_output_is_truncated_not_discarded(self):
        agent, result = self.run_agent(reply("x" * (MAX_OUTPUT_CHARS + 1)))
        self.assertTrue(agent.last_run_ok)
        self.assertEqual(len(result), MAX_OUTPUT_CHARS)
        self.assertIn("truncada", result)

    def test_unfinished_runs_are_flagged_and_memory_stays_paired(self):
        steps = [reply(calls=[tool()])] * agent_module.MAX_AGENT_STEPS
        for responses in (steps, [reply(stop="refusal")], [reply(None)]):
            agent, _ = self.run_agent(*responses)
            self.assertFalse(agent.last_run_ok)
            self.assertEqual([m["role"] for m in agent.short_mem.as_list()], ["user", "assistant"])


class PlannerTest(unittest.TestCase):
    def test_parse(self):
        for text, expected in [
            ('{"subtasks": ["a", " b "]}', ["a", "b"]),
            ('```json\n{"subtasks": ["usa { aquí"]}\n```', ["usa { aquí"]),
            ('{"a":1}{"subtasks": ["z"]}', ["z"]),
            ('nota {x} {"subtasks": ["q"]}', ["q"]),
            ('{"subtasks": "hola"}', None),
            ('{"subtasks": [1, null, ""]}', None),
            ("sin JSON", None), ("", None), ("{", None),
        ]:
            self.assertEqual(Planner._try_parse_json(text), expected, text)

    def planner(self, *responses):
        planner = Planner(SilentLogger())
        planner.llm = ScriptedLLM(*responses)
        return planner

    def test_retries_once(self):
        self.assertEqual(self.planner(reply("mal"), reply('{"subtasks": ["a"]}')).plan("x"), ["a"])
        with self.assertRaises(RuntimeError):
            self.planner(reply("mal"), reply(None)).plan("x")

    def test_empty_verdict_is_not_ok(self):
        self.assertIn("Sin veredicto", self.planner(reply(None)).critique("g", "d"))


class SkillsTest(unittest.TestCase):
    def test_selection_tolerates_formatting(self):
        for text, expected in [
            ("report_writing", ["report_writing"]),
            ("- `report_writing`\n2. data_analysis", ["data_analysis", "report_writing"]),
            ("report_writing, data_analysis", ["data_analysis", "report_writing"]),
            ("NINGUNA.", []), ("my_report_writing", []), (None, []),
        ]:
            with mock.patch.object(skills_loader, "LLMClient", lambda: ScriptedLLM(reply(text))):
                self.assertEqual(skills_loader.select_relevant_skills("x"), expected, text)

    def test_front_matter(self):
        meta = skills_loader._parse_front_matter('---\nname: "x"\ndescription: a: b\n---\ncuerpo')
        self.assertEqual(meta, {"name": "x", "description": "a: b", "body": "cuerpo"})


class LLMClientTest(unittest.TestCase):
    def test_invalid_tool_arguments_do_not_raise(self):
        call = NS(type="function", id="1", function=NS(name="calculator", arguments='{"expr'))
        message = NS(content=None, tool_calls=[call], refusal=None)
        parsed = LLMClient._parse_openai_response(NS(choices=[NS(message=message, finish_reason="tool_calls")]))
        self.assertIn("input_error", parsed["tool_calls"][0])


class MiscTest(unittest.TestCase):
    def test_boolean_is_not_a_number(self):
        spec = {"t": {"input_schema": {"properties": {"n": {"type": "integer"}}}}}
        self.assertFalse(validate_tool_call("t", {"n": True}, spec).ok)
        self.assertTrue(validate_tool_call("t", {"n": 1}, spec).ok)
        self.assertFalse(validate_tool_call("calculator", None, LOCAL_TOOLS).ok)

    def test_logger_accepts_anything(self):
        path = tests.TMP_DIR / "t.jsonl"
        with mock.patch("builtins.print"):
            TraceLogger("r", path).log("e", a={1}, b="\ud800")
            TraceLogger("r", tests.TMP_DIR / "no" / "existe.jsonl").log("e")
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["a"], "{1}")

    def test_long_term_memory(self):
        mem = LongTermMemory(tests.TMP_DIR / "m.sqlite3")
        mem.save("k", "1")
        mem.save("k", "2")
        self.assertEqual((mem.get("k"), mem.get("x"), len(mem.all_items())), ("2", None, 1))
        (tests.TMP_DIR / "m.sqlite3").unlink()  # en Windows falla si quedó una conexión abierta


class ConfigTest(unittest.TestCase):
    def load(self, expr, **env):
        base = {"OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": "", "AI_PROVIDER": "auto", "PYTHONIOENCODING": "utf-8"}
        return subprocess.run([sys.executable, "-c", f"import config; print({expr})"], cwd=tests.PROJECT_DIR,
                              env={**os.environ, **base, **env}, capture_output=True, text=True, encoding="utf-8")

    def test_anthropic_works_without_openai_key(self):
        result = self.load("config.AI_PROVIDER, config.MODEL_NAME", ANTHROPIC_API_KEY="k")
        self.assertEqual(result.stdout.strip(), "anthropic claude-sonnet-5-5", result.stderr)

    def test_invalid_values_are_explained(self):
        for name, value in [("MAX_AGENT_STEPS", "abc"), ("RAG_TOP_K", "0"), ("BANNED_WORDS", "[x"),
                            ("TEMPERATURE", "nan")]:
            result = self.load("1", OPENAI_API_KEY="k", **{name: value})
            self.assertIn(f"RuntimeError: {name}", result.stderr)

    def test_banned_words_formats(self):
        for raw, expected in [("a, b,", "['a', 'b']"), ('["a", ""]', "['a']"), ("", "[]")]:
            self.assertEqual(self.load("config.BANNED_WORDS", OPENAI_API_KEY="k", BANNED_WORDS=raw).stdout.strip(), expected)


if __name__ == "__main__":
    unittest.main()
