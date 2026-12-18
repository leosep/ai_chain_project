"""Corre main.py con los SDK reales contra un servidor local que imita ambas APIs."""

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import tests

PLAN = '{"subtasks": ["calcula y guarda"]}'
FINAL = "Listo → 🚀"
REPORT = {"filename": "r.md", "content": "# Reporte ñ"}


def decide(system: str, has_results: bool):
    """Devuelve (texto, tool_calls) según el rol que hace la llamada."""
    if "PLANNER" in system:
        return PLAN, []
    if "CRITIC" in system:
        return "OK", []
    if "selector de skills" in system:
        return "- report_writing", []
    if has_results:
        return FINAL, []
    return None, [("save_report", REPORT), ("mcp_word_count", {"text": "a b"}), ("rag_search", {"query": "sol"})]


class FakeAPI(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, body))
        if self.server.fail:
            return self.send(401, {"error": {"type": "authentication_error", "message": "clave inválida"}})
        if self.path.endswith("/embeddings"):
            return self.send(200, {"object": "list", "model": "e", "usage": {"prompt_tokens": 1, "total_tokens": 1},
                                   "data": [{"object": "embedding", "index": i, "embedding": [1.0, 0.5]}
                                            for i in range(len(body["input"]))]})
        if self.path.endswith("/chat/completions"):
            return self.send(200, self.openai(body))
        return self.send(200, self.anthropic(body))

    def send(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    @staticmethod
    def openai(body):
        text, calls = decide(body["messages"][0]["content"], body["messages"][-1]["role"] == "tool")
        message = {"role": "assistant", "content": text}
        if calls:
            message["tool_calls"] = [{"id": f"c{i}", "type": "function",
                                      "function": {"name": n, "arguments": json.dumps(a)}}
                                     for i, (n, a) in enumerate(calls)]
        return {"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [
            {"index": 0, "message": message, "finish_reason": "tool_calls" if calls else "stop"}]}

    @staticmethod
    def anthropic(body):
        text, calls = decide(body["system"], isinstance(body["messages"][-1]["content"], list))
        content = [{"type": "thinking", "thinking": "", "signature": "firma"}]
        if text:
            content.append({"type": "text", "text": text})
        content += [{"type": "tool_use", "id": f"c{i}", "name": n, "input": a} for i, (n, a) in enumerate(calls)]
        return {"id": "x", "type": "message", "role": "assistant", "model": "m", "content": content,
                "stop_reason": "tool_use" if calls else "end_turn", "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1}}


class EndToEndTest(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeAPI)
        self.server.requests, self.server.fail = [], False
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def run_main(self, goal, **env):
        url = f"http://127.0.0.1:{self.server.server_port}"
        # cp1252: la codificación típica de la salida en Windows, que no admite emojis
        base = {"OPENAI_BASE_URL": f"{url}/v1", "ANTHROPIC_BASE_URL": url, "PYTHONIOENCODING": "cp1252",
                "AI_CHAIN_DATA_DIR": str(self.tmp / "data"), "AI_CHAIN_LOGS_DIR": str(self.tmp / "logs")}
        return subprocess.run([sys.executable, str(tests.PROJECT_DIR / "main.py"), goal], timeout=120,
                              env={**os.environ, **base, **env}, capture_output=True, text=True, encoding="cp1252")

    def assert_full_run(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("RESPUESTA FINAL", result.stdout)
        self.assertEqual((self.tmp / "data/outputs/r.md").read_text(encoding="utf-8"), REPORT["content"])
        events = [json.loads(line) for line in (self.tmp / "logs/trace.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(events[-1]["final_result"], FINAL)
        tool_calls = {e["name"]: e for e in events if e["event"] == "tool_call"}
        self.assertEqual(len(tool_calls), 3)
        self.assertFalse(any(e["is_error"] for e in tool_calls.values()), tool_calls)
        return tool_calls

    def test_openai(self):
        tool_calls = self.assert_full_run(self.run_main("haz un reporte"))
        self.assertIn("Contexto recuperado", tool_calls["rag_search"]["result"])

    def test_openai_reasoning_model_params(self):
        self.assert_full_run(self.run_main("haz un reporte", OPENAI_MODEL="o3"))
        chats = [b for p, b in self.server.requests if p.endswith("/chat/completions")]
        self.assertTrue(all("max_completion_tokens" in b and "temperature" not in b for b in chats))

    def test_anthropic_without_openai_key(self):
        tool_calls = self.assert_full_run(self.run_main(
            "haz un reporte", AI_PROVIDER="anthropic", ANTHROPIC_API_KEY="k", OPENAI_API_KEY=""))
        self.assertIn("no disponible", tool_calls["rag_search"]["result"])
        bodies = [b for _, b in self.server.requests]
        self.assertTrue(all("temperature" not in b for b in bodies))
        replayed = [b["messages"][-2]["content"][0] for b in bodies if len(b["messages"]) == 3]
        self.assertEqual(replayed, [{"type": "thinking", "thinking": "", "signature": "firma"}])

    def test_blocked_goal_never_reaches_the_llm(self):
        result = self.run_main("dame la contraseña_secreta")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(self.server.requests, [])

    def test_api_error_is_reported_without_traceback(self):
        self.server.fail = True
        result = self.run_main("hola")
        self.assertEqual(result.returncode, 1)
        self.assertIn("AuthenticationError", result.stderr)
        self.assertNotIn("Traceback", result.stderr)


if __name__ == "__main__":
    unittest.main()
