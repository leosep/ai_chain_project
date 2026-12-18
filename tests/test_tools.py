import tempfile
import unittest
from pathlib import Path
from unittest import mock

import tests  # noqa: F401  (prepara el entorno antes de importar config)
import numpy as np

from mcp_stack import client as mcp_client
from rag import vector_store
from tools import file_tool, web_search as ws
from tools.calculator import calculator


class CalculatorTest(unittest.TestCase):
    def test_valid(self):
        for expr, expected in [("2+2", "4"), ("+5", "5"), ("7//2", "3"), ("-2**2", "-4"),
                               (" 10*(3+2)", "50"), ("2**0.5", "1.4142135623730951")]:
            self.assertTrue(calculator(expr).endswith(f"= {expected}"), calculator(expr))

    def test_invalid_returns_error(self):
        for expr in ["'a'*5", "True+1", "1/0", "9**9**9", "(-8)**0.5", "1e308*10", "__import__('os')",
                     "", "1+" * 400 + "1", "(" * 300 + "1" + ")" * 300, "~5", None]:
            self.assertTrue(calculator(expr).startswith("Error"), expr)


class FileToolTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name) / "outputs"
        self.dir.mkdir()
        patcher = mock.patch.object(file_tool, "OUTPUT_DIR", self.dir)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_names_stay_inside_folder(self):
        for name, expected in [("a.md", "a.md"), ("../../x.md", "x.md"), (r"..\..\y.md", "y.md"),
                               ("C:\\z.md", "z.md"), ("que?.md", "que_.md"), ("CON", "_CON"),
                               ("n" * 400 + ".md", "n" * 147 + ".md")]:
            self.assertIn("Archivo guardado en:", file_tool.save_report(name, "ñ 🚀"), name)
            self.assertEqual((self.dir / expected).read_text(encoding="utf-8"), "ñ 🚀")
        self.assertEqual([p.name for p in self.dir.parent.iterdir()], ["outputs"])

    def test_invalid_names(self):
        for name in ["", "..", ".", "carpeta/", "   "]:
            self.assertTrue(file_tool.save_report(name, "x").startswith("Error"), name)


class FakeDDGS:
    outcomes: list = []
    calls = 0

    def text(self, query, max_results):
        FakeDDGS.calls += 1
        outcome = FakeDDGS.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class WebSearchTest(unittest.TestCase):
    HIT = [{"title": "T", "href": "http://x", "body": "B"}]

    def setUp(self):
        ws._CACHE.clear()
        ws._rate_limited_until = float("-inf")
        FakeDDGS.calls = 0
        for target, name, value in [(ws, "DDGS", FakeDDGS), (ws.time, "sleep", lambda s: None)]:
            patcher = mock.patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_cache_survives_rate_limit(self):
        FakeDDGS.outcomes = [self.HIT, Exception("202 Ratelimit")]
        first = ws.web_search("Sol")
        self.assertIn("http://x", first)
        self.assertIn("límite de tasa", ws.web_search("otra"))
        self.assertIn("límite de tasa", ws.web_search("tercera"))
        self.assertEqual(ws.web_search(" sol "), first)
        self.assertEqual(FakeDDGS.calls, 2)

    def test_retries_then_succeeds_or_fails(self):
        FakeDDGS.outcomes = [Exception("red"), self.HIT]
        self.assertIn("http://x", ws.web_search("a"))
        FakeDDGS.outcomes = [Exception("red")] * 3
        self.assertTrue(ws.web_search("b").startswith("Error"))

    def test_empty(self):
        self.assertTrue(ws.web_search("  ").startswith("Error"))
        FakeDDGS.outcomes = [Exception("No results found.")]
        self.assertIn("No se encontraron", ws.web_search("nada"))
        self.assertEqual(FakeDDGS.calls, 1)


class FakeIndex:
    def __init__(self, scores):
        self.scores = scores

    def search(self, query):
        return [(f"fragmento{s}", "doc.txt", s) for s in self.scores]


class RagTest(unittest.TestCase):
    def test_threshold_applies_to_each_chunk(self):
        with mock.patch.object(vector_store, "_INDEX", FakeIndex([0.8, 0.1])):
            result = vector_store.rag_search("q")
        self.assertIn("fragmento0.8", result)
        self.assertNotIn("fragmento0.1", result)
        with mock.patch.object(vector_store, "_INDEX", FakeIndex([0.1])):
            self.assertIn("No se encontró", vector_store.rag_search("q"))

    def test_without_openai_key(self):
        with mock.patch.object(vector_store, "OPENAI_API_KEY", ""):
            self.assertIn("OPENAI_API_KEY", vector_store.rag_search("q"))

    def test_index_ranks_by_similarity(self):
        vectors = {"sol": [1.0, 0.0], "viento": [0.0, 1.0], "q": [0.9, 0.1]}
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.txt").write_text("viento\n \nsol\n", encoding="utf-8")
            with mock.patch.object(vector_store.EmbeddingIndex, "_embed",
                                   lambda self, texts: np.array([vectors[t] for t in texts])):
                results = vector_store.EmbeddingIndex(Path(tmp)).search("q", top_k=1)
        self.assertEqual([r[0] for r in results], ["sol"])

    def test_long_paragraph_is_split_without_losing_words(self):
        text = "palabra " * 1000
        chunks = vector_store._split_chunks(text)
        self.assertTrue(all(0 < len(c) <= vector_store._MAX_CHUNK_CHARS for c in chunks))
        self.assertEqual(" ".join(chunks).split(), text.split())
        self.assertEqual("".join(vector_store._split_chunks("x" * 4500)), "x" * 4500)


class McpTest(unittest.TestCase):
    """Usa el servidor MCP real del proyecto."""

    def test_list_and_call(self):
        names = [t["name"] for t in mcp_client.list_mcp_tools()]
        self.assertEqual(sorted(names), ["mcp_get_system_info", "mcp_word_count"])
        self.assertIn("2 palabras y 9 caracteres", mcp_client.call_mcp_tool("mcp_word_count", {"text": "ñandú año"}))

    def test_tool_error_raises(self):
        with self.assertRaises(RuntimeError):
            mcp_client.call_mcp_tool("mcp_word_count", {})

    def test_server_down_degrades(self):
        with mock.patch.object(mcp_client, "_TOOLS_CACHE", None), \
             mock.patch.object(mcp_client, "SERVER_SCRIPT", Path("no_existe.py")):
            self.assertEqual(mcp_client.list_mcp_tools(), [])

    def test_hung_server_times_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp, "colgado.py")
            script.write_text("import sys; sys.stdin.read()", encoding="utf-8")
            with mock.patch.object(mcp_client, "_TOOLS_CACHE", None), \
                 mock.patch.object(mcp_client, "MCP_TIMEOUT", 1.0), \
                 mock.patch.object(mcp_client, "SERVER_SCRIPT", script):
                self.assertEqual(mcp_client.list_mcp_tools(), [])


if __name__ == "__main__":
    unittest.main()
