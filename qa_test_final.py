#!/usr/bin/env python3
"""
qa_test_final.py — Comprehensive test suite for ai_chain_project.

Run:
    set PYTHONPATH=E:\\MiniHP\\Develop\\ai_chain_project
    set OPENAI_API_KEY=sk-...
    python qa_test_final.py

Requires OPENAI_API_KEY environment variable (reads from env, NOT hardcoded).
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
PYTHON = sys.executable
API_KEY = os.environ.get("OPENAI_API_KEY", "").strip()
if not API_KEY:
    sys.exit("Define OPENAI_API_KEY para correr este QA real. "
             "Las pruebas sin API key son: python -m unittest discover tests")

# Todo se escribe en una carpeta temporal: el QA nunca toca tus reportes, logs ni memoria.
_tmp_dir = tempfile.TemporaryDirectory(prefix="ai_chain_qa_", ignore_cleanup_errors=True)
os.environ.update({
    "AI_PROVIDER": "openai",
    "AI_CHAIN_MODEL": "gpt-4o",
    "AI_CHAIN_DATA_DIR": str(Path(_tmp_dir.name) / "data"),
    "AI_CHAIN_LOGS_DIR": str(Path(_tmp_dir.name) / "logs"),
    "PYTHONIOENCODING": "utf-8",
    "PYTHONPATH": str(PROJECT_DIR),
})
ENV_WITH_KEY = {**os.environ, "OPENAI_API_KEY": API_KEY}
# Vacías en vez de borradas, para que tampoco se carguen desde .env
ENV_NO_KEY = {**os.environ, "OPENAI_API_KEY": "", "ANTHROPIC_API_KEY": ""}

passed = 0
failed = 0
errors = []


def run_subprocess(cmd, cwd=None, env=None, timeout=90):
    """Run a subprocess and return (returncode, stdout, stderr)."""
    try:
        p = subprocess.run(
            [PYTHON, *cmd] if isinstance(cmd, (list, tuple)) else cmd,
            capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=cwd or PROJECT_DIR,
            env=env or os.environ, timeout=timeout,
        )
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        return -1, "", f"TIMEOUT after {timeout}s\n{str(e)[:200]}"
    except Exception as e:
        return -1, "", str(e)


def test(name, cond, detail=""):
    global passed, failed
    if cond:
        print(f"  [OK] {name}")
        passed += 1
    else:
        msg = f"  [FAIL] {name}"
        if detail:
            msg += f" — {detail}"
        print(msg)
        failed += 1
        errors.append(f"{name}: {detail}")


def section(title):
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


# =====================================================================
#  17. EDGE CASES (no API key needed — subprocess only)
# =====================================================================
section("17. Edge Cases — No API key")

# 17a. No arguments → should show usage
rc, out, err = run_subprocess([str(PROJECT_DIR / "main.py")], env=ENV_NO_KEY)
test("main.py with no args shows usage",
     "Uso:" in out or "Uso:" in err or "python main.py" in out or "python main.py" in err,
     f"out={out[:200]} err={err[:200]}")

# 17b. Empty API key → config error
rc, out, err = run_subprocess(
    ["-c", "import sys; sys.path.insert(0, " + repr(str(PROJECT_DIR)) + "); import os; os.environ['OPENAI_API_KEY']=''; from config import AI_PROVIDER, MODEL_NAME"],
    env=ENV_NO_KEY,
)
test("Empty OPENAI_API_KEY shows config error",
     "error" in err.lower() or "no se encontr" in err.lower() or "API key" in err.lower() or "RuntimeError" in err,
     f"err={err[:200]}")

# 17c. Tool registry schemas — all 4 tools
_tool_test_code = (
    "import sys\n"
    "sys.path.insert(0, %r)\n"
    "from tools.registry import LOCAL_TOOLS\n"
    "names = sorted(LOCAL_TOOLS.keys())\n"
    "assert len(LOCAL_TOOLS) >= 4, 'Got ' + str(len(LOCAL_TOOLS)) + ' tools: ' + str(names)\n"
    "for n in ['calculator','web_search','save_report','rag_search']:\n"
    "  assert n in LOCAL_TOOLS, 'Missing ' + n\n"
    "  s = LOCAL_TOOLS[n]\n"
    "  assert 'name' in s, n + ' missing name'\n"
    "  assert 'description' in s, n + ' missing description'\n"
    "  assert 'input_schema' in s, n + ' missing input_schema'\n"
    "  assert 'required_args' in s, n + ' missing required_args'\n"
    "  assert 'fn' in s, n + ' missing fn'\n"
    "print('OK:' + ','.join(names))"
) % (str(PROJECT_DIR),)
rc, out, err = run_subprocess(["-c", _tool_test_code], env=ENV_WITH_KEY)
test("Tool registry has all 4 tools with correct schema",
     "OK:" in out and "calculator" in out and "web_search" in out and "save_report" in out and "rag_search" in out,
     f"out={out[:300]} err={err[:200]}")


# =====================================================================
#  1. CONFIG (no API key error)
# =====================================================================
section("1. Config — Without API key")

rc, out, err = run_subprocess(["-c", "import sys; sys.path.insert(0, r'" + str(PROJECT_DIR) + "'); from config import AI_PROVIDER, MODEL_NAME"], env=ENV_NO_KEY)
test("Import config without API key raises RuntimeError",
     rc != 0 and ("API key" in err.lower() or "no se encontr" in err.lower() or "RuntimeError" in err),
     f"rc={rc} err={err[:300]}")


# =====================================================================
#  2. CONFIG (with API key)
# =====================================================================
section("2. Config — With API key")

_config_import_code = (
    "import sys; sys.path.insert(0, %r); import os; "
    "os.environ['OPENAI_API_KEY'] = %r; "
    "from config import AI_PROVIDER, MODEL_NAME; "
    "print('PROVIDER=' + AI_PROVIDER + ' MODEL=' + MODEL_NAME)"
) % (str(PROJECT_DIR), API_KEY)
rc, out, err = run_subprocess(["-c", _config_import_code], env=ENV_WITH_KEY)
test("Config detects openai provider",
     "PROVIDER=openai" in out,
     f"out={out[:200]} err={err[:200]}")
test("Config detects gpt-4o model",
     "MODEL=gpt-4o" in out,
     f"out={out[:200]} err={err[:200]}")


# =====================================================================
#  SET API KEY for all subsequent direct imports
# =====================================================================
os.environ["OPENAI_API_KEY"] = API_KEY
os.environ["PYTHONPATH"] = str(PROJECT_DIR)
# Re-add to sys.path just in case
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

# Clear any cached config
for mod in list(sys.modules.keys()):
    if 'config' in mod or 'core.' in mod or 'tools.' in mod or 'rag.' in mod or 'mcp_stack.' in mod:
        del sys.modules[mod]


# =====================================================================
#  3. CALCULATOR
# =====================================================================
section("3. Calculator")

from tools.calculator import calculator

r = calculator("2+2")
test("2 + 2 = 4", "4" in r, f"got={r}")

r = calculator("10*(3+2)")
test("10 * (3 + 2) = 50", "50" in r, f"got={r}")

r = calculator("10/3")
test("10 / 3", "3.333" in r, f"got={r}")

r = calculator("__import__('os')")
test("Calculator is safe (no code execution)",
     "Error" in r or "no soportada" in r or "soportada" in r or "no permitida" in r,
     f"got={r}")


# =====================================================================
#  4. WEB SEARCH (real DuckDuckGo)
# =====================================================================
section("4. Web Search")

from tools.web_search import web_search

r = web_search("energia solar")
test("web_search('energia solar') returns real result",
     r.startswith("Resultados de búsqueda web"),
     f"got={r[:200]}")

r2 = web_search("")
test("web_search('') handles gracefully",
     bool(r2) and ("Error" in r2 or "no se encontr" in r2.lower() or "resultados" in r2.lower() or "límite" in r2.lower() or "límite" in r2.lower()),
     f"got={r2[:200]}")


# =====================================================================
#  5. FILE TOOL
# =====================================================================
section("5. File Tool")

from tools.file_tool import save_report, OUTPUT_DIR

r = save_report("test_report.md", "# Test Report\nSolar energy content.")
test("save_report creates file in OUTPUT_DIR",
     "Archivo guardado en:" in r and "test_report.md" in r,
     f"got={r}")
test("File physically exists",
     (OUTPUT_DIR / "test_report.md").exists(),
     f"path={OUTPUT_DIR / 'test_report.md'}")

content = (OUTPUT_DIR / "test_report.md").read_text(encoding="utf-8")
test("File content is correct",
     "Test Report" in content and "Solar energy" in content,
     f"got={content}")

r2 = save_report("../../etc/passwd", "should not escape")
test("Path traversal stays in OUTPUT_DIR (safe filename)",
     "Archivo guardado en:" in r2 and str(OUTPUT_DIR) in r2,
     f"got={r2}")
test("Traversal file is in OUTPUT_DIR (not /etc/)",
     (OUTPUT_DIR / "passwd").exists() and not (Path("C:") / "etc" / "passwd").exists(),
     f"path={OUTPUT_DIR / 'passwd'}")


# =====================================================================
#  6. RAG (real OpenAI embeddings)
# =====================================================================
section("6. RAG — Real OpenAI Embeddings")

from rag.vector_store import rag_search

r = rag_search("energia solar")
test("rag_search('energia solar') returns context",
     bool(r) and "Contexto recuperado" in r and "score" in r,
     f"got={r[:200]}")

# Check scores are between 0 and 1
import re
scores = [float(s) for s in re.findall(r"score=([\d.]+)", r)]
test("RAG returns results", len(scores) > 0, f"scores={scores}")
for s in scores:
    test(f"Score {s} is between 0 and 1", 0.0 <= s <= 1.0, f"score={s}")

r2 = rag_search("zxcvbnm_this_does_not_exist_12345")
# RAG with cosine similarity may still return low-score results. Accept either
# "no se encontró" message OR low scores (score < 0.3)
_scores_nonex = [float(s) for s in re.findall(r"score=([\d.]+)", r2)]
test("rag_search(nonexistent) returns low-score or 'no se encontr' message",
     ("no se encontr" in r2.lower() or r2.strip() == "") or
     (len(_scores_nonex) > 0 and max(_scores_nonex) < 0.30),
     f"got={r2[:200]} scores={_scores_nonex}")


# =====================================================================
#  7. MEMORY
# =====================================================================
section("7. Memory")

from core.memory import ShortTermMemory, LongTermMemory

st = ShortTermMemory()
st.add("user", "Hola")
st.add("assistant", "Hola, ¿en qué puedo ayudarte?")
lst = st.as_list()
test("ShortTermMemory.add and as_list length", len(lst) == 2, f"got={len(lst)}")
test("ShortTermMemory message roles", lst[0]["role"] == "user" and lst[1]["role"] == "assistant",
     f"got={lst}")

st.clear()
test("ShortTermMemory.clear results in empty list", st.as_list() == [], f"got={st.as_list()}")

lt = LongTermMemory()
lt.save("test_key", "test_value")
v = lt.get("test_key")
test("LongTermMemory.save and get", v == "test_value", f"got={v}")

lt.save("test_key", "updated_value")
v2 = lt.get("test_key")
test("LongTermMemory.update", v2 == "updated_value", f"got={v2}")

v3 = lt.get("nonexistent_key_xyz")
test("LongTermMemory.get nonexistent key returns None", v3 is None, f"got={v3}")


# =====================================================================
#  8. GUARDRAILS
# =====================================================================
section("8. Guardrails")

from core.guardrails import validate_input, validate_output, validate_tool_call
from tools.registry import LOCAL_TOOLS

# validate_input
r = validate_input("")
test("validate_input(empty) fails", not r.ok and "vacía" in r.reason, f"got={r}")

r = validate_input("contraseña_secreta")
test("validate_input(banned word) fails", not r.ok and "no permitido" in r.reason, f"got={r}")

r = validate_input("texto normal")
test("validate_input(normal) passes", r.ok, f"got={r}")

r = validate_input("a" * 5000)
test("validate_input(too long) fails", not r.ok and "demasiado larga" in r.reason, f"got={r}")

# validate_output
r = validate_output("")
test("validate_output(empty) fails", not r.ok and "vacía" in r.reason, f"got={r}")

r = validate_output("tarjeta_de_credito_falsa")
test("validate_output(banned word) fails", not r.ok and "no permitido" in r.reason, f"got={r}")

r = validate_output("texto normal de salida")
test("validate_output(normal) passes", r.ok, f"got={r}")

# validate_tool_call
r = validate_tool_call("calculator", {"expression": "2+2"}, LOCAL_TOOLS)
test("validate_tool_call(valid) passes", r.ok, f"got={r}")

r = validate_tool_call("calculator", {}, LOCAL_TOOLS)
test("validate_tool_call(missing args) fails", not r.ok and "Faltan" in r.reason, f"got={r}")

r = validate_tool_call("nonexistent_tool_xyz", {}, LOCAL_TOOLS)
test("validate_tool_call(unknown tool) fails", not r.ok and "Tool desconocida" in r.reason, f"got={r}")


# =====================================================================
#  9. LOGGER
# =====================================================================
section("9. Logger")

from core.logger import TraceLogger
from config import LOG_FILE_PATH

# Clear log file
if LOG_FILE_PATH.exists():
    LOG_FILE_PATH.write_text("")

log = TraceLogger("test-run-001")
log.log("test_event", foo="bar", number=42)

lines = LOG_FILE_PATH.read_text(encoding="utf-8").strip().splitlines()
test("Logger writes JSONL line", len(lines) >= 1, f"got={len(lines)} lines")

last_line = json.loads(lines[-1])
test("Logger event type matches", last_line["event"] == "test_event", f"got={last_line['event']}")
test("Logger has run_id", last_line["run_id"] == "test-run-001", f"got={last_line['run_id']}")
test("Logger has timestamp", "ts" in last_line, f"keys={list(last_line.keys())}")
test("Logger payload fields preserved", last_line["foo"] == "bar" and last_line["number"] == 42,
     f"got={last_line}")


# =====================================================================
#  10. SKILLS LOADER (with real LLM)
# =====================================================================
section("10. Skills Loader (with real LLM)")

from core.skills_loader import discover_skills, select_relevant_skills, load_skill_body

skills = discover_skills()
names = [s["name"] for s in skills]
test("discover_skills finds at least 2 skills", len(skills) >= 2, f"found={names}")
test("discover_skills finds report_writing", "report_writing" in names, f"names={names}")
test("discover_skills finds data_analysis", "data_analysis" in names, f"names={names}")

selected = select_relevant_skills("genera un reporte")
test("select_relevant_skills('genera un reporte') returns report_writing",
     "report_writing" in selected, f"got={selected}")

selected2 = select_relevant_skills("calcula estadisticas")
test("select_relevant_skills('calcula estadisticas') returns data_analysis",
     "data_analysis" in selected2, f"got={selected2}")

body = load_skill_body("report_writing")
test("load_skill_body('report_writing') returns non-empty string",
     bool(body) and len(body) > 50,
     f"len={len(body) if body else 0}")


# =====================================================================
#  11. PLANNER (with real LLM)
# =====================================================================
section("11. Planner (with real LLM)")

from core.planner import Planner
from core.logger import TraceLogger

pl = Planner(TraceLogger("planner-test"))
subtasks = pl.plan("Explica que es la energia solar")
test("plan() returns 2-4 subtasks", 2 <= len(subtasks) <= 4, f"got={len(subtasks)} subtasks={subtasks}")
for s in subtasks:
    test(f"Subtask is non-empty string", bool(s) and isinstance(s, str), f"got={s!r}")

# _try_parse_json tests
from core.planner import Planner as P
r = P._try_parse_json('{"subtasks": ["a", "b"]}')
test("_try_parse_json with valid JSON", r == ["a", "b"], f"got={r}")

r = P._try_parse_json('text before {"subtasks": ["x", "y"]} text after')
test("_try_parse_json with text+JSON", r == ["x", "y"], f"got={r}")

r = P._try_parse_json('{"a":1}{"subtasks": ["z"]}')
test("_try_parse_json with multiple JSON objects (first valid wins)",
     r == ["z"],
     f"got={r}")

r = P._try_parse_json("no JSON here at all")
test("_try_parse_json with no JSON", r is None, f"got={r}")


# =====================================================================
#  12. CRITIC (with real LLM)
# =====================================================================
section("12. Critic (with real LLM)")

verdict = pl.critique("dime que es la energia solar", "La energia solar es una fuente renovable que convierte la luz del sol en electricidad mediante paneles fotovoltaicos.")
test("critique returns a non-empty string verdict",
     bool(verdict) and isinstance(verdict, str),
     f"got={verdict!r}")
test("critique verdict is reasonable",
     "Sin veredicto" not in verdict,
     f"got={verdict!r}")


# =====================================================================
#  13. LLM (real OpenAI calls)
# =====================================================================
section("13. LLM — Real OpenAI Calls")

from core.llm_client import LLMClient

llm = LLMClient()

resp = llm.call(
    system="Eres un asistente que responde en español.",
    messages=[{"role": "user", "content": "Responde con exactamente una palabra: ¿cuál es la capital de Francia?"}],
    tools=None,
)
test("LLM response has text", bool(resp.get("text")), f"got={resp.get('text')}")
test("LLM response stops naturally",
     resp.get("stop_reason") in ("end_turn", "stop"),
     f"got={resp.get('stop_reason')}")
test("LLM responds in Spanish",
     "parís" in resp["text"].lower() or "Paris" in resp["text"] or "París" in resp["text"],
     f"got={resp['text']}")

# Tool calling — ask a math question
resp2 = llm.call(
    system="Eres un asistente con herramientas. Usa la herramienta calculator cuando te pidan cálculos.",
    messages=[{"role": "user", "content": "¿Cuánto es 25 * 4 + 10?"}],
    tools=[{
        "name": "calculator",
        "description": "Evalúa expresiones aritméticas",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "Expresión matemática"}
            },
            "required": ["expression"],
        },
    }],
)
test("LLM tool calling returns tool_calls",
     len(resp2.get("tool_calls", [])) > 0,
     f"got={resp2.get('tool_calls')}")
if resp2.get("tool_calls"):
    tc = resp2["tool_calls"][0]
    test("Tool call has name", bool(tc.get("name")), f"got={tc}")
    test("Tool call has input", bool(tc.get("input")), f"got={tc}")
    test("Tool call has id", bool(tc.get("id")), f"got={tc}")

test("LLM response has all expected fields",
     all(k in resp2 for k in ("text", "tool_calls", "stop_reason")),
     f"keys={list(resp2.keys())}")


# =====================================================================
#  14. AGENT (with real LLM)
# =====================================================================
section("14. Agent (with real LLM)")

from core.agent import Agent
from core.memory import ShortTermMemory, LongTermMemory
from core.logger import TraceLogger

agent_logger = TraceLogger("agent-test")
agent_short = ShortTermMemory()
agent_long = LongTermMemory()
agent = Agent(agent_logger, agent_short, agent_long, role_name="worker")

system_prompt = (
    "Eres un asistente de automatización. Responde siempre en español. "
    "Tool locales disponibles: calculator, web_search, save_report, rag_search."
)
result = agent.run("Resume en 2 lineas que es la energia solar", system_prompt)
test("Agent returns non-empty result", bool(result) and len(result) > 20, f"got={result[:200]}")
test("Agent result is in Spanish (or at least not an error)",
     "[Bloqueado" not in result and "[El agente" not in result,
     f"got={result[:200]}")
test("Agent result mentions energía solar",
     "energ" in result.lower() or "solar" in result.lower(),
     f"got={result[:200]}")


# =====================================================================
#  15. MCP (standalone)
# =====================================================================
section("15. MCP")

from mcp_stack.client import list_mcp_tools

mcp_tools = list_mcp_tools()
mcp_names = [t["name"] for t in mcp_tools]
test("list_mcp_tools returns tools", len(mcp_tools) >= 2, f"got={mcp_names}")
test("MCP has mcp_get_system_info or get_system_info",
     any("system_info" in n for n in mcp_names) or any("get_system_info" == n.split("_", 1)[-1] if "_" in n else False for n in mcp_names),
     f"names={mcp_names}")
test("MCP tools have name, description, input_schema",
     all("name" in t and "description" in t and "input_schema" in t for t in mcp_tools),
     f"got={[(t.get('name'), list(t.keys())) for t in mcp_tools]}")


# =====================================================================
#  16. FULL PIPELINE (main.py with real args)
# =====================================================================
section("16. Full Pipeline — main.py with real arguments")

rc, out, err = run_subprocess(
    [str(PROJECT_DIR / "main.py"), "Explica que es la energia solar"],
    env=ENV_WITH_KEY, timeout=120,
)
test("main.py exits with code 0", rc == 0, f"rc={rc} err={err[:300]}")

# Check for key elements in output
test("Full pipeline shows RUN ID", "RUN ID:" in out or "RUN ID" in out, f"out={out[:300]}")
test("Full pipeline shows provider info", "Proveedor:" in out or "OpenAI" in out, f"out={out[:300]}")
test("Full pipeline shows plan (subtasks)", "Plan generado" in out or "subtarea" in out.lower() or "subtask" in out.lower(), f"out={out[:300]}")
test("Full pipeline shows critic verdict", "Veredicto" in out or "CRITIC" in out or "verdict" in out.lower(), f"out={out[:300]}")
test("Full pipeline shows final answer", "RESPUESTA FINAL" in out or "respuesta" in out.lower(), f"out={out[:300]}")
test("Full pipeline mentions energía solar in output",
     "energ" in out.lower() or "solar" in out.lower(),
     f"out={out[:300]}")


# =====================================================================
#  SUMMARY
# =====================================================================
print(f"\n{'=' * 70}")
print(f"  RESULTS: {passed} passed / {passed + failed} total")
if failed == 0:
    print(f"  ALL TESTS PASSED")
else:
    print(f"  {failed} TEST(S) FAILED")
    print(f"\n  FAILURES:")
    for e in errors:
        print(f"    - {e}")
print(f"{'=' * 70}")
sys.exit(1 if failed else 0)
