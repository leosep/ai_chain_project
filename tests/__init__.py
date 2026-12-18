"""Pruebas sin API key ni internet: python -m unittest discover tests"""

import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

# Debe ocurrir antes de importar config: nada se escribe en data/ ni logs/ reales.
TMP_DIR = Path(tempfile.mkdtemp(prefix="ai_chain_tests_"))
atexit.register(shutil.rmtree, TMP_DIR, ignore_errors=True)
for _name in ("AI_CHAIN_MODEL", "OPENAI_MODEL", "ANTHROPIC_MODEL", "MAX_AGENT_STEPS", "MAX_TOKENS",
              "TEMPERATURE", "MAX_INPUT_CHARS", "MAX_OUTPUT_CHARS", "BANNED_WORDS", "MCP_TIMEOUT",
              "RAG_TOP_K", "RAG_MIN_SCORE", "RAG_SNIPPET_MAX_CHARS"):
    os.environ.pop(_name, None)
os.environ.update({
    "AI_PROVIDER": "openai",
    "OPENAI_API_KEY": "sk-prueba",
    "ANTHROPIC_API_KEY": "",
    "MCP_TOOL_PREFIX": "mcp_",
    "WEB_SEARCH_DELAY": "0",
    "AI_CHAIN_DATA_DIR": str(TMP_DIR / "data"),
    "AI_CHAIN_LOGS_DIR": str(TMP_DIR / "logs"),
})
