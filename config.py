import os
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
SKILLS_DIR = BASE_DIR / "skills"
RAG_DOCS_DIR = BASE_DIR / "rag" / "documents"
MEMORY_DB_PATH = DATA_DIR / "memory.sqlite3"
LOG_FILE_PATH = LOGS_DIR / "trace.jsonl"

DATA_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# --- API Keys ---
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()

# --- Provider detection ---
AI_PROVIDER = os.getenv("AI_PROVIDER", "auto").strip().lower()

if AI_PROVIDER == "anthropic":
    if not ANTHROPIC_API_KEY:
        raise RuntimeError("AI_PROVIDER=anthropic pero ANTHROPIC_API_KEY no está definida")
elif AI_PROVIDER == "openai":
    if not OPENAI_API_KEY:
        raise RuntimeError("AI_PROVIDER=openai pero OPENAI_API_KEY no está definida")
elif AI_PROVIDER == "auto":
    if ANTHROPIC_API_KEY:
        AI_PROVIDER = "anthropic"
    elif OPENAI_API_KEY:
        AI_PROVIDER = "openai"
    else:
        raise RuntimeError(
            "No se encontró API key. Define OPENAI_API_KEY o ANTHROPIC_API_KEY "
            "en las variables de entorno."
        )
else:
    raise RuntimeError(f"AI_PROVIDER inválido: '{AI_PROVIDER}'. Usa 'anthropic', 'openai' o 'auto'.")

# --- Model name ---
MODEL_NAME = os.getenv("AI_CHAIN_MODEL", "")
if not MODEL_NAME:
    if AI_PROVIDER == "anthropic":
        MODEL_NAME = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
    else:
        MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4o")

# --- Embeddings (OpenAI) ---
if not OPENAI_API_KEY:
    raise RuntimeError(
        "OPENAI_API_KEY es necesaria para los embeddings de RAG. "
        "Defínela en las variables de entorno aunque uses Anthropic como LLM."
    )
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

# --- Params ---
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "6"))
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1024"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.3"))

# --- Guardrails ---
MAX_INPUT_CHARS = int(os.getenv("MAX_INPUT_CHARS", "4000"))
MAX_OUTPUT_CHARS = int(os.getenv("MAX_OUTPUT_CHARS", "6000"))
BANNED_WORDS = json.loads(
    os.getenv("BANNED_WORDS", '["contraseña_secreta", "tarjeta_de_credito_falsa"]')
)

# --- MCP ---
MCP_TOOL_PREFIX = os.getenv("MCP_TOOL_PREFIX", "mcp_")

# --- Web Search ---
WEB_SEARCH_DELAY = float(os.getenv("WEB_SEARCH_DELAY", "5.0"))
WEB_SEARCH_MAX_RESULTS = int(os.getenv("WEB_SEARCH_MAX_RESULTS", "5"))

# --- RAG ---
RAG_TOP_K = int(os.getenv("RAG_TOP_K", "2"))
RAG_MIN_SCORE = float(os.getenv("RAG_MIN_SCORE", "0.3"))
RAG_SNIPPET_MAX_CHARS = int(os.getenv("RAG_SNIPPET_MAX_CHARS", "280"))
