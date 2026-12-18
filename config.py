import json
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # opcional: sin python-dotenv solo se usan las variables del entorno
    load_dotenv = None

BASE_DIR = Path(__file__).resolve().parent

# Las variables ya definidas en el entorno tienen prioridad sobre .env
if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env")


def _env_str(name: str, default: str = "") -> str:
    """Una variable vacía o con solo espacios equivale a no definirla."""
    return os.getenv(name, "").strip() or default


def _env_number(name: str, default, cast, minimum):
    raw = _env_str(name)
    if not raw:
        return default
    try:
        value = cast(raw)
    except ValueError:
        raise RuntimeError(f"{name} debe ser un número válido, no '{raw}'.") from None
    if not value >= minimum:  # escrito así para rechazar también NaN
        raise RuntimeError(f"{name} debe ser >= {minimum}, no {raw}.")
    return value


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    return _env_number(name, default, int, minimum)


def _env_float(name: str, default: float, minimum: float = 0.0) -> float:
    return _env_number(name, default, float, minimum)


def _env_word_list(name: str, default: list[str]) -> list[str]:
    """Acepta una lista JSON (["a", "b"]) o palabras separadas por coma (a,b)."""
    raw = os.getenv(name)
    if raw is None:
        return default
    raw = raw.strip()
    if raw.startswith("["):
        try:
            words = json.loads(raw)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"{name} no es una lista JSON válida: {e}") from None
    else:
        words = raw.split(",")
    # Una palabra vacía coincidiría con cualquier texto y lo bloquearía todo.
    return [str(w).strip() for w in words if str(w).strip()]


DATA_DIR = Path(_env_str("AI_CHAIN_DATA_DIR", str(BASE_DIR / "data")))
LOGS_DIR = Path(_env_str("AI_CHAIN_LOGS_DIR", str(BASE_DIR / "logs")))
SKILLS_DIR = BASE_DIR / "skills"
RAG_DOCS_DIR = BASE_DIR / "rag" / "documents"
MEMORY_DB_PATH = DATA_DIR / "memory.sqlite3"
LOG_FILE_PATH = LOGS_DIR / "trace.jsonl"

DATA_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)

# --- API Keys ---
# OPENAI_API_KEY también la usa el RAG (embeddings). Si falta y el proveedor es
# Anthropic, el sistema funciona igual y solo rag_search queda no disponible.
ANTHROPIC_API_KEY = _env_str("ANTHROPIC_API_KEY")
OPENAI_API_KEY = _env_str("OPENAI_API_KEY")

# --- Provider detection ---
AI_PROVIDER = _env_str("AI_PROVIDER", "auto").lower()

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
            "en las variables de entorno o en un archivo .env."
        )
else:
    raise RuntimeError(f"AI_PROVIDER inválido: '{AI_PROVIDER}'. Usa 'anthropic', 'openai' o 'auto'.")

# --- Model name ---
MODEL_NAME = _env_str("AI_CHAIN_MODEL")
if not MODEL_NAME:
    if AI_PROVIDER == "anthropic":
        MODEL_NAME = _env_str("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    else:
        MODEL_NAME = _env_str("OPENAI_MODEL", "gpt-4o")

# --- Embeddings (OpenAI) ---
OPENAI_EMBEDDING_MODEL = _env_str("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

# --- Params ---
MAX_AGENT_STEPS = _env_int("MAX_AGENT_STEPS", 6)
# En los modelos Claude actuales el razonamiento interno también consume MAX_TOKENS.
MAX_TOKENS = _env_int("MAX_TOKENS", 16000 if AI_PROVIDER == "anthropic" else 4096)
# Solo OpenAI: los modelos Claude actuales rechazan este parámetro.
TEMPERATURE = _env_float("TEMPERATURE", 0.3)

# --- Guardrails ---
MAX_INPUT_CHARS = _env_int("MAX_INPUT_CHARS", 4000)
MAX_OUTPUT_CHARS = _env_int("MAX_OUTPUT_CHARS", 8000, minimum=100)
BANNED_WORDS = _env_word_list("BANNED_WORDS", ["contraseña_secreta", "tarjeta_de_credito_falsa"])

# --- MCP ---
MCP_TOOL_PREFIX = os.getenv("MCP_TOOL_PREFIX", "mcp_").strip()
MCP_TIMEOUT = _env_float("MCP_TIMEOUT", 30.0, minimum=1.0)

# --- Web Search ---
WEB_SEARCH_DELAY = _env_float("WEB_SEARCH_DELAY", 5.0)
WEB_SEARCH_MAX_RESULTS = _env_int("WEB_SEARCH_MAX_RESULTS", 5)

# --- RAG ---
RAG_TOP_K = _env_int("RAG_TOP_K", 2)
RAG_MIN_SCORE = _env_float("RAG_MIN_SCORE", 0.3, minimum=-1.0)
RAG_SNIPPET_MAX_CHARS = _env_int("RAG_SNIPPET_MAX_CHARS", 2000)
