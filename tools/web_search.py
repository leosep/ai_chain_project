import time
import random
import hashlib
from duckduckgo_search import DDGS
from config import WEB_SEARCH_DELAY, WEB_SEARCH_MAX_RESULTS

_LAST_CALL = 0.0
_CACHE: dict[str, tuple[float, str]] = {}
_CACHE_TTL = 300
_RATE_LIMITED_UNTIL = 0.0
_MAX_RETRIES = 3


def _cache_key(query: str) -> str:
    return hashlib.md5(query.lower().encode()).hexdigest()


def web_search(query: str) -> str:
    global _LAST_CALL, _RATE_LIMITED_UNTIL

    now = time.time()
    if now < _RATE_LIMITED_UNTIL:
        remaining = int(_RATE_LIMITED_UNTIL - now)
        return f"Búsqueda web: rate limit activo. Espera {remaining}s e intenta de nuevo."

    key = _cache_key(query)
    cached = _CACHE.get(key)
    if cached and (now - cached[0]) < _CACHE_TTL:
        return cached[1]

    for attempt in range(_MAX_RETRIES):
        elapsed = time.time() - _LAST_CALL
        min_delay = WEB_SEARCH_DELAY + random.uniform(0, 2)
        if elapsed < min_delay:
            time.sleep(min_delay - elapsed)

        try:
            results = list(DDGS().text(query, max_results=WEB_SEARCH_MAX_RESULTS))
            _LAST_CALL = time.time()

            if not results:
                msg = "No se encontraron resultados para la consulta."
                _CACHE[key] = (time.time(), msg)
                return msg

            lines = []
            for r in results:
                title = r.get("title", "")
                url = r.get("href", "")
                snippet = r.get("body", "")
                lines.append(f"- {title}: {url}\n  {snippet}")
            msg = "Resultados de búsqueda web:\n" + "\n".join(lines)
            _CACHE[key] = (time.time(), msg)
            return msg
        except Exception as e:
            _LAST_CALL = time.time()
            err_str = str(e)
            if "202 Ratelimit" in err_str:
                _RATE_LIMITED_UNTIL = time.time() + 60
                return f"Búsqueda web: límite de tasa alcanzado. Espera 60s e intenta de nuevo."
            if attempt < _MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
                continue
            return f"Error en la búsqueda web: {e}"

    return "Error en la búsqueda web: máximo de reintentos agotado."


SCHEMA = {
    "name": "web_search",
    "description": "Busca información actual en la web sobre un tema usando DuckDuckGo.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Consulta de búsqueda"}
        },
        "required": ["query"],
    },
    "required_args": ["query"],
}
