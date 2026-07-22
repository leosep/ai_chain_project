import time
import hashlib
from duckduckgo_search import DDGS
from config import WEB_SEARCH_DELAY, WEB_SEARCH_MAX_RESULTS

_LAST_CALL = 0.0
_CACHE: dict[str, tuple[float, str]] = {}
_CACHE_TTL = 120


def _cache_key(query: str) -> str:
    return hashlib.md5(query.lower().encode()).hexdigest()


def web_search(query: str) -> str:
    global _LAST_CALL

    key = _cache_key(query)
    cached = _CACHE.get(key)
    if cached and (time.time() - cached[0]) < _CACHE_TTL:
        return cached[1]

    elapsed = time.time() - _LAST_CALL
    if elapsed < WEB_SEARCH_DELAY:
        time.sleep(WEB_SEARCH_DELAY - elapsed)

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
        return f"Error en la búsqueda web: {e}"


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
