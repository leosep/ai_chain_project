import random
import time

try:
    from ddgs import DDGS
except ImportError:  # nombre anterior del mismo paquete, ya sin mantenimiento
    from duckduckgo_search import DDGS

from config import WEB_SEARCH_DELAY, WEB_SEARCH_MAX_RESULTS

_CACHE: dict[str, tuple[float, str]] = {}
_CACHE_TTL = 300
_RATE_LIMIT_PAUSE = 60
_MAX_RETRIES = 3
_NO_RESULTS = "No se encontraron resultados para la consulta."

# Usamos time.monotonic(): un cambio de hora del sistema no altera las esperas.
_last_call = float("-inf")
_rate_limited_until = float("-inf")


def _cache_get(key: str) -> str | None:
    now = time.monotonic()
    for old_key in [k for k, (ts, _) in _CACHE.items() if now - ts >= _CACHE_TTL]:
        del _CACHE[old_key]
    cached = _CACHE.get(key)
    return cached[1] if cached else None


def _is_rate_limit(error: Exception) -> bool:
    text = str(error).lower()
    return type(error).__name__ == "RatelimitException" or "ratelimit" in text or "429" in text


def _format_results(results: list[dict]) -> str:
    if not results:
        return _NO_RESULTS
    lines = [f"- {r.get('title', '')}: {r.get('href', '')}\n  {r.get('body', '')}" for r in results]
    return "Resultados de búsqueda web:\n" + "\n".join(lines)


def web_search(query: str) -> str:
    global _last_call, _rate_limited_until

    query = query.strip()
    if not query:
        return "Error en la búsqueda web: la consulta está vacía."

    # La caché va primero: sigue siendo útil aunque el rate limit esté activo.
    key = query.lower()
    cached = _cache_get(key)
    if cached is not None:
        return cached

    remaining = _rate_limited_until - time.monotonic()
    if remaining > 0:
        return (f"Búsqueda web no disponible por límite de tasa durante {int(remaining) + 1}s. "
                "No reintentes ahora: continúa con otras fuentes.")

    for attempt in range(_MAX_RETRIES):
        min_delay = WEB_SEARCH_DELAY + random.uniform(0, 2)
        wait = min_delay - (time.monotonic() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.monotonic()

        try:
            msg = _format_results(list(DDGS().text(query, max_results=WEB_SEARCH_MAX_RESULTS)))
        except Exception as e:
            if "no results" in str(e).lower():  # ddgs lo informa como excepción
                msg = _NO_RESULTS
            elif _is_rate_limit(e):
                _rate_limited_until = time.monotonic() + _RATE_LIMIT_PAUSE
                return (f"Búsqueda web: límite de tasa alcanzado ({_RATE_LIMIT_PAUSE}s). "
                        "No reintentes ahora: continúa con otras fuentes.")
            elif attempt < _MAX_RETRIES - 1:
                time.sleep(2 ** attempt)
                continue
            else:
                return f"Error en la búsqueda web tras {_MAX_RETRIES} intentos: {e}"

        _CACHE[key] = (time.monotonic(), msg)
        return msg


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
