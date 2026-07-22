import time
import requests
from lxml import html as lxml_html
from config import WEB_SEARCH_DELAY, WEB_SEARCH_MAX_RESULTS

_LAST_CALL = 0.0


def web_search(query: str) -> str:
    global _LAST_CALL
    try:
        elapsed = time.time() - _LAST_CALL
        if elapsed < WEB_SEARCH_DELAY:
            time.sleep(WEB_SEARCH_DELAY - elapsed)

        resp = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                ),
                "Accept": "text/html,application/xhtml+xml",
                "Accept-Language": "es-ES,es;q=0.9",
            },
            timeout=15,
        )
        _LAST_CALL = time.time()
        resp.raise_for_status()

        if "challenge" in resp.text.lower() or resp.headers.get("content-length", "0") == "0":
            return "Búsqueda web: límite temporal alcanzado. Intenta de nuevo más tarde."

        tree = lxml_html.fromstring(resp.content)

        results = tree.xpath("//h2[contains(@class, 'result__title')]/a")
        if not results:
            return "No se encontraron resultados para la consulta."

        snippets = tree.xpath("//a[contains(@class, 'result__snippet')]")

        lines = []
        for i, a in enumerate(results[:WEB_SEARCH_MAX_RESULTS]):
            title = a.text_content().strip()
            url = a.get("href", "")
            snippet = snippets[i].text_content().strip() if i < len(snippets) else ""
            lines.append(f"- {title}: {url}\n  {snippet}")
        return "Resultados de búsqueda web:\n" + "\n".join(lines)
    except requests.exceptions.HTTPError:
        return f"Error en la búsqueda web (HTTP {resp.status_code})"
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
