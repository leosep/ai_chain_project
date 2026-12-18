import re

import numpy as np
from openai import OpenAI
from config import (
    RAG_DOCS_DIR, OPENAI_API_KEY, OPENAI_EMBEDDING_MODEL,
    RAG_TOP_K, RAG_MIN_SCORE, RAG_SNIPPET_MAX_CHARS,
)

# La API de embeddings rechaza textos muy largos, así que partimos los párrafos enormes.
_MAX_CHUNK_CHARS = 2000
_BATCH_SIZE = 20


def _split_chunks(text: str) -> list[str]:
    chunks = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        while len(para) > _MAX_CHUNK_CHARS:
            cut = para.rfind(" ", 1, _MAX_CHUNK_CHARS)
            cut = cut if cut != -1 else _MAX_CHUNK_CHARS
            chunks.append(para[:cut].strip())
            para = para[cut:].strip()
        if para:
            chunks.append(para)
    return chunks


class EmbeddingIndex:
    def __init__(self, docs_dir=RAG_DOCS_DIR):
        self.docs_dir = docs_dir
        self.chunks: list[str] = []
        self.sources: list[str] = []
        self.embeddings: np.ndarray | None = None
        self.client = OpenAI(api_key=OPENAI_API_KEY)
        self.model = OPENAI_EMBEDDING_MODEL
        self._build()

    def _embed(self, texts: list[str]) -> np.ndarray:
        resp = self.client.embeddings.create(input=texts, model=self.model)
        return np.array([d.embedding for d in resp.data])

    def _build(self):
        for path in sorted(self.docs_dir.glob("*.txt")):
            # errors="replace": un archivo mal codificado no debe inutilizar todo el RAG.
            for chunk in _split_chunks(path.read_text(encoding="utf-8-sig", errors="replace")):
                self.chunks.append(chunk)
                self.sources.append(path.name)

        if self.chunks:
            self.embeddings = np.vstack([
                self._embed(self.chunks[i:i + _BATCH_SIZE])
                for i in range(0, len(self.chunks), _BATCH_SIZE)
            ])

    def search(self, query: str, top_k: int = RAG_TOP_K) -> list[tuple[str, str, float]]:
        if self.embeddings is None or top_k < 1:
            return []

        query_emb = self._embed([query])[0]
        norms = np.linalg.norm(self.embeddings, axis=1)
        sims = self.embeddings @ query_emb / (norms * np.linalg.norm(query_emb) + 1e-9)
        top_indices = np.argsort(sims)[::-1][:top_k]
        return [(self.chunks[i], self.sources[i], float(sims[i])) for i in top_indices]


_INDEX = None


def _get_index() -> EmbeddingIndex:
    global _INDEX
    if _INDEX is None:
        _INDEX = EmbeddingIndex()
    return _INDEX


def rag_search(query: str) -> str:
    if not query.strip():
        return "Error: la consulta está vacía."
    if not OPENAI_API_KEY:
        return ("Base documental no disponible: falta OPENAI_API_KEY, necesaria para los embeddings. "
                "Continúa con otras fuentes.")
    # El umbral se aplica a cada fragmento, no solo al mejor.
    results = [r for r in _get_index().search(query) if r[2] >= RAG_MIN_SCORE]
    if not results:
        return "No se encontró contexto relevante en la base documental local."
    lines = []
    for chunk, source, score in results:
        snippet = chunk[:RAG_SNIPPET_MAX_CHARS].replace("\n", " ")
        lines.append(f"[{source} | score={score:.3f}] {snippet}")
    return "Contexto recuperado (RAG):\n" + "\n".join(lines)


SCHEMA = {
    "name": "rag_search",
    "description": "Busca en la base de conocimiento local fragmentos relevantes para una consulta usando embeddings de OpenAI + similitud coseno.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Consulta o tema a buscar en los documentos locales"}
        },
        "required": ["query"],
    },
    "required_args": ["query"],
}
