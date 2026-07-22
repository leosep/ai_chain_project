import numpy as np
from pathlib import Path
from openai import OpenAI
from config import (
    RAG_DOCS_DIR, OPENAI_API_KEY, OPENAI_EMBEDDING_MODEL,
    RAG_TOP_K, RAG_MIN_SCORE, RAG_SNIPPET_MAX_CHARS,
)


class EmbeddingIndex:
    def __init__(self, docs_dir=RAG_DOCS_DIR):
        self.docs_dir = docs_dir
        self.chunks: list[str] = []
        self.sources: list[str] = []
        self.embeddings: np.ndarray | None = None
        self.client = OpenAI(api_key=OPENAI_API_KEY)
        self.model = OPENAI_EMBEDDING_MODEL
        self._build()

    def _build(self):
        for path in sorted(self.docs_dir.glob("*.txt")):
            text = path.read_text(encoding="utf-8")
            for para in [p.strip() for p in text.split("\n\n") if p.strip()]:
                self.chunks.append(para)
                self.sources.append(path.name)

        if not self.chunks:
            self.embeddings = np.array([])
            return

        all_embeddings = []
        for i in range(0, len(self.chunks), 20):
            batch = self.chunks[i:i+20]
            resp = self.client.embeddings.create(input=batch, model=self.model)
            for d in resp.data:
                all_embeddings.append(np.array(d.embedding))
        self.embeddings = np.array(all_embeddings)

    def search(self, query: str, top_k: int = RAG_TOP_K) -> list[tuple[str, str, float]]:
        if self.embeddings is None or len(self.embeddings) == 0:
            return []

        query_emb = np.array(
            self.client.embeddings.create(input=query, model=self.model).data[0].embedding
        )

        norms = np.linalg.norm(self.embeddings, axis=1)
        query_norm = np.linalg.norm(query_emb)
        sims = np.dot(self.embeddings, query_emb) / (norms * query_norm + 1e-9)

        top_k = min(top_k, len(self.chunks))
        top_indices = np.argsort(sims)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            results.append((self.chunks[idx], self.sources[idx], float(sims[idx])))
        return results


_INDEX = None


def _get_index() -> EmbeddingIndex:
    global _INDEX
    if _INDEX is None:
        _INDEX = EmbeddingIndex()
    return _INDEX


def rag_search(query: str) -> str:
    results = _get_index().search(query, top_k=RAG_TOP_K)
    if not results or all(score <= RAG_MIN_SCORE for _, _, score in results):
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
