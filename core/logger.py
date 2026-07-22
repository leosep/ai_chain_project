"""
core/logger.py
===============
ESLABÓN: Observabilidad / Trazabilidad.

Ningún sistema de automatización con IA es confiable en producción si no
puedes responder: "¿qué pasó exactamente en esta ejecución?".

Este módulo escribe cada evento relevante (llamada a LLM, uso de tool,
uso de skill, decisión del planner, resultado de guardrails, etc.) como
una línea JSON (JSONL) en logs/trace.jsonl. Este formato es el mismo
principio que usan sistemas reales de tracing de agentes (LangSmith,
Langfuse, OpenTelemetry con GenAI semantic conventions, etc.): eventos
estructurados, con timestamp y tipo, que luego se pueden filtrar,
graficar o auditar.
"""

import json
import time
from pathlib import Path
from config import LOG_FILE_PATH


class TraceLogger:
    def __init__(self, run_id: str, log_path: Path = LOG_FILE_PATH):
        self.run_id = run_id
        self.log_path = log_path

    def log(self, event_type: str, **payload):
        record = {
            "ts": time.time(),
            "run_id": self.run_id,
            "event": event_type,
            **payload,
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        # También lo mostramos en consola de forma legible para la clase/demo
        print(f"[{event_type}] {self._pretty(payload)}")

    @staticmethod
    def _pretty(payload: dict) -> str:
        parts = []
        for k, v in payload.items():
            s = str(v)
            if len(s) > 160:
                s = s[:160] + "…"
            parts.append(f"{k}={s}")
        return " | ".join(parts)
