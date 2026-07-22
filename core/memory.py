"""
core/memory.py
===============
ESLABÓN: Memoria.

Distinguimos dos tipos de memoria, igual que en cualquier sistema de
agentes serio:

1. Memoria de CORTO plazo (working memory / contexto de la conversación):
   vive solo en RAM mientras el proceso corre. Es la lista de mensajes
   que se manda al LLM en cada llamada. Se pierde al cerrar el programa.

2. Memoria de LARGO plazo (persistente): sobrevive entre ejecuciones.
   Aquí la implementamos con SQLite (así no dependemos de servicios
   externos), pero el concepto es el mismo que usan bases vectoriales,
   Redis, o el "memory" de Claude en claude.ai: guardar hechos/resúmenes
   relevantes del usuario o del dominio para reutilizarlos después.
"""

import sqlite3
import time
from config import MEMORY_DB_PATH


class ShortTermMemory:
    """Buffer de conversación en RAM (lista simple de mensajes)."""

    def __init__(self):
        self.messages = []

    def add(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})

    def as_list(self):
        return list(self.messages)

    def clear(self):
        self.messages = []


class LongTermMemory:
    """Memoria persistente en SQLite: pares (clave, valor) con timestamp."""

    def __init__(self, db_path=MEMORY_DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        con = sqlite3.connect(self.db_path)
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS memory (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at REAL NOT NULL
            )
            """
        )
        con.commit()
        con.close()

    def save(self, key: str, value: str):
        con = sqlite3.connect(self.db_path)
        con.execute(
            "INSERT INTO memory (key, value, updated_at) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
            (key, value, time.time()),
        )
        con.commit()
        con.close()

    def get(self, key: str):
        con = sqlite3.connect(self.db_path)
        cur = con.execute("SELECT value FROM memory WHERE key = ?", (key,))
        row = cur.fetchone()
        con.close()
        return row[0] if row else None

    def all_items(self):
        con = sqlite3.connect(self.db_path)
        cur = con.execute("SELECT key, value, updated_at FROM memory ORDER BY updated_at DESC")
        rows = cur.fetchall()
        con.close()
        return rows
