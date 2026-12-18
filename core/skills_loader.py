"""
core/skills_loader.py
========================
ESLABÓN: Skills.

Una "skill" en este proyecto (inspirado directamente en el sistema de
Skills de Claude/Anthropic) es una carpeta con un archivo SKILL.md que
tiene:

  - Un front-matter YAML con "name" y "description" (metadata liviana).
  - El cuerpo en Markdown con instrucciones detalladas.

La clave del patrón es la "progressive disclosure" (revelación
progresiva): en vez de cargar TODAS las instrucciones de TODAS las
skills en cada llamada al modelo (lo cual desperdiciaría contexto y
plata), este loader hace dos niveles:

  Nivel 1 (siempre cargado, barato): solo nombre + descripción de cada
  skill disponible. Esto se le muestra al agente para que decida cuáles
  son relevantes para la tarea actual.

  Nivel 2 (cargado bajo demanda): el contenido COMPLETO de SKILL.md,
  solo de las skills que el agente decidió que aplican a esta tarea.

Esto es exactamente cómo Claude usa sus propias Skills en producción:
primero ve una lista corta de "de qué tratan" y luego, si decide que
una es relevante, lee el archivo completo.
"""

import re
from pathlib import Path
from config import SKILLS_DIR
from core.llm_client import LLMClient


def _parse_front_matter(text: str) -> dict:
    match = re.match(r"^---[ \t]*\n(.*?)\n---[ \t]*(?:\n(.*))?$", text, re.DOTALL)
    if not match:
        return {"name": "", "description": "", "body": text}
    front, body = match.groups()
    meta = {}
    for line in front.splitlines():
        if ":" in line:
            key, _, val = line.partition(":")
            meta[key.strip()] = val.strip().strip("\"'")
    meta["body"] = (body or "").strip()
    return meta


def discover_skills() -> list[dict]:
    """Nivel 1: metadata liviana de todas las skills disponibles."""
    if not SKILLS_DIR.is_dir():
        return []
    skills = []
    for skill_dir in sorted(SKILLS_DIR.iterdir()):
        skill_file = skill_dir / "SKILL.md"
        if skill_file.exists():
            meta = _parse_front_matter(skill_file.read_text(encoding="utf-8-sig"))
            skills.append({
                "name": meta.get("name") or skill_dir.name,
                "description": meta.get("description", ""),
                "path": skill_file,
            })
    return skills


def load_skill_body(skill_name: str) -> str | None:
    """Nivel 2: carga el contenido completo de una skill específica."""
    for skill in discover_skills():
        if skill["name"] == skill_name:
            full = _parse_front_matter(skill["path"].read_text(encoding="utf-8-sig"))
            return full["body"]
    return None


def select_relevant_skills(user_text: str) -> list[str]:
    """Usa el LLM para seleccionar las skills relevantes según la tarea del usuario."""
    skills = discover_skills()
    if not skills:
        return []

    skills_desc = "\n".join(f"- {s['name']}: {s['description']}" for s in skills)
    prompt = (
        f"Tarea del usuario: {user_text}\n\n"
        f"Skills disponibles:\n{skills_desc}\n\n"
        "Indica cuáles de estas skills son relevantes para la tarea. "
        "Responde SOLO con los nombres de las skills seleccionadas, uno por línea, "
        "o 'NINGUNA' si ninguna aplica."
    )

    llm = LLMClient()
    response = llm.call(
        system="Eres un selector de skills. Debes elegir las skills relevantes para una tarea.",
        messages=[{"role": "user", "content": prompt}],
        tools=None,
    )
    text = (response["text"] or "").strip()
    if not text or text.upper().startswith("NINGUNA"):
        return []

    # Buscamos cada nombre como palabra completa: el modelo suele añadir viñetas,
    # comillas o comas aunque se le pida solo el nombre.
    return [
        s["name"] for s in skills
        if re.search(rf"(?<![\w-]){re.escape(s['name'])}(?![\w-])", text)
    ]
