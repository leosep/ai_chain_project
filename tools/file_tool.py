"""
tools/file_tool.py
=====================
ESLABÓN: Tools / Function calling (herramienta local #3: acceso a archivos).

Esta tool le da al agente la capacidad de "actuar sobre el mundo"
(escribir un archivo de salida), no solo de leer/pensar. Es el tipo de
tool que en un sistema real requiere más guardrails (¿puede sobrescribir
cualquier archivo? ¿puede salir de una carpeta permitida?). Aquí
restringimos la escritura a la carpeta data/outputs por seguridad.
"""

from pathlib import Path
from config import DATA_DIR

OUTPUT_DIR = DATA_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def save_report(filename: str, content: str) -> str:
    # Guardrail simple: no permitir rutas fuera de OUTPUT_DIR
    safe_name = Path(filename).name
    path = OUTPUT_DIR / safe_name
    path.write_text(content, encoding="utf-8")
    return f"Archivo guardado en: {path}"


SCHEMA = {
    "name": "save_report",
    "description": "Guarda un reporte de texto en disco, dentro de la carpeta de salidas permitida.",
    "input_schema": {
        "type": "object",
        "properties": {
            "filename": {"type": "string", "description": "Nombre del archivo, ej: 'reporte.md'"},
            "content": {"type": "string", "description": "Contenido de texto a guardar"},
        },
        "required": ["filename", "content"],
    },
    "required_args": ["filename", "content"],
}
