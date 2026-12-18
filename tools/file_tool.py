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

import re

from config import DATA_DIR

OUTPUT_DIR = DATA_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

_MAX_NAME_CHARS = 150
# Nombres de dispositivo de Windows: escribir en "CON" o "nul.txt" no crea un archivo.
_RESERVED_NAME = re.compile(r"^(con|prn|aux|nul|com\d|lpt\d)(\.|$)", re.IGNORECASE)


def _safe_filename(filename: str) -> str:
    """Se queda con el último tramo de la ruta y lo hace válido en cualquier sistema."""
    name = re.split(r"[\\/]", filename)[-1]
    name = re.sub(r'[<>:"|?*\x00-\x1f]', "_", name).strip().rstrip(". ")
    if len(name) > _MAX_NAME_CHARS:
        stem, dot, ext = name.rpartition(".")
        suffix = dot + ext if stem and len(ext) <= 10 else ""
        name = name[:_MAX_NAME_CHARS - len(suffix)] + suffix
    return f"_{name}" if _RESERVED_NAME.match(name) else name


def save_report(filename: str, content: str) -> str:
    # Guardrail simple: no permitir rutas fuera de OUTPUT_DIR
    safe_name = _safe_filename(filename)
    if not safe_name:
        return f"Error: '{filename}' no es un nombre de archivo válido."
    path = OUTPUT_DIR / safe_name
    try:
        path.write_text(content, encoding="utf-8", errors="replace")
    except OSError as e:
        return f"Error: no se pudo guardar '{safe_name}': {e}"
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
