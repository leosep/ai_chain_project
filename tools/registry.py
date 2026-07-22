"""
tools/registry.py
====================
ESLABÓN: Tools / Function calling (registro central).

Aquí es donde "ensamblamos" todas las tools locales del proyecto en un
único diccionario que el agente puede consultar. Esto es exactamente lo
que hacen frameworks como el SDK de Anthropic, LangChain o el propio
Claude Code: mantener un registro {nombre -> (función, schema)} y, en
cada turno del agente, mandarle al modelo la lista de "schemas" para que
sepa qué existe, y usar la función real cuando el modelo pide invocarla.

Nota importante: las tools que vienen de MCP (mcp_stack/) se registran
por separado y se combinan en agent.py, para dejar bien visible la
diferencia entre una tool "local" (vive en este mismo proceso) y una
tool "remota vía MCP" (vive en otro proceso/servidor, posiblemente en
otra máquina, y se habla con ella por el protocolo MCP).
"""

from tools.calculator import calculator, SCHEMA as CALC_SCHEMA
from tools.web_search import web_search, SCHEMA as SEARCH_SCHEMA
from tools.file_tool import save_report, SCHEMA as FILE_SCHEMA
from rag.vector_store import rag_search, SCHEMA as RAG_SCHEMA

LOCAL_TOOLS = {
    "calculator": {"fn": calculator, **CALC_SCHEMA},
    "web_search": {"fn": web_search, **SEARCH_SCHEMA},
    "save_report": {"fn": save_report, **FILE_SCHEMA},
    "rag_search": {"fn": rag_search, **RAG_SCHEMA},
}


def get_anthropic_tool_schemas(tools_dict: dict) -> list:
    """Convierte nuestro registro interno al formato exacto que espera
    el parámetro `tools` de la API de Mensajes de Anthropic."""
    schemas = []
    for name, spec in tools_dict.items():
        schemas.append({
            "name": name,
            "description": spec["description"],
            "input_schema": spec["input_schema"],
        })
    return schemas


def get_openai_tool_schemas(tools_dict: dict) -> list:
    """Convierte al formato esperado por OpenAI Chat Completions."""
    schemas = []
    for name, spec in tools_dict.items():
        schemas.append({
            "type": "function",
            "function": {
                "name": name,
                "description": spec["description"],
                "parameters": spec["input_schema"],
            },
        })
    return schemas
