# AI Chain Project

Proyecto en Python que implementa todos los eslabones típicos de la automatización con IA, **sin simulaciones, sin datos mock, sin hardcode**:

- **LLM** real (OpenAI GPT-4o o Anthropic Claude) con tool calling
- **Tools** (calculadora, búsqueda web real via DuckDuckGo, guardado de archivos)
- **MCP** (servidor y cliente reales del Model Context Protocol)
- **Skills** (progressive disclosure, seleccionadas dinámicamente por el LLM)
- **RAG** (embeddings reales de OpenAI `text-embedding-3-small` + similitud coseno con numpy)
- **Memoria** (corto plazo en RAM, largo plazo en SQLite)
- **Orquestación multi-agente** (Planner → Workers → Critic, todo con LLM real)
- **Guardrails** (validación de entrada, tool calls y salida — configurable por env vars)
- **Observabilidad** (trazas estructuradas en `logs/trace.jsonl`)

## Requisitos

Una API key de OpenAI (necesaria también para los embeddings de RAG) o Anthropic.

```bash
export OPENAI_API_KEY="sk-tu-api-key"
```

## Quickstart

```bash
pip install -r requirements.txt
python main.py "Genera un reporte sobre energía solar"
```

Elige proveedor:

```bash
export ANTHROPIC_API_KEY="sk-ant-tu-api-key"
export AI_PROVIDER=anthropic   # "anthropic" | "openai" | "auto" (default)
```

## Variables de entorno principales

| Variable | Default | Descripción |
|---|---|---|
| `OPENAI_API_KEY` | — | API key de OpenAI (requerido para LLM y embeddings) |
| `ANTHROPIC_API_KEY` | — | API key de Anthropic (alternativa) |
| `AI_PROVIDER` | `auto` | `anthropic`, `openai` o `auto` |
| `OPENAI_MODEL` | `gpt-4o` | Modelo de OpenAI |
| `ANTHROPIC_MODEL` | `claude-sonnet-4-20250514` | Modelo de Anthropic |
| `MAX_AGENT_STEPS` | `6` | Límite del loop del agente |
| `RAG_TOP_K` | `2` | Fragmentos a recuperar |
| `RAG_MIN_SCORE` | `0.3` | Umbral mínimo de similitud (filtra ruido) |
| `WEB_SEARCH_DELAY` | `5.0` | Segundos entre búsquedas + jitter aleatorio |
| `MCP_TOOL_PREFIX` | `mcp_` | Prefijo para tools MCP |

## Estructura

```
ai_chain_project/
├── main.py                  Orquestador end-to-end
├── config.py                Configuración por env vars
├── core/
│   ├── agent.py             Loop ReAct del agente
│   ├── planner.py           Planner + Critic (con LLM real)
│   ├── memory.py            ShortTermMemory (RAM) + LongTermMemory (SQLite)
│   ├── guardrails.py        Validación de entrada/salida/tool-calls
│   ├── skills_loader.py     Skills con progressive disclosure + selección por LLM
│   ├── logger.py            Trazas estructuradas (JSONL)
│   └── llm_client.py        Cliente real para OpenAI y Anthropic
├── tools/
│   ├── calculator.py        Aritmética segura con AST
│   ├── web_search.py        Búsqueda DuckDuckGo real (duckduckgo_search + caché)
│   ├── file_tool.py         Guardado de archivos con restricción de ruta
│   └── registry.py          Registro central de tools
├── mcp_stack/
│   ├── server.py            Servidor MCP real (FastMCP)
│   └── client.py            Cliente MCP con descubrimiento de tools
├── rag/
│   ├── documents/           Documentos de conocimiento local (.txt)
│   └── vector_store.py      Embeddings reales (OpenAI) + búsqueda coseno
├── skills/
│   ├── report_writing/SKILL.md
│   └── data_analysis/SKILL.md
├── data/                    Memoria SQLite + reportes generados
└── logs/                    Trazas de ejecución (trace.jsonl)
```
