# Curso: La cadena completa de automatización con IA (2026)
### De "un prompt suelto" a un sistema de agentes con MCP, Skills, RAG, memoria y orquestación

Este documento es un curso, no solo un README. La idea es que después de
leerlo entiendas **por qué** existe cada pieza del proyecto, **cómo**
encajan entre sí, y que puedas usar `ai_chain_project/` como un mapa de
referencia la próxima vez que armes algo similar con otras herramientas
(LangChain, n8n, LangGraph, CrewAI, el SDK de Claude Agent, etc.) —
porque el patrón de fondo es siempre el mismo.

---

## 0. La pregunta que responde este curso

> "¿Qué significa realmente automatizar tareas con IA hoy en día, más
> allá de escribirle un prompt a un chatbot?"

Hoy en día automatizar con IA casi nunca es "un modelo respondiendo un
prompt". Es una **cadena de eslabones** donde el modelo es solo uno de
los componentes — el que "razona" — pero necesita:

- **herramientas** para actuar en el mundo real (tools/function calling),
- una forma **estandarizada** de conectarse a esas herramientas (MCP),
- **conocimiento empaquetado** que se activa solo cuando hace falta (Skills),
- **información externa actualizada** que no estaba en su entrenamiento (RAG),
- **memoria**, tanto de la conversación actual como entre sesiones,
- **orquestación**, porque una tarea compleja se resuelve mejor dividida
  en sub-tareas que un agente monolítico intentando hacerlo todo de un tiro,
- **guardrails**, porque un sistema que actúa solo necesita límites,
- **observabilidad**, porque si algo fallara, necesitas poder ver qué pasó,
- **multi-proveedor**: puedes usar Anthropic o OpenAI, con una sola
  variable de entorno.

Este proyecto implementa los ocho puntos, en un solo proyecto Python,
pequeño y ejecutable, con un caso de uso concreto: **un asistente que
genera reportes combinando búsqueda web, una base de conocimiento local,
cálculos y una herramienta remota vía protocolo MCP**.

---

## 1. Mapa general del proyecto

```
ai_chain_project/
├── main.py                  # Orquestador: conecta TODOS los eslabones
├── config.py                # Configuración central (API keys, límites, proveedor)
├── core/
│   ├── agent.py             # El loop del agente (razonar -> actuar -> observar)
│   ├── planner.py           # Planner (descompone la tarea) + Critic (revisa el resultado)
│   ├── memory.py            # Memoria de corto plazo (RAM) y largo plazo (SQLite)
│   ├── guardrails.py        # Validaciones de entrada/salida/tool-calls
│   ├── skills_loader.py     # Carga de Skills estilo "progressive disclosure" con selección por LLM
│   ├── logger.py            # Trazabilidad estructurada (JSONL)
│   └── llm_client.py        # Cliente real a OpenAI o Anthropic
├── tools/
│   ├── calculator.py        # Tool local: aritmética segura
│   ├── web_search.py        # Tool local: búsqueda web real (DuckDuckGo con ddgs + caché)
│   ├── file_tool.py         # Tool local: guardar archivos
│   └── registry.py          # Registro central de tools locales
├── mcp_stack/
│   ├── server.py            # Servidor MCP REAL (SDK oficial de Anthropic)
│   └── client.py            # Cliente MCP: descubre y llama tools remotas
├── rag/
│   ├── documents/           # Base documental local (.txt)
│   └── vector_store.py      # Motor de recuperación (embeddings reales de OpenAI + similitud coseno con numpy)
├── skills/
│   ├── report_writing/SKILL.md
│   └── data_analysis/SKILL.md
├── data/                    # Memoria persistente (SQLite) + reportes generados
├── logs/                    # Trazas de ejecución (trace.jsonl)
├── tests/                   # Pruebas sin API key (unittest + servidor local que imita las APIs)
└── requirements.txt
```

Cada carpeta = un eslabón. Vamos uno por uno.

---

## 2. Eslabón 1: El modelo (LLM) — `core/llm_client.py`

Todo empieza con un modelo de lenguaje que puede hacer dos cosas en cada
turno: **responder texto** o **pedir usar una herramienta** (esto se
llama *tool use* o *function calling*). Ese segundo punto es lo que
convierte a un chatbot en un agente.

El proyecto requiere una API key real (OpenAI o Anthropic), en el entorno
o en un archivo `.env` (copia `.env.example`). Sin ella, el sistema
muestra un error y se detiene — no hay modo simulación.
Puedes elegir el proveedor con la variable `AI_PROVIDER`:

- **Anthropic**: define `ANTHROPIC_API_KEY`, usa la API de Mensajes de
  Anthropic pasándole el listado de `tools` disponibles en cada llamada.
- **OpenAI**: define `OPENAI_API_KEY`, usa la API de Chat Completions de
  OpenAI con tool calling.
- **`AI_PROVIDER=auto`** (default): detecta automáticamente según
  qué API key esté definida.

Ambos proveedores devuelven la misma forma de respuesta interna:
`{text, tool_calls, stop_reason}`. Esto es exactamente el tipo de
abstracción que usan frameworks como LangChain o el SDK de Claude:
aislar "cómo hablo con el modelo" de "qué hago con su respuesta".

Si defines ambas API keys, puedes forzar un proveedor específico:

```bash
export AI_PROVIDER=openai      # "anthropic" | "openai" | "auto" (default)
```

---

## 3. Eslabón 2: Tools / Function calling — `tools/`

Una **tool** es, en el fondo, tres cosas juntas:

1. Una función de Python normal (ej. `calculator(expression: str)`).
2. Un **JSON Schema** que describe sus argumentos, para que el modelo
   sepa exactamente qué mandar.
3. Una **descripción en lenguaje natural** de cuándo usarla.

Mira `tools/calculator.py`: la función y su `SCHEMA` viven en el mismo
archivo a propósito, para que veas que son dos caras de la misma
moneda. `tools/registry.py` junta todas las tools locales en un solo
diccionario, y las convierte al formato exacto que las APIs esperan.

Tools incluidas en este proyecto:

| Tool          | Qué hace                                          | Por qué existe en el proyecto |
|---------------|----------------------------------------------------|--------------------------------|
| `calculator`  | Evalúa expresiones aritméticas de forma segura (sin `eval()` a secas) | Los LLMs fallan en aritmética; delegar a código determinista es más confiable |
| `web_search`  | Búsqueda web real (DuckDuckGo con `ddgs`, caché de 5 min, circuit breaker ante rate limit y 3 reintentos con backoff) | Ilustra cómo se conecta información externa actualizada sin depender de APIs de pago |
| `save_report` | Guarda texto en `data/outputs/`, restringido a esa carpeta y con nombres de archivo saneados | Ilustra una tool que **actúa** (efecto secundario), no solo lee — y por eso necesita más guardrails |
| `rag_search`  | Ver eslabón 5 (RAG) | — |

**Idea clave:** una tool "peligrosa" (como escribir archivos) siempre
debe tener límites explícitos en el código, no confiar en que el
modelo "se porte bien". Por eso `save_report` fuerza la ruta a quedar
dentro de `data/outputs/` pase lo que pase.

---

## 4. Eslabón 3: MCP (Model Context Protocol) — `mcp_stack/`

### 4.1 El problema que resuelve MCP

Antes de MCP, si querías que un agente usara Gmail, Slack, tu base de
datos y una calculadora, tenías que escribir código de integración
distinto para cada combinación de (framework de agente) x (servicio).
Eso escala mal: N agentes x M servicios = N×M integraciones.

**MCP estandariza la conexión**, igual que USB-C estandarizó cómo se
conectan dispositivos físicos. Un **servidor MCP** expone tools (y
opcionalmente "recursos" y "prompts"); un **cliente MCP** los descubre
y los usa, hablando siempre el mismo protocolo (JSON-RPC 2.0), sin
importar en qué lenguaje esté escrito el servidor ni dónde viva.

### 4.2 Cómo se ve en este proyecto

- `mcp_stack/server.py`: un servidor MCP **real**, hecho con el SDK
  oficial (`pip install mcp`, clase `FastMCP`). Expone dos tools:
  `get_system_info` (hora del sistema) y `word_count` (cuenta palabras).
  Este servidor es un **proceso independiente**: podría vivir en otra
  máquina, mantenerlo otro equipo, o estar escrito en TypeScript en vez
  de Python — al cliente le da igual.

- `mcp_stack/client.py`: lanza el servidor como subproceso (transporte
  *stdio*, el más simple de MCP: cliente y servidor se hablan por
  stdin/stdout), le pregunta **qué tools tiene** (`list_tools`, esto es
  "descubrimiento de capacidades") y expone una función síncrona
  `call_mcp_tool(nombre, argumentos)` para el resto del proyecto.

Puedes probar el cliente/servidor MCP de forma aislada, sin nada más
del proyecto:

```bash
python -m mcp_stack.client
```

Vas a ver algo como:

```
Descubriendo tools del servidor MCP...
 - mcp_get_system_info: [Vía servidor MCP] Devuelve la hora actual del sistema...
 - mcp_word_count: [Vía servidor MCP] Cuenta palabras y caracteres...

Llamando a mcp_get_system_info...
Hora del servidor MCP: 2026-07-22T11:53:24 | Python: 3.12.3 | Plataforma: Windows

Llamando a mcp_word_count...
El texto tiene 8 palabras y 35 caracteres.
```

### 4.3 La parte más importante de este eslabón

En `core/agent.py`, las tools MCP se mezclan con las tools locales en
**un solo listado** que ve el modelo. Desde el punto de vista del
agente, `calculator` (local, vive en el mismo proceso) y
`mcp_get_system_info` (remota, vive en otro proceso, hablando MCP) se
ven exactamente igual. Esa transparencia es la gracia de MCP.

Si el servidor MCP no arranca o no responde en `MCP_TIMEOUT` segundos,
el agente avisa y sigue trabajando solo con las tools locales.

---

## 5. Eslabón 4: RAG (Retrieval-Augmented Generation) — `rag/`

RAG responde a una limitación real de los LLMs: no saben nada que no
haya estado en sus datos de entrenamiento, y aunque lo supieran, tú
quieres que usen **tus** documentos, no una versión genérica del mundo.

El patrón de RAG es siempre el mismo, sin importar cuán sofisticado sea:

1. Trocear documentos en fragmentos ("chunks").
2. Convertir cada fragmento en un vector numérico (**embedding**).
3. Convertir la pregunta del usuario en un vector también.
4. Buscar los fragmentos "más cercanos" en ese espacio vectorial
   (normalmente con **similitud coseno**).
5. Inyectar esos fragmentos como contexto en el prompt antes de que el
   modelo responda.

En este proyecto, `rag/vector_store.py` implementa el paso 2 con la API
real de embeddings de OpenAI (`text-embedding-3-small`) y el paso 4 con
similitud coseno usando `numpy`. **El patrón matemático es idéntico** al
que usarías con cualquier base vectorial (Pinecone, Weaviate, pgvector,
Chroma); lo único que cambia es quién hace la búsqueda.

Los documentos de ejemplo viven en `rag/documents/*.txt` (energía solar,
energía eólica, agentes de IA). Los párrafos de más de 2000 caracteres
se parten en fragmentos. Puedes agregar cualquier tema — solo crea
un nuevo `.txt` y el RAG lo indexa automáticamente al iniciar.
Los embeddings necesitan `OPENAI_API_KEY`: sin ella, `rag_search` responde
que la base documental no está disponible y el agente sigue con otras fuentes.
`rag_search(query)` es la
función-tool que el agente llama para recuperar contexto relevante — se
registra igual que cualquier otra tool en `tools/registry.py`.

Puedes configurar el RAG con variables de entorno:

| Variable | Default | Descripción |
|---|---|---|
| `RAG_TOP_K` | `2` | Número de fragmentos a recuperar |
| `RAG_MIN_SCORE` | `0.3` | Umbral mínimo de similitud, aplicado a cada fragmento |
| `RAG_SNIPPET_MAX_CHARS` | `2000` | Caracteres máximos por fragmento |

---

## 6. Eslabón 5: El Agente — `core/agent.py`

Este es el eslabón que amarra todo. Un agente, reducido a su esencia,
es este bucle (a veces llamado **ReAct**: *Reason + Act*):

```
mientras no termine y no me pase de MAX_AGENT_STEPS:
    1. Le muestro al modelo: objetivo + historial + tools disponibles
    2. El modelo responde:
         - texto final  -> termino y devuelvo eso
         - "quiero usar la tool X con estos argumentos" -> sigo al paso 3
    3. Ejecuto la tool (validando con guardrails antes)
    4. Agrego el resultado al historial de mensajes
    5. Vuelvo al paso 1 (el modelo ahora VE el resultado de la tool)
```

Mira el método `Agent.run()`. Cada vuelta del `for step in range(...)`
es un "turno". El límite `MAX_AGENT_STEPS` (en `config.py`) existe para
evitar loops infinitos: si el modelo se queda pidiendo tools sin nunca
llegar a una respuesta final, el sistema se detiene igual, con un
mensaje explícito — esto es un guardrail más, contra fallas del propio
modelo, no solo contra el usuario.

Si una tool falla (argumentos inválidos, error de red, excepción), el
agente no se cae: le devuelve el error al modelo como resultado de la
tool, marcado con `is_error`, para que corrija los argumentos o siga
por otro camino.

---

## 7. Eslabón 6: Skills — `skills/` + `core/skills_loader.py`

Las Skills (inspiradas directamente en el sistema de Skills de
Claude/Anthropic) resuelven un problema de eficiencia: no quieres meter
**todas** las instrucciones posibles en el system prompt desde el
primer mensaje — desperdicias contexto (y dinero) incluso cuando el
usuario no necesita esas instrucciones.

La solución es la **"progressive disclosure"** (revelación progresiva),
en dos niveles:

- **Nivel 1 (siempre cargado, barato):** solo el nombre y una
  descripción corta de cada skill (`discover_skills()`). El sistema
  decide con esto solo cuáles son relevantes para la tarea actual.

- **Nivel 2 (bajo demanda):** si una skill fue seleccionada como
  relevante, **ahí sí** se carga el archivo `SKILL.md` completo
  (`load_skill_body()`) y se inyecta en el system prompt.

En este proyecto hay dos skills de ejemplo:

- `skills/report_writing/SKILL.md`: le enseña al agente cómo estructurar
  un reporte final (título, resumen ejecutivo, fuentes usadas,
  limitaciones).
- `skills/data_analysis/SKILL.md`: le recuerda que SIEMPRE use la tool
  `calculator` para aritmética, en vez de "calcular de memoria" (los
  LLMs cometen errores aritméticos con facilidad).

La selección de qué skill aplica (`select_relevant_skills()`) la hace
el propio LLM: se le pasa la metadata del Nivel 1 (nombres y
descripciones cortas) y el modelo decide cuáles cargar. Esto es lo mismo
que harías en producción, con la diferencia de que aquí no hay un LLM
adicional — es el mismo agente decidiendo qué skills necesita.

---

## 8. Eslabón 7: Memoria — `core/memory.py`

Dos tipos de memoria, con propósitos distintos:

- **`ShortTermMemory`** (memoria de corto plazo / *working memory*):
  una lista en RAM de todos los mensajes de la conversación actual. Es
  literalmente lo que se manda al modelo en cada llamada. Se pierde al
  cerrar el programa. En el proyecto, se comparte entre todas las
  sub-tareas de una misma ejecución, así el worker de la sub-tarea 2
  "recuerda" lo que pasó en la sub-tarea 1.

- **`LongTermMemory`** (memoria persistente): sobrevive entre
  ejecuciones. Aquí usamos SQLite (`data/memory.sqlite3`) para no
  depender de servicios externos, guardando pares clave-valor con
  timestamp. Al final de `main.py`, se guarda un resumen de la sesión
  (`last_session_summary`); la próxima vez que corras el proyecto, ese
  resumen se inyecta de nuevo en el system prompt
  (`build_system_prompt()` en `main.py`). Este es el mismo concepto que
  usan sistemas como la memoria de Claude en claude.ai, solo que
  simplificado a SQLite en vez de una infraestructura vectorial.

---

## 9. Eslabón 8: Orquestación multi-agente — `core/planner.py`

En vez de UN agente monolítico intentando resolver todo de un tiro con
un prompt gigante, dividimos el trabajo en **roles**, como un equipo:

- **PLANNER**: no ejecuta tools, no responde la tarea. Su único trabajo
  es leer el objetivo del usuario y devolver una lista corta de 2 a 4
  sub-tareas concretas y ordenadas (en formato JSON). Si el LLM devuelve
  JSON inválido, lo reintenta una vez y luego lanza un error — no hay
  plan por defecto.

- **WORKER** (el `Agent` del eslabón 5): ejecuta **una** sub-tarea a la
  vez, con acceso completo a tools, skills, RAG y MCP.

- **CRITIC**: revisa la respuesta final contra el objetivo original y
  da un veredicto simple ("OK" o qué le falta). Esto se llama patrón de
  **"reflection"**: el mismo modelo (o uno distinto) revisando el
  trabajo antes de entregarlo.

Este patrón —a veces llamado *orchestrator-workers*— es, en la
práctica, la forma más común de "multi-agente" en sistemas reales hoy
en día. No es "varios chatbots discutiendo entre sí" (eso rara vez
funciona bien en producción); es división de responsabilidades con un
orquestador central, igual que en un equipo humano bien organizado.

Ve `main.py` para ver cómo el Planner y el Critic envuelven al Worker.

---

## 10. Eslabón 9: Guardrails — `core/guardrails.py`

Un sistema que puede llamar herramientas y escribir archivos por sí
solo necesita límites explícitos, en al menos tres puntos:

1. **Entrada** (`validate_input`, antes del planner y de cada subtarea): ¿el texto del usuario tiene sentido?
   ¿no contiene contenido prohibido? ¿no es absurdamente largo?
2. **Tool calls** (`validate_tool_call`): antes de EJECUTAR cualquier
   tool que el modelo pidió, ¿existe esa tool? ¿vienen todos los
   argumentos requeridos, con el tipo que dice su JSON Schema? Esto evita que un error de parsing del modelo
   dispare una función con datos incompletos o basura.
3. **Salida** (`validate_output`): ¿la respuesta final tiene contenido?
   ¿no excede un largo máximo? ¿no contiene contenido prohibido?

En este proyecto los guardrails son deliberadamente simples (listas de
palabras, límites de longitud) para que el **patrón** quede claro. En
producción esto se combina con clasificadores de seguridad reales,
validación estricta de JSON Schema, límites de gasto/rate-limiting, y
**human-in-the-loop** obligatorio para acciones irreversibles (borrar
datos, enviar dinero, publicar contenido, etc.).

Puedes configurar los guardrails con variables de entorno:

| Variable | Default | Descripción |
|---|---|---|
| `MAX_INPUT_CHARS` | `4000` | Máximo de caracteres en la entrada |
| `MAX_OUTPUT_CHARS` | `8000` | Máximo de caracteres en la salida (lo que exceda se recorta) |
| `BANNED_WORDS` | `contraseña_secreta,tarjeta_de_credito_falsa` | Palabras prohibidas, separadas por coma o como lista JSON |

---

## 11. Eslabón 10: Observabilidad — `core/logger.py`

Ningún sistema de agentes es confiable en producción si no puedes
responder "¿qué pasó exactamente en esta ejecución?". `TraceLogger`
escribe cada evento relevante —inicio de la corrida, respuesta del
LLM, cada tool call con sus argumentos y resultado, veredictos de
guardrails, salida del planner, veredicto del critic— como una línea
JSON en `logs/trace.jsonl`, con un `run_id` único por ejecución.

Esto es el mismo principio detrás de herramientas reales de tracing de
agentes (LangSmith, Langfuse, OpenTelemetry con las convenciones
semánticas de GenAI): eventos estructurados, con timestamp y tipo, que
después puedes filtrar, graficar o auditar.

Después de correr `main.py`, abre `logs/trace.jsonl` y léelo línea por
línea: vas a poder reconstruir la ejecución completa, decisión por
decisión.

---

## 12. Cómo se ve la cadena completa, de punta a punta

```
Usuario escribe un objetivo
        │
        ▼
 [Guardrail de entrada]  ──── ¿la entrada es válida? ────────────► si no: se detiene aquí
        │ sí
        ▼
 [Memoria de largo plazo] ── se recupera el resumen de la sesión anterior (si existe)
        │
        ▼
 [PLANNER] ── descompone el objetivo en 2-4 sub-tareas concretas
        │
        ▼
 Por cada sub-tarea, un [AGENTE / WORKER] entra en su loop:
        │
        ├─ ¿Aplica alguna Skill? -> el LLM selecciona y se cargan sus instrucciones (Nivel 2)
        ├─ ¿Necesita contexto interno? -> tool `rag_search` (RAG con embeddings reales OpenAI)
        ├─ ¿Necesita info externa?     -> tool `web_search` (DuckDuckGo real con caché)
        ├─ ¿Necesita calcular algo?    -> tool `calculator`
        ├─ ¿Necesita algo del servidor MCP? -> tools `mcp_*` (protocolo MCP real)
        ├─ [Guardrail de tool call] antes de ejecutar cada una
        └─ ¿Necesita guardar el resultado? -> tool `save_report`
        │
        ▼
 [CRITIC] revisa el resultado final contra el objetivo original
        │
        ▼
 [Guardrail de salida]
        │
        ▼
 [Memoria de largo plazo] ── se guarda un resumen para la próxima sesión
        │
        ▼
 Respuesta final al usuario + trazas completas en logs/trace.jsonl
```

Todo esto está registrado, paso a paso, en `core/logger.py` mientras
sucede.

---

## 13. Cómo ejecutarlo tú mismo

### 13.1 Instalar dependencias

```bash
cd ai_chain_project
python3 -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 13.2 Con API key de OpenAI

```bash
export OPENAI_API_KEY="tu-api-key-aqui"
python main.py "Genera un reporte sobre energía solar y agentes de IA"
```

### 13.3 Con API key de Anthropic

```bash
export ANTHROPIC_API_KEY="tu-api-key-aqui"
python main.py "Genera un reporte sobre energía solar y agentes de IA"
```

El mismo código, ahora respondiendo con el modelo real (Claude), decidiendo por
sí mismo qué tools usar y en qué orden. Si tienes ambas API keys y quieres
forzar un proveedor:

```bash
export AI_PROVIDER=openai   # "anthropic" | "openai" | "auto" (default)
```

### 13.4 Correr las pruebas

```bash
python -m unittest discover tests   # sin API key ni internet
python qa_test_final.py             # contra las APIs reales (requiere OPENAI_API_KEY)
```

### 13.5 Probar el servidor/cliente MCP de forma aislada

```bash
python -m mcp_stack.client
```

### 13.6 Probar el RAG de forma aislada

```bash
python -c "from rag.vector_store import rag_search; print(rag_search('costos de paneles solares'))"
python -c "from rag.vector_store import rag_search; print(rag_search('capacidad eólica instalada'))"
```

Para cualquier comando, asegúrate de tener `OPENAI_API_KEY` definida (el RAG
necesita la API de embeddings de OpenAI).

---

## 14. Cómo extender este proyecto (ideas de ejercicios)

1. **Más servidores MCP:** agrega un segundo servidor MCP (por ejemplo,
   uno que consulte el clima o lea un CSV) y regístralo junto al
   existente en `core/agent.py`. Nota cómo el resto del sistema no
   necesita cambios.
2. **Guardrails más estrictos:** agrega un límite de "presupuesto"
   (máximo de tool calls por ejecución) y un guardrail de
   human-in-the-loop antes de ejecutar `save_report` si el reporte
   supera cierto tamaño.
3. **Memoria vectorial:** en vez de un solo `last_session_summary` en
   SQLite, guarda un historial de sesiones y recupera solo las más
   relevantes para el objetivo actual (esto es RAG aplicado a la propia
   memoria del agente).
4. **Multi-agente más rico:** agrega un tercer rol, por ejemplo un
   "FactChecker" que solo pueda usar `rag_search` y `web_search` para
   verificar afirmaciones específicas del borrador antes del `CRITIC`.

---

## 15. Glosario rápido

- **LLM (Large Language Model):** el modelo de lenguaje; el "cerebro"
  que razona y decide, pero no tiene manos propias.
- **Tool / Function calling:** una función que el modelo puede pedir
  ejecutar, describiéndole qué hace y qué argumentos necesita.
- **MCP (Model Context Protocol):** protocolo estándar para que un
  modelo descubra y use tools/recursos expuestos por servidores
  externos, sin integración a medida por cada combinación.
- **Skill:** paquete de instrucciones y contexto reutilizable, cargado
  solo cuando es relevante (progressive disclosure).
- **RAG (Retrieval-Augmented Generation):** recuperar información
  externa relevante e inyectarla en el prompt antes de responder.
- **Memoria de corto plazo:** el historial de la conversación actual,
  en RAM.
- **Memoria de largo plazo:** información persistente entre
  ejecuciones (aquí, SQLite).
- **Agente / loop ReAct:** el bucle razonar -> actuar -> observar que
  encadena llamadas al modelo con ejecuciones de tools.
- **Orquestación multi-agente (planner-worker):** dividir una tarea
  compleja en sub-tareas asignadas a agentes con roles distintos.
- **Guardrails:** validaciones explícitas de entrada, de tool calls, y
  de salida, para mantener el sistema dentro de límites seguros.
- **Observabilidad / tracing:** registro estructurado de cada evento de
  una ejecución, para poder auditarla después.

---

## 16. Nota final

Este proyecto es intencionalmente **simple** en la implementación de
cada eslabón para que el **patrón** de cada pieza sea legible en una
sola sentada. La complejidad real de un sistema de producción está en la
robustez de cada eslabón por separado, no en la arquitectura general —
y esa arquitectura general es, precisamente, lo que este curso te deja
instalado en la cabeza.
