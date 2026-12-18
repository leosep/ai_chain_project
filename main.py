import sys
import uuid

USAGE = (
    'Uso: python main.py "<tu objetivo>"\n'
    'Ejemplo: python main.py "Genera un reporte sobre energía solar"'
)

if __name__ == "__main__":
    # En Windows la consola puede no saber mostrar algún carácter de la respuesta
    # (emojis, flechas...): mejor sustituirlo que abortar la ejecución.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")

try:
    from config import AI_PROVIDER, LOG_FILE_PATH, MODEL_NAME
except RuntimeError as e:
    print(f"Error de configuración: {e}\n\n{USAGE}", file=sys.stderr)
    sys.exit(1)

from core.logger import TraceLogger
from core.memory import ShortTermMemory, LongTermMemory
from core.agent import Agent
from core.guardrails import validate_input
from core.planner import Planner
from core.skills_loader import discover_skills, select_relevant_skills, load_skill_body
from tools.file_tool import OUTPUT_DIR
from tools.registry import LOCAL_TOOLS
from mcp_stack.client import list_mcp_tools


def build_system_prompt(user_goal: str, long_mem: LongTermMemory) -> str:
    local_names = list(LOCAL_TOOLS.keys())
    mcp_names = [t["name"] for t in list_mcp_tools()]

    parts = [
        "Eres un asistente de automatización. Siempre usa herramientas en vez de inventar datos. "
        f"Tools locales disponibles: {', '.join(local_names)}. "
        f"Tools MCP disponibles: {', '.join(mcp_names) or 'ninguna'}.",
        "\nRecibirás una por una las subtareas de este objetivo general del usuario: "
        f"{user_goal}",
    ]

    relevant_skills = select_relevant_skills(user_goal)
    for skill_name in relevant_skills:
        body = load_skill_body(skill_name)
        if body:
            parts.append(f"\n--- SKILL CARGADA: {skill_name} ---\n{body}")

    last_summary = long_mem.get("last_session_summary")
    if last_summary:
        parts.append(f"\n--- MEMORIA DE LARGO PLAZO (sesión previa) ---\n{last_summary}")

    return "\n".join(parts)


def run(goal: str) -> int:
    """Ejecuta la cadena completa y devuelve el código de salida del proceso."""
    run_id = str(uuid.uuid4())[:8]
    logger = TraceLogger(run_id)

    provider_label = {
        "anthropic": f"Anthropic ({MODEL_NAME})",
        "openai": f"OpenAI ({MODEL_NAME})",
    }.get(AI_PROVIDER, AI_PROVIDER)

    print("=" * 70)
    print(f"RUN ID: {run_id} | Proveedor: {provider_label}")
    print(f"Objetivo: {goal}")
    print("=" * 70)

    # Se valida antes del planner: un objetivo no permitido no debe llegar al LLM.
    guard = validate_input(goal)
    logger.log("guardrail_goal", ok=guard.ok, reason=guard.reason)
    if not guard.ok:
        print(f"[Bloqueado por guardrail de entrada] {guard.reason}", file=sys.stderr)
        return 1

    try:
        return _run_chain(goal, run_id, logger)
    except Exception as e:
        logger.log("run_error", error_type=type(e).__name__, error=str(e))
        print(f"\nError durante la ejecución ({type(e).__name__}): {e}", file=sys.stderr)
        print(f"Detalles en {LOG_FILE_PATH} (run_id={run_id})", file=sys.stderr)
        return 1


def _run_chain(goal: str, run_id: str, logger: TraceLogger) -> int:
    long_mem = LongTermMemory()

    available_skills = discover_skills()
    logger.log("skills_available", skills=[s["name"] for s in available_skills])

    planner = Planner(logger)
    subtasks = planner.plan(goal)
    print("\nPlan generado por el PLANNER:")
    for i, t in enumerate(subtasks, 1):
        print(f"  {i}. {t}")

    short_mem = ShortTermMemory()
    system_prompt = build_system_prompt(goal, long_mem)
    worker = Agent(logger, short_mem, long_mem, role_name="worker")

    last_result = ""
    for i, subtask in enumerate(subtasks, 1):
        print(f"\n--- Ejecutando subtarea {i}/{len(subtasks)}: {subtask} ---")
        last_result = worker.run(subtask, system_prompt)
        print(f"Resultado: {last_result}\n")

    verdict = planner.critique(goal, last_result)
    print(f"\nVeredicto del CRITIC: {verdict}")

    # Un fallo no se guarda: contaminaría el contexto de la próxima sesión.
    if worker.last_run_ok:
        long_mem.save("last_session_summary", f"Objetivo: {goal}\nResultado final: {last_result[:500]}")
    logger.log("run_end", ok=worker.last_run_ok, final_result=last_result, critic_verdict=verdict)

    print("\n" + "=" * 70)
    print("RESPUESTA FINAL:")
    print(last_result)
    print("=" * 70)
    print(f"\nTrazas completas guardadas en {LOG_FILE_PATH} (run_id={run_id})")
    print(f"Reportes guardados (si se usó save_report) en {OUTPUT_DIR}")
    return 0 if worker.last_run_ok else 1


def main() -> int:
    goal = " ".join(sys.argv[1:]).strip()
    if not goal:
        print(USAGE)
        return 1
    try:
        return run(goal)
    except KeyboardInterrupt:
        print("\nEjecución interrumpida por el usuario.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
