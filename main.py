import sys
import uuid

try:
    from config import AI_PROVIDER, MODEL_NAME
except RuntimeError as e:
    print(f"Error de configuración: {e}", file=sys.stderr)
    print("\nUso: python main.py \"<tu objetivo>\"", file=sys.stderr)
    print('Ejemplo: python main.py "Genera un reporte sobre energía solar"', file=sys.stderr)
    sys.exit(1)

from core.logger import TraceLogger
from core.memory import ShortTermMemory, LongTermMemory
from core.agent import Agent
from core.planner import Planner
from core.skills_loader import discover_skills, select_relevant_skills, load_skill_body
from tools.registry import LOCAL_TOOLS
from mcp_stack.client import list_mcp_tools


def build_system_prompt(user_goal: str, long_mem: LongTermMemory) -> str:
    local_names = list(LOCAL_TOOLS.keys())
    mcp_tools = list_mcp_tools()
    mcp_names = [t["name"] for t in mcp_tools]

    parts = [
        "Eres un asistente de automatización. Siempre usa herramientas en vez de inventar datos. "
        f"Tools locales disponibles: {', '.join(local_names)}. "
        f"Tools MCP disponibles: {', '.join(mcp_names)}."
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


def main():
    if not sys.argv[1:]:
        print("Uso: python main.py \"<tu objetivo>\"")
        print("Ejemplo: python main.py \"Genera un reporte sobre energía solar\"")
        sys.exit(1)

    goal = " ".join(sys.argv[1:]).strip()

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

    long_mem.save("last_session_summary", f"Objetivo: {goal}\nResultado final: {last_result[:500]}")
    logger.log("run_end", final_result=last_result, critic_verdict=verdict)

    print("\n" + "=" * 70)
    print("RESPUESTA FINAL:")
    print(last_result)
    print("=" * 70)
    print(f"\nTrazas completas guardadas en logs/trace.jsonl (run_id={run_id})")
    print("Reportes guardados (si se usó save_report) en data/outputs/")


if __name__ == "__main__":
    main()
