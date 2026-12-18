"""
mcp_stack/server.py
=====================
ESLABÓN: MCP (Model Context Protocol) - lado SERVIDOR.

Este es un servidor MCP real (no un mock), construido con el SDK
oficial de Anthropic para Python (`pip install mcp`). Expone dos tools
a través del protocolo MCP:

  - get_system_info: devuelve hora del sistema y datos del entorno.
  - word_count:      cuenta palabras y caracteres de un texto.

La idea clave de MCP es que este servidor es un PROCESO INDEPENDIENTE.
Podría vivir en otra máquina, estar escrito en otro lenguaje, o ser
mantenido por otro equipo/empresa; el agente solo necesita "hablar
MCP" para descubrir y usar sus tools, sin código de integración
específico para cada servicio (así como un navegador no necesita
código especial para cada sitio web: solo necesita hablar HTTP).

Cómo se ejecuta:
    python -m mcp_stack.server
(normalmente no lo ejecutas tú a mano: el cliente MCP en
mcp_stack/client.py lo lanza automáticamente como subproceso usando
"stdio transport", que es el transporte más simple de MCP: el cliente
y el servidor se hablan por stdin/stdout).
"""

import datetime
import platform

from mcp.server.fastmcp import FastMCP

mcp_server = FastMCP("automation-tools-server", log_level="WARNING")


@mcp_server.tool()
def get_system_info() -> str:
    """Devuelve la hora actual del sistema y datos básicos del entorno de ejecución."""
    now = datetime.datetime.now().isoformat(timespec="seconds")
    return (
        f"Hora del servidor MCP: {now} | "
        f"Python: {platform.python_version()} | "
        f"Plataforma: {platform.system()}"
    )


@mcp_server.tool()
def word_count(text: str) -> str:
    """Cuenta palabras y caracteres de un texto dado."""
    words = len(text.split())
    chars = len(text)
    return f"El texto tiene {words} palabras y {chars} caracteres."


if __name__ == "__main__":
    # Ejecuta el servidor sobre stdio (transporte estándar para uso local)
    mcp_server.run()
