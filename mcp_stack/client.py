import asyncio
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
from mcp import ClientSession
from mcp.client.stdio import stdio_client, StdioServerParameters

from config import MCP_TIMEOUT, MCP_TOOL_PREFIX

SERVER_SCRIPT = Path(__file__).parent / "server.py"


@asynccontextmanager
async def _session():
    """Lanza el servidor y abre una sesión. Todo su uso está acotado por MCP_TIMEOUT."""
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER_SCRIPT)])
    with anyio.fail_after(MCP_TIMEOUT):
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                yield session


async def _list_tools_async():
    async with _session() as session:
        return (await session.list_tools()).tools


async def _call_tool_async(name: str, arguments: dict):
    async with _session() as session:
        return await session.call_tool(name, arguments)


_TOOLS_CACHE: list[dict] | None = None


def list_mcp_tools() -> list[dict]:
    """Descubre las tools del servidor. Si este falla, avisa y devuelve []:
    el agente puede seguir trabajando solo con las tools locales."""
    global _TOOLS_CACHE
    if _TOOLS_CACHE is None:
        try:
            tools = asyncio.run(_list_tools_async())
        except Exception as e:
            print(f"Aviso: servidor MCP no disponible, se continúa sin sus tools: {e!r}", file=sys.stderr)
            tools = []
        _TOOLS_CACHE = [
            {
                "name": f"{MCP_TOOL_PREFIX}{t.name}",
                "description": f"[Vía servidor MCP] {t.description or ''}",
                "input_schema": t.inputSchema,
                "required_args": t.inputSchema.get("required", []),
                "_real_mcp_name": t.name,
            }
            for t in tools
        ]
    return _TOOLS_CACHE


def call_mcp_tool(prefixed_name: str, arguments: dict) -> str:
    """Llama a una tool remota. Lanza RuntimeError si la tool informa un error."""
    result = asyncio.run(_call_tool_async(prefixed_name.removeprefix(MCP_TOOL_PREFIX), arguments))
    text = "\n".join(c.text for c in result.content if c.type == "text")
    if result.isError:
        raise RuntimeError(text or "la tool MCP falló sin dar detalles")
    return text or "(la tool MCP no devolvió texto)"


if __name__ == "__main__":
    print("Descubriendo tools del servidor MCP...")
    for tool in list_mcp_tools():
        print(f" - {tool['name']}: {tool['description']}")

    if not list_mcp_tools():
        sys.exit(1)

    for demo_name, demo_args in [
        ("get_system_info", {}),
        ("word_count", {"text": "Hola mundo, esto es una prueba de MCP"}),
    ]:
        print(f"\nLlamando a {MCP_TOOL_PREFIX}{demo_name}...")
        print(call_mcp_tool(f"{MCP_TOOL_PREFIX}{demo_name}", demo_args))
