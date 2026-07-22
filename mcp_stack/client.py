import asyncio
import sys
from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import stdio_client, StdioServerParameters

from config import MCP_TOOL_PREFIX

SERVER_SCRIPT = Path(__file__).parent / "server.py"


async def _list_tools_async():
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER_SCRIPT)])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools_result = await session.list_tools()
            return [
                {
                    "name": t.name,
                    "description": t.description or "",
                    "input_schema": t.inputSchema,
                }
                for t in tools_result.tools
            ]


async def _call_tool_async(name: str, arguments: dict) -> str:
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER_SCRIPT)])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(name, arguments)
            text_parts = [c.text for c in result.content if getattr(c, "type", None) == "text"]
            return "\n".join(text_parts) if text_parts else str(result)


_TOOLS_CACHE: list[dict] | None = None


def list_mcp_tools() -> list[dict]:
    global _TOOLS_CACHE
    if _TOOLS_CACHE is not None:
        return _TOOLS_CACHE
    raw_tools = asyncio.run(_list_tools_async())
    schemas = []
    for t in raw_tools:
        schemas.append({
            "name": f"{MCP_TOOL_PREFIX}{t['name']}",
            "description": f"[Vía servidor MCP] {t['description']}",
            "input_schema": t["input_schema"],
            "required_args": t["input_schema"].get("required", []),
            "_real_mcp_name": t["name"],
        })
    _TOOLS_CACHE = schemas
    return schemas


def call_mcp_tool(prefixed_name: str, arguments: dict) -> str:
    real_name = prefixed_name[len(MCP_TOOL_PREFIX):] if prefixed_name.startswith(MCP_TOOL_PREFIX) else prefixed_name
    return asyncio.run(_call_tool_async(real_name, arguments))
