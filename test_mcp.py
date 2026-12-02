"""Check: starts the real server from another folder and calls both tools over MCP."""
import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = str(Path(__file__).parent / "mcp_server.py")


async def main():
    async with stdio_client(StdioServerParameters(command=sys.executable, args=[SERVER], cwd="/")) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            names = {t.name for t in (await s.list_tools()).tools}
            assert names == {"search_itepa", "get_section"}, names

            async def call(tool, **args):
                res = await s.call_tool(tool, args)
                return " ".join(c.text for c in res.content)

            assert "ITEPA s.62(2)" in await call("search_itepa", question="what counts as earnings")
            sec = await call("get_section", citation="section 62")
            assert "ITEPA s.62(1)" in sec and "ITEPA s.62(2)" in sec and "s.6(" not in sec
            assert "ITEPA s.114(1A)" in await call("get_section", citation="ITEPA s.114(1a)")
            assert "ITEPA s" not in await call("get_section", citation="s.9999")
            print("tools:", sorted(names))
            print("get_section('s.338(2)') ->", (await call("get_section", citation="s.338(2)"))[:300])
    print("all MCP checks passed")


asyncio.run(main())
