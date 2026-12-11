"""MCP server: lets any MCP client (Claude Code, Claude Desktop) search the legislation index."""

from mcp.server import MCPServer

from search import get_section, hybrid_search

mcp = MCPServer("tax-point")


@mcp.tool()
def search_itepa(question: str) -> list[dict]:
    """Search ITEPA 2003 (UK employment income tax). Returns the 5 best-matching subsections
    with citation, title, text, url and date. If nothing relevant comes back, try the Act's own wording."""
    return hybrid_search(question)


mcp.tool()(get_section)


if __name__ == "__main__":
    mcp.run()  # stdio: the client starts this process and talks over stdin/stdout
