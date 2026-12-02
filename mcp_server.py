"""MCP server: lets any MCP client (Claude Code, Claude Desktop) search the legislation index."""
import re

from mcp.server import MCPServer

from search import CHUNKS, hybrid_search

mcp = MCPServer("tax-point")


@mcp.tool()
def search_itepa(question: str) -> list[dict]:
    """Search ITEPA 2003 (UK employment income tax). Returns the 5 best-matching subsections
    with citation, title, text, url and date. If nothing relevant comes back, try the Act's own wording."""
    return hybrid_search(question)


@mcp.tool()
def get_section(citation: str) -> list[dict]:
    """Get exact text by citation, e.g. "s.62" (whole section) or "s.62(2)" (one subsection).
    Returns an empty list if the index does not contain it."""
    # accepts "62", "Section 62(2)", "ITEPA 2003 s.62(2)(a)" (returns s.62(2), which contains (a))
    m = re.fullmatch(r"(?:ITEPA\s+)?(?:2003\s+)?(?:s\.?|sections?)?\s*(\d+[A-Z]*)\s*(\(\w+\))?(?:\s*\(\w+\))*"
                     r"(?:\s+(?:of\s+)?ITEPA(?:\s+2003)?)?", citation.strip(), re.I)
    if not m:
        return []
    want = f"ITEPA s.{m[1].upper()}"
    if m[2]:
        want += m[2].upper()
        return [c for cid, c in CHUNKS.items() if cid == want]
    return [c for cid, c in CHUNKS.items() if cid == want or cid.startswith(want + "(")]


if __name__ == "__main__":
    mcp.run()  # stdio: the client starts this process and talks over stdin/stdout
