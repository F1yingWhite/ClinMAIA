def serve(name, tools):
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError as error:
        raise RuntimeError("Install MCP support: uv sync --extra server") from error
    app = FastMCP(name)
    for function in tools:
        app.tool()(function)
    app.run(transport="stdio")
