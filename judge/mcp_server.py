"""MCP server for the judge. Run with: python -m judge.mcp_server

Environment: CP_PROBLEMS (directory of problem JSON files), CP_POOL_SIZE.
"""

import os
from typing import Literal

from mcp.server.mcpserver import MCPServer

from judge.pool import Pool
from judge.problems import ProblemStore


def public_view(result: dict) -> dict:
    """What a client may see. Never any test data."""
    fail = result["first_fail"]
    return {
        "verdict": result["verdict"],
        "passed": result["passed"],
        "total": result["total"],
        "first_fail": None if fail is None else {"test": fail["test"], "verdict": fail["verdict"]},
        "compile_log": result["log"] if result["verdict"] == "CE" else "",
    }


def build_server(get_pool) -> MCPServer:
    server = MCPServer("cp-judge")

    @server.tool()
    def run_tests(problem_id: str, code: str,
                  tests: Literal["public", "hidden"] = "public") -> dict:
        """Compile C++17 code and run it on a problem's tests. Returns verdict and counts."""
        return public_view(get_pool().judge(problem_id, code, tests))

    return server


def main() -> None:
    store = ProblemStore(os.environ.get("CP_PROBLEMS", "data/problems"))
    size = int(os.environ.get("CP_POOL_SIZE", "4"))
    with Pool(size=size, store=store) as pool:
        build_server(lambda: pool).run()


if __name__ == "__main__":
    main()
