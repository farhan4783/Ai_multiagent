"""
Model Context Protocol (MCP) Server for Sandboxed Worktree Workspaces.

Exposes standardized workspace tools (read_file, write_file, run_tests, git_commit,
git_diff, query_ast) compliant with MCP JSON-RPC 2.0 specifications with strict path sandboxing.
"""

from typing import Dict, List, Optional, Any, Callable, TextIO
from dataclasses import dataclass
from pathlib import Path
import ast
import json
import os
import re
import sys

from project_marl.core.logging import setup_logger
from project_marl.workspace.sandbox_backend import (
    SandboxBackend,
    SandboxConfig,
    SandboxSecurityError,
    create_sandbox_backend,
)

logger = setup_logger("mcp_server")


@dataclass
class ToolResult:
    """Standardized result returned by an MCP tool invocation."""
    content: str
    is_error: bool = False
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": [{"type": "text", "text": self.content}],
            "isError": self.is_error,
            "metadata": self.metadata or {},
        }


class MCPServer:
    """
    Sandboxed MCP Server providing CLI coding agents (Claude Code, Cursor CLI, custom LLMs)
    with safe, isolated filesystem, git, and testing capabilities inside their worktree.
    """

    def __init__(
        self,
        worktree_path: str,
        agent_id: str,
        task_id: str,
        sandbox_backend: Optional[SandboxBackend] = None,
        sandbox_config: Optional[SandboxConfig] = None,
    ) -> None:
        self.worktree_path = Path(worktree_path).resolve()
        self.agent_id = agent_id
        self.task_id = task_id
        self.sandbox_config = sandbox_config or SandboxConfig()
        self.sandbox: SandboxBackend = sandbox_backend or create_sandbox_backend(
            str(self.worktree_path), self.sandbox_config
        )

        # Register tools
        self._tools: Dict[str, Callable[..., ToolResult]] = {
            "read_file": self.read_file,
            "write_file": self.write_file,
            "apply_patch": self.apply_patch,
            "search_code": self.search_code,
            "list_files": self.list_files,
            "run_command": self.run_command,
            "run_tests": self.run_tests,
            "git_diff": self.git_diff,
            "git_commit": self.git_commit,
            "query_ast": self.query_ast,
        }

    def _resolve_safe_path(self, rel_or_abs_path: str) -> Path:
        """
        Resolves a path and enforces sandbox containment within self.worktree_path.
        Prevents directory traversal (e.g., '../') outside the assigned worktree.
        """
        target = Path(rel_or_abs_path)
        if not target.is_absolute():
            resolved = (self.worktree_path / target).resolve()
        else:
            resolved = target.resolve()

        try:
            resolved.relative_to(self.worktree_path)
        except ValueError:
            raise PermissionError(
                f"Sandbox violation: Target path '{rel_or_abs_path}' escapes worktree root '{self.worktree_path}'"
            )

        return resolved

    def read_file(self, path: str) -> ToolResult:
        """Reads file contents from inside the worktree."""
        try:
            safe_path = self._resolve_safe_path(path)
            if not safe_path.exists():
                return ToolResult(content=f"Error: File not found at {path}", is_error=True)
            if not safe_path.is_file():
                return ToolResult(content=f"Error: {path} is not a file", is_error=True)

            text = safe_path.read_text(encoding="utf-8", errors="replace")
            return ToolResult(content=text, is_error=False)
        except Exception as e:
            return ToolResult(content=f"Error reading file: {str(e)}", is_error=True)

    def write_file(self, path: str, content: str) -> ToolResult:
        """Writes or creates a file inside the worktree."""
        try:
            safe_path = self._resolve_safe_path(path)
            safe_path.parent.mkdir(parents=True, exist_ok=True)
            safe_path.write_text(content, encoding="utf-8")
            return ToolResult(content=f"Successfully wrote {len(content)} bytes to {path}", is_error=False)
        except Exception as e:
            return ToolResult(content=f"Error writing file: {str(e)}", is_error=True)

    def apply_patch(self, path: str, old_text: str, new_text: str) -> ToolResult:
        """Applies a targeted search-and-replace patch inside a worktree file."""
        try:
            safe_path = self._resolve_safe_path(path)
            if not safe_path.exists():
                return ToolResult(content=f"Error: File not found at {path}", is_error=True)
            original = safe_path.read_text(encoding="utf-8", errors="replace")
            count = original.count(old_text)
            if count == 0:
                return ToolResult(
                    content=f"Error: Target snippet not found in {path}. Read file before patching.",
                    is_error=True,
                )
            if count > 1:
                return ToolResult(
                    content=f"Error: Target snippet matched {count} times in {path}; provide more context.",
                    is_error=True,
                )
            updated = original.replace(old_text, new_text, 1)
            safe_path.write_text(updated, encoding="utf-8")
            return ToolResult(
                content=f"Successfully patched {path} ({len(old_text)} -> {len(new_text)} chars)",
                is_error=False,
            )
        except Exception as e:
            return ToolResult(content=f"Error patching file: {str(e)}", is_error=True)

    def search_code(
        self,
        query: str,
        directory: str = ".",
        file_extensions: Optional[List[str]] = None,
        max_matches: int = 50,
    ) -> ToolResult:
        """Searches source files inside the worktree for a regex or substring match."""
        try:
            safe_root = self._resolve_safe_path(directory)
            if not safe_root.exists():
                return ToolResult(content=f"Directory {directory} does not exist", is_error=True)

            pattern = re.compile(query)
            skip_dirs = {".git", "__pycache__", ".worktrees", "node_modules", ".venv", "venv"}
            matches: List[str] = []

            for root, dirs, files in os.walk(safe_root):
                dirs[:] = [d for d in dirs if d not in skip_dirs]
                for fname in sorted(files):
                    if file_extensions and not any(fname.endswith(ext) for ext in file_extensions):
                        continue
                    fpath = Path(root) / fname
                    try:
                        text = fpath.read_text(encoding="utf-8", errors="replace")
                    except Exception:
                        continue
                    for lineno, line in enumerate(text.splitlines(), start=1):
                        if pattern.search(line):
                            rel = fpath.relative_to(self.worktree_path).as_posix()
                            matches.append(f"{rel}:{lineno}: {line.strip()}")
                            if len(matches) >= max_matches:
                                break
                    if len(matches) >= max_matches:
                        break
                if len(matches) >= max_matches:
                    break

            if not matches:
                return ToolResult(content=f"No matches found for '{query}'.")
            return ToolResult(content="\n".join(matches))
        except Exception as e:
            return ToolResult(content=f"Error searching code: {str(e)}", is_error=True)

    def list_files(self, directory: str = ".") -> ToolResult:
        """Lists files and directories inside the worktree path."""
        try:
            safe_path = self._resolve_safe_path(directory)
            if not safe_path.exists():
                return ToolResult(content=f"Directory {directory} does not exist", is_error=True)

            items = []
            for entry in sorted(os.listdir(safe_path)):
                if entry.startswith(".git"):
                    continue
                p = safe_path / entry
                kind = "DIR" if p.is_dir() else "FILE"
                items.append(f"[{kind}] {entry}")

            return ToolResult(content="\n".join(items) if items else "(empty directory)")
        except Exception as e:
            return ToolResult(content=f"Error listing files: {str(e)}", is_error=True)

    def run_command(self, command: str, timeout: int = 60) -> ToolResult:
        """Executes a command strictly within the configured SandboxBackend."""
        try:
            res = self.sandbox.execute(command, timeout=timeout)
            out = (
                f"Return Code: {res.returncode}\n"
                f"--- STDOUT ---\n{res.stdout}\n"
                f"--- STDERR ---\n{res.stderr}"
            )
            return ToolResult(
                content=out,
                is_error=(res.returncode != 0 or res.timed_out),
                metadata={"backend": res.backend_used, "timed_out": res.timed_out},
            )
        except SandboxSecurityError as e:
            return ToolResult(content=f"Sandbox violation: {str(e)}", is_error=True)
        except Exception as e:
            return ToolResult(content=f"Execution error: {str(e)}", is_error=True)

    def run_tests(self, test_path: str = "tests") -> ToolResult:
        """Executes pytest inside the worktree sandbox."""
        try:
            safe_path = self._resolve_safe_path(test_path)
            rel_test = safe_path.relative_to(self.worktree_path).as_posix()
        except Exception as e:
            return ToolResult(content=f"Error resolving test path: {str(e)}", is_error=True)

        if self.sandbox_config.backend in ("docker", "e2b"):
            cmd = f'python -m pytest "{rel_test}" -v'
        else:
            py_exe = sys.executable or "python"
            cmd = f'"{py_exe}" -m pytest "{rel_test}" -v'
        return self.run_command(cmd, timeout=120)

    def git_diff(self) -> ToolResult:
        """Returns the current git diff of changes made inside the worktree."""
        return self.run_command("git diff HEAD", timeout=30)

    def git_commit(self, message: str) -> ToolResult:
        """Stages all changes and creates a git commit."""
        self.run_command("git add -A")
        return self.run_command(f'git commit -m "{message}"')

    def query_ast(self, symbol_name: str) -> ToolResult:
        """Inspects Python source files in the worktree for matching functions or classes."""
        matches = []
        for root, _, files in os.walk(self.worktree_path):
            if ".git" in root or "__pycache__" in root:
                continue
            for f in files:
                if f.endswith(".py"):
                    full_p = Path(root) / f
                    try:
                        tree = ast.parse(full_p.read_text(encoding="utf-8", errors="replace"))
                        for node in ast.walk(tree):
                            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                                if node.name == symbol_name:
                                    rel_p = full_p.relative_to(self.worktree_path)
                                    matches.append(
                                        f"Found {type(node).__name__} '{node.name}' in {rel_p} at line {node.lineno}"
                                    )
                    except Exception:
                        pass

        if matches:
            return ToolResult(content="\n".join(matches))
        return ToolResult(content=f"Symbol '{symbol_name}' not found in Python files.")

    def list_tools(self) -> List[Dict[str, Any]]:
        """Returns MCP tool definitions conforming to MCP tools/list."""
        return [
            {
                "name": "read_file",
                "description": "Reads file contents safely from inside the worktree sandbox.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
            {
                "name": "write_file",
                "description": "Writes content to a file inside the worktree sandbox.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            },
            {
                "name": "apply_patch",
                "description": "Applies a targeted search-and-replace patch inside a worktree file.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "old_text": {"type": "string"},
                        "new_text": {"type": "string"},
                    },
                    "required": ["path", "old_text", "new_text"],
                },
            },
            {
                "name": "search_code",
                "description": "Searches files in the worktree using a regex pattern.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "directory": {"type": "string", "default": "."},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "list_files",
                "description": "Lists files and directories in the worktree.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"directory": {"type": "string", "default": "."}},
                },
            },
            {
                "name": "run_command",
                "description": "Runs a command strictly inside the worktree.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"command": {"type": "string"}},
                    "required": ["command"],
                },
            },
            {
                "name": "run_tests",
                "description": "Runs pytest test suites inside the worktree.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"test_path": {"type": "string", "default": "tests"}},
                },
            },
            {
                "name": "git_diff",
                "description": "Returns current git diff inside the worktree.",
                "inputSchema": {"type": "object"},
            },
            {
                "name": "git_commit",
                "description": "Commits all changes inside the worktree.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"message": {"type": "string"}},
                    "required": ["message"],
                },
            },
            {
                "name": "query_ast",
                "description": "Searches for Python AST symbols across the worktree.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"symbol_name": {"type": "string"}},
                    "required": ["symbol_name"],
                },
            },
        ]

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> ToolResult:
        """Dispatches an MCP tool call by name."""
        args = arguments or {}
        if name not in self._tools:
            return ToolResult(content=f"Unknown tool: {name}", is_error=True)
        try:
            return self._tools[name](**args)
        except TypeError as e:
            return ToolResult(content=f"Invalid arguments for '{name}': {str(e)}", is_error=True)

    def handle_jsonrpc_message(self, req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Processes a parsed JSON-RPC 2.0 request or notification."""
        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params") or {}

        # Notifications have no id and require no response
        if method and method.startswith("notifications/"):
            return None

        if method == "initialize":
            client_proto = params.get("protocolVersion", "2025-03-26")
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": client_proto,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": f"stgat-marl-sandbox-{self.agent_id}",
                        "version": "1.1.0",
                    },
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.list_tools()}}

        if method == "tools/call":
            tool_name = params.get("name")
            if not tool_name:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Missing tool name"},
                }
            tool_args = params.get("arguments", {})
            result = self.call_tool(tool_name, tool_args)
            return {"jsonrpc": "2.0", "id": req_id, "result": result.to_dict()}

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def handle_jsonrpc(self, request_str: str) -> Optional[str]:
        """
        Processes a raw JSON-RPC 2.0 message according to the Model Context Protocol specification.
        Returns None for notifications.
        """
        try:
            parsed = json.loads(request_str)
            if isinstance(parsed, list):
                responses = []
                for item in parsed:
                    resp = self.handle_jsonrpc_message(item)
                    if resp is not None:
                        responses.append(resp)
                return json.dumps(responses) if responses else None
            resp = self.handle_jsonrpc_message(parsed)
            return json.dumps(resp) if resp is not None else None
        except Exception as e:
            return json.dumps({
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {str(e)}"},
            })

    def serve_stdio(
        self,
        in_stream: Optional[TextIO] = None,
        out_stream: Optional[TextIO] = None,
    ) -> None:
        """Runs a newline-delimited JSON-RPC 2.0 MCP server over stdio."""
        inp = in_stream or sys.stdin
        out = out_stream or sys.stdout
        logger.info("Starting MCP stdio transport for worktree %s", self.worktree_path)

        for raw_line in inp:
            line = raw_line.strip()
            if not line:
                continue
            response_str = self.handle_jsonrpc(line)
            if response_str is not None:
                out.write(response_str + "\n")
                out.flush()


def create_mcp_http_app(mcp_server: MCPServer) -> Any:
    """
    Creates a FastAPI application exposing MCP Streamable HTTP transport (`POST /mcp`,
    `GET /mcp`, and `GET /health`) compliant with JSON-RPC 2.0 and SSE responses.
    """
    from fastapi import FastAPI, Request, Response
    from fastapi.responses import JSONResponse, StreamingResponse

    http_app = FastAPI(title=f"STGAT-MARL MCP Server ({mcp_server.agent_id})", version="1.1.0")

    @http_app.get("/health")
    def mcp_health() -> Dict[str, Any]:
        return {
            "status": "healthy",
            "agent_id": mcp_server.agent_id,
            "task_id": mcp_server.task_id,
            "worktree": str(mcp_server.worktree_path),
            "sandbox_backend": mcp_server.sandbox_config.backend,
        }

    @http_app.post("/mcp")
    async def mcp_post_endpoint(request: Request) -> Response:
        body = await request.body()
        raw_text = body.decode("utf-8", errors="replace")
        response_str = mcp_server.handle_jsonrpc(raw_text)
        if response_str is None:
            return Response(status_code=202)

        accept = request.headers.get("accept", "")
        if "text/event-stream" in accept:
            async def sse_gen():
                yield f"event: message\ndata: {response_str}\n\n"

            return StreamingResponse(sse_gen(), media_type="text/event-stream")

        return JSONResponse(content=json.loads(response_str))

    @http_app.get("/mcp")
    async def mcp_get_sse() -> StreamingResponse:
        async def endpoint_event():
            info = json.dumps({
                "jsonrpc": "2.0",
                "method": "notifications/endpoint",
                "params": {"endpoint": "/mcp"},
            })
            yield f"event: message\ndata: {info}\n\n"

        return StreamingResponse(endpoint_event(), media_type="text/event-stream")

    return http_app


def _cli_main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="STGAT-MARL Sandboxed MCP Server")
    parser.add_argument("--worktree", type=str, default=".", help="Worktree root path")
    parser.add_argument("--agent-id", type=str, default="developer_agent_0")
    parser.add_argument("--task-id", type=str, default="TASK-00")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--sandbox", choices=["local", "docker", "e2b"], default="local")
    args = parser.parse_args()

    server = MCPServer(
        worktree_path=args.worktree,
        agent_id=args.agent_id,
        task_id=args.task_id,
        sandbox_config=SandboxConfig(backend=args.sandbox),
    )

    if args.transport == "stdio":
        server.serve_stdio()
    else:
        import uvicorn
        uvicorn.run(create_mcp_http_app(server), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    _cli_main()
