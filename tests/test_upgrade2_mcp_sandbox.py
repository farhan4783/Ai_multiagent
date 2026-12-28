"""
Unit and Integration Tests for Upgrade 2:
Multi-Turn Tool-Calling Agent Loop, MCP stdio/Streamable-HTTP Transports,
Docker/Local Sandbox Containment, External CLI Agent Adapter, and Worktree Hydration.
"""

from pathlib import Path
import io
import json
import subprocess
import tempfile
import pytest
from fastapi.testclient import TestClient

from project_marl.workspace.external_agents import ExternalAgentAdapter, ExternalAgentConfig
from project_marl.workspace.llm_client import LLMClient
from project_marl.workspace.mcp_runner import MCPAgentRunner
from project_marl.workspace.mcp_server import MCPServer, create_mcp_http_app
from project_marl.workspace.orchestrator import WorkspaceOrchestrator
from project_marl.workspace.sandbox_backend import (
    DockerSandboxBackend,
    LocalSandboxBackend,
    SandboxConfig,
    SandboxSecurityError,
    create_sandbox_backend,
)
from project_marl.workspace.worktree_manager import GitWorktreeManager, HydrationConfig


def _init_repo_with_failing_test(repo_path: Path) -> None:
    repo_path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=str(repo_path), check=True, capture_output=True, stdin=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.name", "Test Agent"], cwd=str(repo_path), check=True, capture_output=True, stdin=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.email", "agent@test.local"], cwd=str(repo_path), check=True, capture_output=True, stdin=subprocess.DEVNULL)

    (repo_path / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a - b\n",
        encoding="utf-8",
    )
    tests_dir = repo_path / "tests"
    tests_dir.mkdir(exist_ok=True)
    (tests_dir / "test_calc.py").write_text(
        "from calc import add\n\n"
        "def test_add():\n"
        "    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(repo_path), check=True, capture_output=True, stdin=subprocess.DEVNULL)
    subprocess.run(["git", "commit", "-m", "Initial buggy repo"], cwd=str(repo_path), check=True, capture_output=True, stdin=subprocess.DEVNULL)


def test_multi_turn_agent_loop_recovers_from_failing_test() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        repo_path = Path(tmp_dir) / "repo"
        _init_repo_with_failing_test(repo_path)

        server = MCPServer(worktree_path=str(repo_path), agent_id="dev_0", task_id="FIX-01")
        runner = MCPAgentRunner(mcp_server=server, execution_mode=2, llm_client=LLMClient())

        res = runner.run_agent_loop(
            task_title="Fix calculator addition",
            task_description="Ensure add(a, b) returns the sum of a and b",
            target_files=["calc.py"],
            test_path="tests/test_calc.py",
        )

        assert res.success is True
        assert res.tests_passed is True
        assert res.turns_used >= 2
        tools_called = [t["tool"] for t in res.tool_trace]
        assert "read_file" in tools_called
        assert "apply_patch" in tools_called
        assert tools_called.count("run_tests") >= 2
        assert "return a + b" in (repo_path / "calc.py").read_text(encoding="utf-8")
        assert res.commit_sha is not None


def test_conservative_mode_rejects_unfixed_failing_tests() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        repo_path = Path(tmp_dir) / "repo"
        repo_path.mkdir(parents=True, exist_ok=True)
        (repo_path / "mod.py").write_text("def foo():\n    return 1\n", encoding="utf-8")
        tests_dir = repo_path / "tests"
        tests_dir.mkdir(exist_ok=True)
        (tests_dir / "test_mod.py").write_text(
            "def test_always_fails():\n    assert 1 == 999\n",
            encoding="utf-8",
        )

        server = MCPServer(worktree_path=str(repo_path), agent_id="dev_0", task_id="FAIL-01")
        runner = MCPAgentRunner(mcp_server=server, execution_mode=2, llm_client=LLMClient())

        res = runner.run_agent_loop(
            task_title="Impossible test",
            task_description="Fails persistently",
            target_files=["mod.py"],
            test_path="tests/test_mod.py",
            max_turns=2,
        )
        assert res.success is False
        assert res.tests_passed is False


def test_mcp_apply_patch_and_search_code_tools() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        server = MCPServer(worktree_path=tmp_dir, agent_id="dev_1", task_id="T-PATCH")
        server.write_file("src/service.py", "def greet():\n    return 'hi'\n")

        search_res = server.search_code("def greet")
        assert not search_res.is_error
        assert "src/service.py:1:" in search_res.content

        patch_res = server.apply_patch("src/service.py", "return 'hi'", "return 'hello'")
        assert not patch_res.is_error
        assert "return 'hello'" in server.read_file("src/service.py").content

        bad_patch = server.apply_patch("src/service.py", "nonexistent_text", "x")
        assert bad_patch.is_error


def test_mcp_stdio_and_streamable_http_transports() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        server = MCPServer(worktree_path=tmp_dir, agent_id="dev_2", task_id="T-MCP")
        server.write_file("hello.py", "VALUE = 42\n")

        # 1. stdio transport test
        requests = "\n".join([
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
            json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "search_code", "arguments": {"query": "VALUE"}}}),
        ]) + "\n"
        out_buf = io.StringIO()
        server.serve_stdio(in_stream=io.StringIO(requests), out_stream=out_buf)

        lines = [json.loads(line) for line in out_buf.getvalue().strip().splitlines()]
        assert len(lines) == 4  # notification yields no response
        assert lines[0]["result"]["protocolVersion"] == "2025-03-26"
        assert lines[1]["result"] == {}
        tool_names = {t["name"] for t in lines[2]["result"]["tools"]}
        assert {"apply_patch", "search_code", "read_file", "run_tests"}.issubset(tool_names)
        assert "hello.py:1: VALUE = 42" in lines[3]["result"]["content"][0]["text"]

        # 2. Streamable HTTP transport test
        http_app = create_mcp_http_app(server)
        client = TestClient(http_app)

        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["sandbox_backend"] == "local"

        post_json = client.post("/mcp", json={"jsonrpc": "2.0", "id": 10, "method": "tools/list"})
        assert post_json.status_code == 200
        assert len(post_json.json()["result"]["tools"]) >= 10

        post_sse = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "read_file", "arguments": {"path": "hello.py"}}},
            headers={"Accept": "text/event-stream"},
        )
        assert post_sse.status_code == 200
        assert "text/event-stream" in post_sse.headers["content-type"]
        assert "VALUE = 42" in post_sse.text


def test_docker_and_local_sandbox_security_and_timeouts(monkeypatch) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        cfg = SandboxConfig(
            backend="docker",
            docker_image="python:3.11-slim",
            memory_limit="256m",
            cpu_limit=0.5,
            network_mode="none",
            read_only_root=True,
            timeout_seconds=5,
            env_vars={"PORT": "24000", "MARL_AGENT_ID": "dev_0"},
        )
        docker_sbx = create_sandbox_backend(tmp_dir, cfg)
        assert isinstance(docker_sbx, DockerSandboxBackend)

        cmd_args = docker_sbx.build_docker_command("pytest -q")
        assert cmd_args[:3] == ["docker", "run", "--rm"]
        assert "--network" in cmd_args and "none" in cmd_args
        assert "--memory" in cmd_args and "256m" in cmd_args
        assert "--read-only" in cmd_args
        assert any(arg.endswith(":/workspace:rw") for arg in cmd_args)
        assert "PORT=24000" in cmd_args

        # Blocks host filesystem escape
        with pytest.raises(SandboxSecurityError):
            docker_sbx.build_docker_command("cat ../../etc/passwd")

        with pytest.raises(SandboxSecurityError):
            docker_sbx.build_docker_command("cat /etc/shadow")

        # Simulated docker timeout
        monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/docker" if name == "docker" else None)

        def fake_timeout(*args, **kwargs):
            raise subprocess.TimeoutExpired(cmd="docker", timeout=5)

        monkeypatch.setattr("subprocess.run", fake_timeout)
        res = docker_sbx.execute("sleep 60", timeout=5)
        assert res.timed_out is True
        assert res.returncode == 124
        assert res.backend_used == "docker"

        # LocalSandboxBackend also rejects escape through MCPServer
        local_sbx = LocalSandboxBackend(tmp_dir, SandboxConfig(backend="local", timeout_seconds=5))
        server = MCPServer(worktree_path=tmp_dir, agent_id="dev_0", task_id="T-SEC", sandbox_backend=local_sbx)
        esc = server.run_command("cat ../../secret.txt")
        assert esc.is_error
        assert "Sandbox violation" in esc.content


def test_worktree_hydration_and_external_agent_commands() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        repo_path = Path(tmp_dir) / "repo"
        _init_repo_with_failing_test(repo_path)

        # Untracked local assets that should hydrate into fresh worktrees
        (repo_path / ".env").write_text("API_KEY=local-dev\n", encoding="utf-8")
        (repo_path / "node_modules").mkdir()
        (repo_path / "node_modules" / "marker.txt").write_text("hydrated", encoding="utf-8")

        wt_mgr = GitWorktreeManager(
            repo_dir=str(repo_path),
            hydration_config=HydrationConfig(enabled=True),
        )
        info = wt_mgr.create_worktree("dev_0", "TASK-HYD")
        assert ".env" in info.hydrated_paths
        assert (Path(info.worktree_path) / ".env").read_text(encoding="utf-8") == "API_KEY=local-dev\n"
        assert "node_modules" in info.hydrated_paths
        assert (Path(info.worktree_path) / "node_modules" / "marker.txt").exists()
        wt_mgr.remove_worktree("dev_0", "TASK-HYD")

    # External CLI agent command builders
    for name in ("claude", "codex", "aider", "openhands"):
        adapter = ExternalAgentAdapter(ExternalAgentConfig(agent_name=name))
        cmd = adapter.build_command("Fix failing tests", target_files=["calc.py"])
        assert name in cmd
        assert "Fix failing tests" in cmd
