"""
Model Context Protocol (MCP) Agent Runner for Sandboxed Worktree Workspaces.

Executes automated developer agent actions driven by MARL Developer Agent policies
(Aggressive, Balanced, Conservative) over the MCPServer tool interface, supporting
both direct modifications and multi-turn ReAct tool-calling / external CLI agents.
"""

from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
import ast
import time

from project_marl.workspace.mcp_server import MCPServer, ToolResult
from project_marl.workspace.llm_client import LLMClient
from project_marl.workspace.external_agents import ExternalAgentAdapter
from project_marl.core.logging import setup_logger

logger = setup_logger("mcp_runner")

MODE_MAX_TURNS: Dict[int, int] = {
    0: 1,  # Aggressive: 1 pass
    1: 3,  # Balanced: up to 3 test-fix turns
    2: 5,  # Conservative: AST check + full tests + up to 5 turns
}


@dataclass
class ExecutionResult:
    """Outcome of an agent's execution within its sandboxed worktree."""
    success: bool
    agent_id: str
    task_id: str
    commit_sha: Optional[str] = None
    tests_passed: bool = True
    files_modified: List[str] = field(default_factory=list)
    logs: List[str] = field(default_factory=list)
    elapsed_seconds: float = 0.0
    turns_used: int = 1
    tool_trace: List[Dict[str, Any]] = field(default_factory=list)


class MCPAgentRunner:
    """
    Drives coding agent execution inside a sandboxed worktree via the MCP interface,
    adapting test rigor, repair turns, and commit cadence according to Developer Agent execution mode.
    """

    def __init__(
        self,
        mcp_server: MCPServer,
        execution_mode: int = 1,  # 0: Aggressive, 1: Balanced, 2: Conservative
        llm_client: Optional[LLMClient] = None,
        external_agent: Optional[ExternalAgentAdapter] = None,
    ) -> None:
        self.server = mcp_server
        self.execution_mode = execution_mode
        self.llm_client = llm_client
        self.external_agent = external_agent

    def run_agent_loop(
        self,
        task_title: str,
        task_description: str,
        target_files: List[str],
        test_path: Optional[str] = "tests",
        llm_client: Optional[LLMClient] = None,
        context_notes: str = "",
        max_turns: Optional[int] = None,
        commit_message: Optional[str] = None,
        auto_commit: bool = True,
    ) -> ExecutionResult:
        """
        Executes a multi-turn ReAct tool-calling coding loop over MCPServer:
            - Mode 0 (Aggressive): max 1 pass, skips tests if unspecified, commits immediately.
            - Mode 1 (Balanced): up to 3 tool/repair turns, runs tests and commits if green.
            - Mode 2 (Conservative): AST syntax guard + up to 5 tool/repair turns, rejects commit if tests fail.
        """
        start_time = time.time()
        logs: List[str] = []
        tool_trace: List[Dict[str, Any]] = []
        files_modified: List[str] = []
        tests_passed = True

        client = llm_client or self.llm_client or LLMClient()
        turn_budget = max_turns if max_turns is not None else MODE_MAX_TURNS.get(self.execution_mode, 3)

        # Optional external CLI coding agent delegation
        if self.external_agent is not None:
            prompt = (
                f"Task: {task_title}\nRequirements: {task_description}\n"
                f"Target files: {', '.join(target_files)}\n{context_notes}"
            )
            ext_res = self.external_agent.run(self.server, prompt=prompt, target_files=target_files)
            logs.append(f"External agent '{self.external_agent.config.agent_name}': {ext_res.content}")
            tool_trace.append({
                "turn": 1,
                "tool": f"external:{self.external_agent.config.agent_name}",
                "arguments": {"target_files": target_files},
                "is_error": ext_res.is_error,
                "output": ext_res.content,
            })
            if ext_res.is_error:
                return ExecutionResult(
                    success=False,
                    agent_id=self.server.agent_id,
                    task_id=self.server.task_id,
                    tests_passed=False,
                    logs=logs,
                    elapsed_seconds=time.time() - start_time,
                    turns_used=1,
                    tool_trace=tool_trace,
                )
            if test_path and self.execution_mode in (1, 2):
                t_res = self.server.run_tests(test_path)
                tests_passed = not t_res.is_error
                logs.append(t_res.content)
            commit_sha = self._commit_if_allowed(auto_commit, commit_message, tests_passed, logs)
            return ExecutionResult(
                success=(tests_passed or self.execution_mode != 2),
                agent_id=self.server.agent_id,
                task_id=self.server.task_id,
                commit_sha=commit_sha,
                tests_passed=tests_passed,
                files_modified=list(target_files),
                logs=logs,
                elapsed_seconds=time.time() - start_time,
                turns_used=1,
                tool_trace=tool_trace,
            )

        available_tools = self.server.list_tools()
        turns_used = 0
        # Allow enough inner tool actions per repair cycle (read + edit + test = ~3 actions/repair turn)
        max_tool_calls = max(turn_budget * 3, 2)

        for step_idx in range(max_tool_calls):
            plan = client.plan_tool_step(
                task_title=task_title,
                task_description=task_description,
                target_files=target_files,
                tool_history=tool_trace,
                available_tools=available_tools,
                context_notes=context_notes,
                test_path=test_path or "tests",
            )

            if plan.get("action") == "finish":
                logs.append(f"Agent finished: {plan.get('summary', '')}")
                break

            tool_name = str(plan.get("tool", ""))
            tool_args = dict(plan.get("arguments") or {})

            # Conservative mode pre-write AST syntax validation
            if self.execution_mode == 2 and tool_name == "write_file":
                fpath = str(tool_args.get("path", ""))
                content = str(tool_args.get("content", ""))
                if fpath.endswith(".py"):
                    try:
                        ast.parse(content)
                    except SyntaxError as exc:
                        logs.append(f"Pre-flight AST syntax error in {fpath}: {exc}")
                        tool_trace.append({
                            "turn": step_idx + 1,
                            "tool": tool_name,
                            "arguments": tool_args,
                            "is_error": True,
                            "output": f"SyntaxError: {exc}",
                        })
                        continue

            res = self.server.call_tool(tool_name, tool_args)
            if tool_name in ("write_file", "apply_patch") and not res.is_error:
                p = str(tool_args.get("path", ""))
                if p and p not in files_modified:
                    files_modified.append(p)
            if tool_name == "run_tests":
                turns_used += 1
                tests_passed = not res.is_error

            tool_trace.append({
                "turn": step_idx + 1,
                "tool": tool_name,
                "arguments": tool_args,
                "is_error": res.is_error,
                "output": res.content,
            })
            logs.append(f"[{tool_name}] error={res.is_error}: {res.content[:240]}")

            if tool_name == "run_tests" and not res.is_error:
                break
            if turns_used >= turn_budget:
                break

        # Ensure tests were run at least once in Balanced/Conservative modes if test_path exists
        if self.execution_mode in (1, 2) and test_path and turns_used == 0:
            t_res = self.server.run_tests(test_path)
            turns_used = 1
            tests_passed = not t_res.is_error
            tool_trace.append({
                "turn": len(tool_trace) + 1,
                "tool": "run_tests",
                "arguments": {"test_path": test_path},
                "is_error": t_res.is_error,
                "output": t_res.content,
            })
            logs.append(f"[run_tests] error={t_res.is_error}")

        if self.execution_mode == 2 and not tests_passed:
            return ExecutionResult(
                success=False,
                agent_id=self.server.agent_id,
                task_id=self.server.task_id,
                tests_passed=False,
                files_modified=files_modified,
                logs=logs,
                elapsed_seconds=time.time() - start_time,
                turns_used=max(turns_used, 1),
                tool_trace=tool_trace,
            )

        commit_sha = self._commit_if_allowed(auto_commit, commit_message, tests_passed, logs)
        return ExecutionResult(
            success=True,
            agent_id=self.server.agent_id,
            task_id=self.server.task_id,
            commit_sha=commit_sha,
            tests_passed=tests_passed,
            files_modified=files_modified,
            logs=logs,
            elapsed_seconds=time.time() - start_time,
            turns_used=max(turns_used, 1),
            tool_trace=tool_trace,
        )

    def _commit_if_allowed(
        self,
        auto_commit: bool,
        commit_message: Optional[str],
        tests_passed: bool,
        logs: List[str],
    ) -> Optional[str]:
        if not auto_commit:
            return None
        if self.execution_mode == 2 and not tests_passed:
            return None
        msg = commit_message or f"Agent {self.server.agent_id} completed {self.server.task_id}"
        commit_res = self.server.git_commit(msg)
        logs.append(f"Git commit output: {commit_res.content}")

        diff_res = self.server.run_command("git rev-parse HEAD")
        if not diff_res.is_error and diff_res.content.strip():
            rev_lines = [line.strip() for line in diff_res.content.splitlines() if line.strip()]
            return rev_lines[-1] if rev_lines else None
        return None

    def apply_code_modifications(
        self,
        modifications: Dict[str, str],
        commit_message: Optional[str] = None,
        test_path: Optional[str] = None,
    ) -> ExecutionResult:
        """
        Executes code modifications within the worktree sandbox according to mode:
            - Mode 0 (Aggressive): writes all files, skips tests, commits immediately.
            - Mode 1 (Balanced): writes files, runs targeted tests, commits if tests pass.
            - Mode 2 (Conservative): verifies AST syntax, writes files, runs full tests, commits if green.

        Args:
            modifications: Dict mapping relative file paths to new file content.
            commit_message: Optional commit message for the git commit.
            test_path: Optional path to test suite.

        Returns:
            ExecutionResult containing outcome, modified files, and logs.
        """
        start_time = time.time()
        logs: List[str] = []
        files_modified: List[str] = []
        tests_passed = True
        commit_sha: Optional[str] = None

        logs.append(f"Starting execution in mode {self.execution_mode} for task {self.server.task_id}")

        # Conservative mode preflight AST validation
        if self.execution_mode == 2:
            for file_path, content in modifications.items():
                if file_path.endswith(".py"):
                    try:
                        import ast
                        ast.parse(content)
                        logs.append(f"Pre-flight AST validation passed for {file_path}")
                    except SyntaxError as e:
                        logs.append(f"Pre-flight AST syntax error in {file_path}: {e}")
                        return ExecutionResult(
                            success=False,
                            agent_id=self.server.agent_id,
                            task_id=self.server.task_id,
                            tests_passed=False,
                            logs=logs,
                            elapsed_seconds=time.time() - start_time,
                        )

        # 1. Write modified files via MCP
        for file_path, content in modifications.items():
            res = self.server.write_file(file_path, content)
            if res.is_error:
                logs.append(f"Failed to write {file_path}: {res.content}")
                return ExecutionResult(
                    success=False,
                    agent_id=self.server.agent_id,
                    task_id=self.server.task_id,
                    tests_passed=False,
                    files_modified=files_modified,
                    logs=logs,
                    elapsed_seconds=time.time() - start_time,
                )
            files_modified.append(file_path)
            logs.append(f"Wrote file {file_path}")

        # 2. Run Tests if not Aggressive mode (Mode 1 & 2)
        if self.execution_mode in (1, 2) and test_path:
            test_res = self.server.run_tests(test_path)
            logs.append(f"Ran tests:\n{test_res.content}")
            if test_res.is_error:
                tests_passed = False
                logs.append("Unit tests failed in sandbox.")
                if self.execution_mode == 2:
                    # Conservative mode rejects commit on test failure
                    return ExecutionResult(
                        success=False,
                        agent_id=self.server.agent_id,
                        task_id=self.server.task_id,
                        tests_passed=False,
                        files_modified=files_modified,
                        logs=logs,
                        elapsed_seconds=time.time() - start_time,
                    )

        # 3. Create Git commit
        msg = commit_message or f"Agent {self.server.agent_id} completed {self.server.task_id}"
        commit_res = self.server.git_commit(msg)
        logs.append(f"Git commit output: {commit_res.content}")

        # Extract commit hash
        diff_res = self.server.run_command("git rev-parse HEAD")
        if not diff_res.is_error and diff_res.content.strip():
            rev_lines = [line.strip() for line in diff_res.content.splitlines() if line.strip()]
            commit_sha = rev_lines[-1] if rev_lines else None

        elapsed = time.time() - start_time
        return ExecutionResult(
            success=True,
            agent_id=self.server.agent_id,
            task_id=self.server.task_id,
            commit_sha=commit_sha,
            tests_passed=tests_passed,
            files_modified=files_modified,
            logs=logs,
            elapsed_seconds=elapsed,
        )
