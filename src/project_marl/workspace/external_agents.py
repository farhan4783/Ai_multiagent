"""
External CLI Coding Agent Adapter (Claude Code, Codex CLI, Aider, OpenHands).

Allows MCPAgentRunner to delegate worktree implementation tasks to external
autonomous CLI agents running inside the configured SandboxBackend.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import shlex
import shutil

from project_marl.workspace.mcp_server import MCPServer, ToolResult
from project_marl.core.logging import setup_logger

logger = setup_logger("external_agents")


SUPPORTED_EXTERNAL_AGENTS: Dict[str, str] = {
    "claude": "claude",
    "codex": "codex",
    "aider": "aider",
    "openhands": "openhands",
}


@dataclass
class ExternalAgentConfig:
    """Configuration for spawning an external CLI coding agent inside a worktree."""
    agent_name: str = "claude"  # "claude", "codex", "aider", "openhands"
    model: Optional[str] = None
    extra_args: List[str] = field(default_factory=list)
    timeout_seconds: int = 180


class ExternalAgentAdapter:
    """Executes external CLI coding agents inside a sandboxed MCPServer worktree."""

    def __init__(self, config: Optional[ExternalAgentConfig] = None) -> None:
        self.config = config or ExternalAgentConfig()

    def is_available(self, agent_name: Optional[str] = None) -> bool:
        name = (agent_name or self.config.agent_name).lower()
        binary = SUPPORTED_EXTERNAL_AGENTS.get(name, name)
        return shutil.which(binary) is not None

    def build_command(self, prompt: str, target_files: Optional[List[str]] = None) -> str:
        """Builds the CLI command string for the selected external agent."""
        name = self.config.agent_name.lower()
        q_prompt = shlex.quote(prompt)
        files = target_files or []
        extra = " ".join(shlex.quote(a) for a in self.config.extra_args)

        if name == "claude":
            cmd = f"claude -p {q_prompt} --output-format json"
        elif name == "codex":
            cmd = f"codex exec {q_prompt}"
        elif name == "aider":
            file_flags = " ".join(shlex.quote(f) for f in files)
            cmd = f"aider --yes --message {q_prompt} {file_flags}".strip()
        elif name == "openhands":
            cmd = f"openhands -t {q_prompt}"
        else:
            raise ValueError(f"Unsupported external agent: {self.config.agent_name}")

        if self.config.model and name in ("aider", "claude", "codex"):
            cmd = f"{cmd} --model {shlex.quote(self.config.model)}"
        if extra:
            cmd = f"{cmd} {extra}"
        return cmd

    def run(
        self,
        mcp_server: MCPServer,
        prompt: str,
        target_files: Optional[List[str]] = None,
    ) -> ToolResult:
        """Executes the external agent inside the sandboxed MCPServer worktree."""
        if not self.is_available():
            return ToolResult(
                content=f"External CLI agent '{self.config.agent_name}' is not installed on PATH.",
                is_error=True,
            )

        cmd = self.build_command(prompt=prompt, target_files=target_files)
        logger.info("Running external coding agent %s in %s", self.config.agent_name, mcp_server.worktree_path)
        return mcp_server.run_command(cmd, timeout=self.config.timeout_seconds)
