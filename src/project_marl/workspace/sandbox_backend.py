"""
Sandboxed Command Execution Backends (Local, Docker Container, and E2B MicroVM).

Enforces path containment, resource caps (CPU/memory), network isolation,
and command timeouts when coding agents execute shell commands or test suites.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
import os
import re
import shlex
import shutil
import subprocess
from typing import Dict, List, Optional

from project_marl.core.logging import setup_logger

logger = setup_logger("sandbox_backend")


@dataclass
class SandboxConfig:
    """Configuration for sandboxed command execution."""
    backend: str = "local"  # "local", "docker", "e2b"
    docker_image: str = "python:3.11-slim"
    memory_limit: str = "512m"
    cpu_limit: float = 1.0
    network_mode: str = "none"
    read_only_root: bool = False
    timeout_seconds: int = 60
    env_vars: Dict[str, str] = field(default_factory=dict)


@dataclass
class SandboxCommandResult:
    """Outcome of executing a command inside a sandbox backend."""
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    backend_used: str = "local"
    command_executed: str = ""


class SandboxSecurityError(PermissionError):
    """Raised when a command attempts to escape the worktree sandbox boundary."""


def validate_command_containment(command: str, worktree_path: Path) -> None:
    """
    Validates that a command does not contain obvious host-filesystem escape
    patterns outside the mounted worktree directory.
    """
    # Reject parent directory traversal escaping above worktree
    if re.search(r"(^|[\s'\"=/\\])\.\.[/\\]\.\.", command):
        raise SandboxSecurityError(
            f"Sandbox violation: command attempts parent directory escape: {command}"
        )

    # Check absolute POSIX/Windows paths embedded in command arguments
    win_paths = re.findall(r"[A-Za-z]:[/\\][^\s'\"]+", command)
    resolved_root = worktree_path.resolve()
    for raw_p in win_paths:
        try:
            candidate = Path(raw_p).resolve()
            candidate.relative_to(resolved_root)
        except ValueError:
            # Allow Python interpreter path when explicitly invoking current python
            if raw_p.lower().endswith("python.exe") or "pythoncore" in raw_p.lower():
                continue
            raise SandboxSecurityError(
                f"Sandbox violation: path '{raw_p}' escapes worktree '{resolved_root}'"
            )

    posix_paths = re.findall(r"(?:^|\s)(/(?:etc|root|var|home|usr|opt|tmp|mnt|proc|sys)[^\s'\"]*)", command)
    for raw_p in posix_paths:
        # Inside docker /workspace is allowed; host root paths are blocked
        if raw_p.startswith("/workspace"):
            continue
        try:
            Path(raw_p).resolve().relative_to(resolved_root)
        except ValueError:
            raise SandboxSecurityError(
                f"Sandbox violation: host path '{raw_p}' escapes worktree '{resolved_root}'"
            )


class SandboxBackend(ABC):
    """Abstract base class for worktree command execution backends."""

    def __init__(self, worktree_path: str, config: Optional[SandboxConfig] = None) -> None:
        self.worktree_path = Path(worktree_path).resolve()
        self.config = config or SandboxConfig()

    @abstractmethod
    def execute(self, command: str, timeout: Optional[int] = None) -> SandboxCommandResult:
        """Executes a shell command within the sandboxed worktree."""


class LocalSandboxBackend(SandboxBackend):
    """Executes commands directly inside the worktree directory with containment checks."""

    def execute(self, command: str, timeout: Optional[int] = None) -> SandboxCommandResult:
        validate_command_containment(command, self.worktree_path)
        effective_timeout = timeout or self.config.timeout_seconds
        env = os.environ.copy()
        env.update(self.config.env_vars)

        try:
            res = subprocess.run(
                command,
                shell=True,
                cwd=str(self.worktree_path),
                env=env,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                encoding="utf-8",
                errors="replace",
                stdin=subprocess.DEVNULL,
            )
            return SandboxCommandResult(
                returncode=res.returncode,
                stdout=res.stdout,
                stderr=res.stderr,
                timed_out=False,
                backend_used="local",
                command_executed=command,
            )
        except subprocess.TimeoutExpired as e:
            return SandboxCommandResult(
                returncode=124,
                stdout=e.stdout.decode("utf-8", errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or ""),
                stderr=f"Command timed out after {effective_timeout} seconds",
                timed_out=True,
                backend_used="local",
                command_executed=command,
            )


class DockerSandboxBackend(SandboxBackend):
    """
    Executes commands inside an ephemeral Docker container mounting ONLY
    the agent's isolated worktree at /workspace with CPU/RAM/network caps.
    """

    def is_available(self) -> bool:
        return shutil.which("docker") is not None

    def build_docker_command(self, command: str) -> List[str]:
        """Constructs the hardened `docker run` argument vector."""
        validate_command_containment(command, self.worktree_path)

        cmd: List[str] = [
            "docker", "run", "--rm",
            "--workdir", "/workspace",
            "-v", f"{self.worktree_path}:/workspace:rw",
            "--memory", self.config.memory_limit,
            "--cpus", str(self.config.cpu_limit),
            "--network", self.config.network_mode,
            "--security-opt", "no-new-privileges",
        ]

        if self.config.read_only_root:
            cmd.extend(["--read-only", "--tmpfs", "/tmp:rw,size=128m"])

        for k, v in sorted(self.config.env_vars.items()):
            cmd.extend(["-e", f"{k}={v}"])

        cmd.extend([self.config.docker_image, "sh", "-c", command])
        return cmd

    def execute(self, command: str, timeout: Optional[int] = None) -> SandboxCommandResult:
        effective_timeout = timeout or self.config.timeout_seconds
        docker_cmd = self.build_docker_command(command)

        if not self.is_available():
            raise RuntimeError(
                "Docker CLI is not available on PATH. Switch sandbox backend to 'local' or install Docker."
            )

        try:
            res = subprocess.run(
                docker_cmd,
                capture_output=True,
                text=True,
                timeout=effective_timeout,
                encoding="utf-8",
                errors="replace",
                stdin=subprocess.DEVNULL,
            )
            return SandboxCommandResult(
                returncode=res.returncode,
                stdout=res.stdout,
                stderr=res.stderr,
                timed_out=False,
                backend_used="docker",
                command_executed=" ".join(shlex.quote(c) for c in docker_cmd),
            )
        except subprocess.TimeoutExpired:
            return SandboxCommandResult(
                returncode=124,
                stdout="",
                stderr=f"Docker container command timed out after {effective_timeout} seconds",
                timed_out=True,
                backend_used="docker",
                command_executed=" ".join(shlex.quote(c) for c in docker_cmd),
            )


class E2BSandboxBackend(SandboxBackend):
    """
    Executes commands inside an isolated E2B cloud microVM sandbox (optional dependency).
    """

    def is_available(self) -> bool:
        try:
            import e2b_code_interpreter  # noqa: F401
            return bool(os.getenv("E2B_API_KEY"))
        except ImportError:
            try:
                import e2b  # noqa: F401
                return bool(os.getenv("E2B_API_KEY"))
            except ImportError:
                return False

    def execute(self, command: str, timeout: Optional[int] = None) -> SandboxCommandResult:
        validate_command_containment(command, self.worktree_path)
        effective_timeout = timeout or self.config.timeout_seconds

        try:
            from e2b import Sandbox  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "E2B SDK is not installed (`pip install e2b`). Use 'local' or 'docker' sandbox backend."
            ) from exc

        with Sandbox(timeout=effective_timeout) as sbx:
            proc = sbx.commands.run(command, timeout=effective_timeout, envs=self.config.env_vars)
            return SandboxCommandResult(
                returncode=int(getattr(proc, "exit_code", 0)),
                stdout=str(getattr(proc, "stdout", "")),
                stderr=str(getattr(proc, "stderr", "")),
                timed_out=False,
                backend_used="e2b",
                command_executed=command,
            )


def create_sandbox_backend(
    worktree_path: str,
    config: Optional[SandboxConfig] = None,
) -> SandboxBackend:
    """Factory creating the requested sandbox execution backend."""
    cfg = config or SandboxConfig()
    backend_name = (cfg.backend or "local").lower()

    if backend_name == "local":
        return LocalSandboxBackend(worktree_path, cfg)
    if backend_name == "docker":
        return DockerSandboxBackend(worktree_path, cfg)
    if backend_name == "e2b":
        return E2BSandboxBackend(worktree_path, cfg)
    raise ValueError(f"Unsupported sandbox backend: {cfg.backend}")
