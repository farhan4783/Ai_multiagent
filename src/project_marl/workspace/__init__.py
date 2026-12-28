"""
Sandboxed Parallel Execution Workspace for Multi-Agent Coding Swarms.

Provides Git worktrees, dynamic port and ephemeral DB isolation, MCP tool servers,
and AST pre-merge conflict resolution.
"""

from project_marl.workspace.port_allocator import PortAllocator, PortAllocation
from project_marl.workspace.db_isolator import DatabaseIsolator, DBLease
from project_marl.workspace.resource_isolator import ResourceIsolator, WorkspaceResources
from project_marl.workspace.worktree_manager import GitWorktreeManager, WorktreeInfo, HydrationConfig
from project_marl.workspace.conflict_resolver import (
    ASTConflictResolver,
    ConflictReport,
    FileMergeResult,
    MergeOutcome,
    SymbolModification,
)
from project_marl.workspace.mcp_server import MCPServer, ToolResult, create_mcp_http_app
from project_marl.workspace.mcp_runner import MCPAgentRunner, ExecutionResult, MODE_MAX_TURNS
from project_marl.workspace.sandbox_backend import (
    SandboxBackend,
    SandboxConfig,
    SandboxCommandResult,
    SandboxSecurityError,
    LocalSandboxBackend,
    DockerSandboxBackend,
    E2BSandboxBackend,
    create_sandbox_backend,
)
from project_marl.workspace.external_agents import (
    ExternalAgentAdapter,
    ExternalAgentConfig,
    SUPPORTED_EXTERNAL_AGENTS,
)
from project_marl.workspace.orchestrator import (
    WorkspaceOrchestrator,
    SandboxedWorkspace,
)
from project_marl.workspace.llm_client import LLMClient, LLMConfig

__all__ = [
    "PortAllocator",
    "PortAllocation",
    "DatabaseIsolator",
    "DBLease",
    "ResourceIsolator",
    "WorkspaceResources",
    "GitWorktreeManager",
    "WorktreeInfo",
    "HydrationConfig",
    "ASTConflictResolver",
    "ConflictReport",
    "SymbolModification",
    "MCPServer",
    "ToolResult",
    "create_mcp_http_app",
    "MCPAgentRunner",
    "ExecutionResult",
    "MODE_MAX_TURNS",
    "SandboxBackend",
    "SandboxConfig",
    "SandboxCommandResult",
    "SandboxSecurityError",
    "LocalSandboxBackend",
    "DockerSandboxBackend",
    "E2BSandboxBackend",
    "create_sandbox_backend",
    "ExternalAgentAdapter",
    "ExternalAgentConfig",
    "SUPPORTED_EXTERNAL_AGENTS",
    "WorkspaceOrchestrator",
    "SandboxedWorkspace",
    "LLMClient",
    "LLMConfig",
]

