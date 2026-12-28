"""
High-Level Workspace Orchestrator for Parallel Sandboxed Agent Execution.

Coordinates Git worktrees, isolated port/DB resources, MCP tool servers,
and pre-merge conflict resolution across concurrent developer agents.
"""

from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from pathlib import Path
import os

from project_marl.workspace.worktree_manager import GitWorktreeManager, WorktreeInfo, HydrationConfig
from project_marl.workspace.resource_isolator import ResourceIsolator, WorkspaceResources
from project_marl.workspace.mcp_server import MCPServer
from project_marl.workspace.mcp_runner import MCPAgentRunner
from project_marl.workspace.sandbox_backend import SandboxConfig
from project_marl.workspace.llm_client import LLMClient
from project_marl.workspace.external_agents import ExternalAgentAdapter, ExternalAgentConfig
from project_marl.workspace.conflict_resolver import (
    ASTConflictResolver,
    ConflictReport,
    MergeOutcome,
)
from project_marl.core.logging import setup_logger

logger = setup_logger("workspace_orchestrator")


@dataclass
class SandboxedWorkspace:
    """Represents a fully provisioned, isolated physical execution environment for an agent."""
    agent_id: str
    task_id: str
    worktree: WorktreeInfo
    resources: WorkspaceResources
    mcp_server: MCPServer
    runner: MCPAgentRunner

    @property
    def worktree_path(self) -> str:
        return self.worktree.worktree_path

    @property
    def branch_name(self) -> str:
        return self.worktree.branch_name

    def to_env_dict(self) -> Dict[str, str]:
        env = self.resources.to_env_dict()
        env["WORKTREE_PATH"] = self.worktree_path
        env["GIT_BRANCH"] = self.branch_name
        return env


class WorkspaceOrchestrator:
    """
    Master orchestrator managing isolated Git worktrees, dynamic port/DB allocations,
    MCP tool servers, and automated conflict analysis across swarms of parallel agents.
    """

    def __init__(
        self,
        repo_dir: Optional[str] = None,
        worktree_root: Optional[str] = None,
        base_port: int = 12000,
        max_port: int = 25000,
        default_db_type: str = "sqlite",
        postgres_base_url: Optional[str] = None,
        sandbox_backend: str = "local",
        sandbox_config: Optional[SandboxConfig] = None,
        hydration_config: Optional[HydrationConfig] = None,
        llm_client: Optional[LLMClient] = None,
        external_agent: Optional[ExternalAgentAdapter] = None,
    ) -> None:
        self.worktree_mgr = GitWorktreeManager(
            repo_dir=repo_dir,
            worktree_root=worktree_root,
            hydration_config=hydration_config,
        )
        self.resource_isolator = ResourceIsolator(
            base_port=base_port,
            max_port=max_port,
            default_db_type=default_db_type,
            postgres_base_url=postgres_base_url,
        )
        self.conflict_resolver = ASTConflictResolver(repo_dir=repo_dir)
        self.sandbox_config = sandbox_config or SandboxConfig(backend=sandbox_backend)
        self.llm_client = llm_client
        self.external_agent = external_agent

        # Key: (agent_id, task_id) -> SandboxedWorkspace
        self._workspaces: Dict[Tuple[str, str], SandboxedWorkspace] = {}

    def provision_workspace(
        self,
        agent_id: str,
        task_id: str,
        base_branch: Optional[str] = None,
        execution_mode: int = 1,
        init_sql: Optional[str] = None,
    ) -> SandboxedWorkspace:
        """
        Creates an isolated Git worktree, allocates ports and database, and initializes MCP server.
        """
        key = (agent_id, task_id)
        if key in self._workspaces:
            return self._workspaces[key]

        # 1. Create Git Worktree
        worktree_info = self.worktree_mgr.create_worktree(
            agent_id=agent_id,
            task_id=task_id,
            base_branch=base_branch,
        )

        # 2. Allocate Ports & Isolated Database
        resources = self.resource_isolator.provision(
            agent_id=agent_id,
            task_id=task_id,
            worktree_path=worktree_info.worktree_path,
            init_sql=init_sql,
        )

        # 3. Initialize Sandboxed MCP Server and Runner with isolated env vars
        env_vars = dict(self.sandbox_config.env_vars)
        env_vars.update(resources.to_env_dict())
        per_ws_sandbox = SandboxConfig(
            backend=self.sandbox_config.backend,
            docker_image=self.sandbox_config.docker_image,
            memory_limit=self.sandbox_config.memory_limit,
            cpu_limit=self.sandbox_config.cpu_limit,
            network_mode=self.sandbox_config.network_mode,
            read_only_root=self.sandbox_config.read_only_root,
            timeout_seconds=self.sandbox_config.timeout_seconds,
            env_vars=env_vars,
        )
        mcp_server = MCPServer(
            worktree_path=worktree_info.worktree_path,
            agent_id=agent_id,
            task_id=task_id,
            sandbox_config=per_ws_sandbox,
        )
        runner = MCPAgentRunner(
            mcp_server=mcp_server,
            execution_mode=execution_mode,
            llm_client=self.llm_client,
            external_agent=self.external_agent,
        )

        workspace = SandboxedWorkspace(
            agent_id=agent_id,
            task_id=task_id,
            worktree=worktree_info,
            resources=resources,
            mcp_server=mcp_server,
            runner=runner,
        )
        self._workspaces[key] = workspace
        logger.info(
            "Provisioned sandboxed workspace for agent=%s task=%s at %s",
            agent_id,
            task_id,
            worktree_info.worktree_path,
        )
        return workspace

    def teardown_workspace(
        self,
        agent_id: str,
        task_id: str,
        merge: bool = False,
        target_branch: Optional[str] = None,
    ) -> bool:
        """
        Tears down the sandboxed workspace, releasing ports and database.
        Optionally merges the worktree branch into target_branch.
        """
        key = (agent_id, task_id)
        workspace = self._workspaces.pop(key, None)
        if not workspace:
            return False

        merge_success = True
        if merge:
            merge_success = self.worktree_mgr.merge_worktree_into_base(
                agent_id=agent_id,
                task_id=task_id,
                target_branch=target_branch,
            )

        # Release ports and database
        self.resource_isolator.release(agent_id, task_id)

        # Remove worktree directory and branch
        self.worktree_mgr.remove_worktree(agent_id, task_id, delete_branch=True)

        logger.info("Torn down workspace for agent=%s task=%s (merged=%s)", agent_id, task_id, merge)
        return merge_success

    def check_conflicts(
        self,
        agent_a: str,
        task_a: str,
        agent_b: str,
        task_b: str,
    ) -> ConflictReport:
        """
        Performs AST static analysis to detect code and symbol collisions between two active workspaces.
        """
        ws_a = self._workspaces.get((agent_a, task_a))
        ws_b = self._workspaces.get((agent_b, task_b))

        if not ws_a or not ws_b:
            raise ValueError("Both workspaces must be active to check conflicts.")

        return self.conflict_resolver.analyze_worktrees(
            worktree_a_path=ws_a.worktree_path,
            worktree_b_path=ws_b.worktree_path,
            branch_a_name=ws_a.branch_name,
            branch_b_name=ws_b.branch_name,
        )

    def pre_merge_check(
        self,
        agent_id: str,
        task_id: str,
        target_branch: Optional[str] = None,
    ) -> ConflictReport:
        """
        Mandatory pre-merge conflict gate checking the target workspace against:
            1. Concurrent active sibling workspaces.
            2. Commits landed on target_branch since the workspace branched.
        Returns the highest-severity ConflictReport found.
        """
        ws = self._workspaces.get((agent_id, task_id))
        if not ws:
            return ConflictReport(
                branch_a=f"{agent_id}/{task_id}",
                branch_b=target_branch or "main",
                has_file_collision=False,
                has_symbol_collision=False,
            )

        reports: List[ConflictReport] = []

        # 1. Check against all active sibling workspaces
        for (other_agent, other_task), other_ws in self._workspaces.items():
            if (other_agent, other_task) == (agent_id, task_id):
                continue
            reports.append(
                self.conflict_resolver.analyze_worktrees(
                    worktree_a_path=ws.worktree_path,
                    worktree_b_path=other_ws.worktree_path,
                    branch_a_name=ws.branch_name,
                    branch_b_name=other_ws.branch_name,
                )
            )

        # 2. Check against base branch commits since merge-base
        if self.worktree_mgr.is_git_repo():
            target = target_branch or ws.worktree.base_branch
            merge_base = self.worktree_mgr.get_merge_base(agent_id, task_id, target)
            if merge_base:
                ours_changed = set(self.worktree_mgr.get_changed_files_between(merge_base, ws.branch_name))
                theirs_changed = set(self.worktree_mgr.get_changed_files_between(merge_base, target))
                overlap = sorted(ours_changed & theirs_changed)
                if overlap:
                    base_map = {f: self.worktree_mgr.read_file_at_ref(merge_base, f) for f in overlap}
                    ours_map = {
                        f: (Path(ws.worktree_path) / f).read_text(encoding="utf-8", errors="replace")
                        if (Path(ws.worktree_path) / f).exists() else ""
                        for f in overlap
                    }
                    theirs_map = {f: self.worktree_mgr.read_file_at_ref(target, f) for f in overlap}
                    reports.append(
                        self.conflict_resolver.analyze_contents(
                            base_files=base_map,
                            ours_files=ours_map,
                            theirs_files=theirs_map,
                            branch_a_name=ws.branch_name,
                            branch_b_name=target,
                        )
                    )

        if not reports:
            return ConflictReport(
                branch_a=ws.branch_name,
                branch_b=target_branch or ws.worktree.base_branch,
                has_file_collision=False,
                has_symbol_collision=False,
            )

        # Return worst-case report
        reports.sort(key=lambda r: (r.conflict_risk_score, len(r.symbol_collisions)), reverse=True)
        return reports[0]

    def attempt_ast_auto_merge(
        self,
        agent_id: str,
        task_id: str,
        target_branch: Optional[str] = None,
        wiki_graph: Optional[Any] = None,
    ) -> MergeOutcome:
        """
        Attempts structural 3-way AST merge against target_branch for overlapping files
        and commits the reconciled tree into the worktree branch when clean.
        """
        ws = self._workspaces.get((agent_id, task_id))
        if not ws:
            return MergeOutcome(success=False, recommendation="WORKSPACE_NOT_FOUND")

        if not self.worktree_mgr.is_git_repo():
            return MergeOutcome(success=True, recommendation="SAFE_TO_MERGE")

        target = target_branch or ws.worktree.base_branch
        merge_base = self.worktree_mgr.get_merge_base(agent_id, task_id, target)
        if not merge_base:
            return MergeOutcome(success=True, recommendation="SAFE_TO_MERGE")

        ours_changed = set(self.worktree_mgr.get_changed_files_between(merge_base, ws.branch_name))
        theirs_changed = set(self.worktree_mgr.get_changed_files_between(merge_base, target))
        overlap = sorted(ours_changed & theirs_changed)

        if not overlap:
            return MergeOutcome(success=True, recommendation="SAFE_TO_MERGE")

        base_map = {f: self.worktree_mgr.read_file_at_ref(merge_base, f) for f in overlap}
        ours_map = {
            f: (Path(ws.worktree_path) / f).read_text(encoding="utf-8", errors="replace")
            if (Path(ws.worktree_path) / f).exists() else ""
            for f in overlap
        }
        theirs_map = {f: self.worktree_mgr.read_file_at_ref(target, f) for f in overlap}

        outcome = self.conflict_resolver.auto_merge_contents(
            base_files=base_map,
            ours_files=ours_map,
            theirs_files=theirs_map,
            wiki_graph=wiki_graph,
        )

        if outcome.success:
            # Write AST-merged files into worktree and merge target branch strategy cleanly
            for rel_path, content in outcome.merged_files.items():
                ws.mcp_server.write_file(rel_path, content)
            # Record merge parent cleanly with -s ours on target_branch if needed, or commit resolved content
            self.worktree_mgr._run_git(
                ["merge", "-s", "ours", target, "-m", f"AST auto-merge {target} into {ws.branch_name}"],
                cwd=Path(ws.worktree_path),
                check=False,
            )
            for rel_path, content in outcome.merged_files.items():
                ws.mcp_server.write_file(rel_path, content)
            self.worktree_mgr.commit_in_worktree(
                agent_id,
                task_id,
                f"chore(ast-merge): reconcile {len(outcome.merged_files)} file(s) with {target}",
            )

        return outcome

    def get_workspace(self, agent_id: str, task_id: str) -> Optional[SandboxedWorkspace]:
        return self._workspaces.get((agent_id, task_id))

    def list_active_workspaces(self) -> List[SandboxedWorkspace]:
        return list(self._workspaces.values())

    def teardown_all(self) -> int:
        """Tears down all active workspaces and releases all resources."""
        count = len(self._workspaces)
        keys = list(self._workspaces.keys())
        for agent_id, task_id in keys:
            self.teardown_workspace(agent_id, task_id, merge=False)
        self.worktree_mgr.teardown_all()
        self.resource_isolator.release_all()
        return count
