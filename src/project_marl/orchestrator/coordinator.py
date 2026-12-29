"""
Autonomous End-to-End Project Orchestrator & Coordinator.

Wires all subsystems into a unified production pipeline:
    1. Multi-modal Codebase & Task Ingestion (AST, Git co-churn, AON DAG).
    2. Dynamic Spatiotemporal Graph Construction G_t = (V_t, E_t, X_t, W_t).
    3. STGAT Predictive Engine (attention weights α_ij^t, delay μ, σ², fragility).
    4. CTDE MARL Swarm (SchedulingAgent, RiskAgent, DeveloperAgents, PMAgent).
    5. Sandboxed Parallel Workspaces (Git worktrees, port/DB isolation, MCP tools).
    6. Pre-merge AST Conflict Analysis and automated branch merging.
    7. PromptQL Shared Context Memory (Vector RAG, interface drift alerts).
    8. Human-in-the-Loop Interventions & Real-time Telemetry Streaming.
"""

from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
from pathlib import Path
import os
import time
import json
import numpy as np
import torch

from project_marl.core.constants import (
    ExecutionStatus,
    EdgeType,
    AgentRole,
    ActionType,
    DEFAULT_FEATURE_DIM,
)
from project_marl.core.schemas import (
    TaskNode,
    CodebaseModuleNode,
    DependencyEdge,
    ProjectGraphState,
    AgentState,
    SchedulingAction,
)
from project_marl.graph.builder import ProjectGraphBuilder
from project_marl.graph.aon_builder import AONGraphBuilder
from project_marl.graph.repo_map import RepoMapGenerator
from project_marl.models.stgat import STGATModel
from project_marl.sim.project_env import ProjectSchedulingEnv, PM_WEIGHT_PRESETS
from project_marl.agents.policies import MultiAgentActorSwarm
from project_marl.agents.critics import CentralizedCritic
from project_marl.agents.mappo import load_swarm_and_critic_from_checkpoint
from project_marl.orchestrator.marl_adapter import (
    CoordinatorObsAdapter,
    MARLStepDecision,
    PM_PRESET_NAMES,
    DEV_MODE_NAMES,
)
from project_marl.orchestrator.calibration import (
    OnlineExperienceBuffer,
    MARLTransitionRecord,
    STGATOutcomeRecord,
    TelemetryCalibrator,
)
from project_marl.workspace.orchestrator import WorkspaceOrchestrator, SandboxedWorkspace
from project_marl.workspace.llm_client import LLMClient
from project_marl.workspace.external_agents import ExternalAgentAdapter, ExternalAgentConfig
from project_marl.memory.vector_store import VectorStore, EmbeddingEngine
from project_marl.memory.wiki_graph import WikiGraph, InterfaceDriftEvent
from project_marl.memory.rag_service import RAGService, ContextQuery
from project_marl.memory.context_injector import SemanticContextInjector
from project_marl.integrations.issue_sync import IssueRecord, IssueGraphImporter
from project_marl.core.logging import setup_logger

logger = setup_logger("orchestrator_coordinator")


@dataclass
class OrchestratorConfig:
    """Configuration settings for the AutonomousProjectCoordinator."""
    project_id: str = "stgat-marl-system"
    repo_dir: str = "."
    worktree_root: Optional[str] = None
    num_developers: int = 3
    max_tasks: int = 20
    max_modules: int = 15
    temporal_window: int = 3
    stgat_checkpoint: Optional[str] = "checkpoints/best_stgat.pt"
    marl_checkpoint: Optional[str] = "checkpoints/mappo_latest.pt"
    base_port: int = 24000
    max_port: int = 30000
    default_db_type: str = "sqlite"
    auto_merge_on_complete: bool = True
    sandbox_backend: str = "local"  # "local", "docker", "e2b"
    use_agent_loop: bool = False
    external_agent: Optional[str] = None
    auto_resolve_ast_conflicts: bool = True
    policy_mode: str = "mappo"  # "mappo" or "heuristic"
    deterministic_policy: bool = True
    semantic_dim: int = 16
    enable_experience_recording: bool = True
    seed: int = 42


class AutonomousProjectCoordinator:
    """
    Master Autonomous Orchestration Engine executing the continuous closed-loop:
        Ingest -> Build Graph -> STGAT Forecast -> MARL Dispatch -> Execute Sandboxes -> Feedback Telemetry
    """

    def __init__(self, config: Optional[OrchestratorConfig] = None) -> None:
        self.config = config or OrchestratorConfig()
        self.repo_dir = Path(self.config.repo_dir).resolve()
        self.current_step: int = 0
        self.is_running: bool = False

        # 1. Graph builder
        self.graph_builder = ProjectGraphBuilder(
            project_id=self.config.project_id,
            feature_dim=DEFAULT_FEATURE_DIM,
        )

        # 2. Predictive STGAT model
        self.stgat_model: Optional[STGATModel] = None
        self.feature_history: List[torch.Tensor] = []

        # 3. MARL Swarm policies & simulation environment
        self.marl_swarm: Optional[MultiAgentActorSwarm] = None
        self.env: Optional[ProjectSchedulingEnv] = None

        # 4. Physical Sandboxed Workspace Orchestrator
        self.llm_client = LLMClient()
        ext_adapter = (
            ExternalAgentAdapter(ExternalAgentConfig(agent_name=self.config.external_agent))
            if self.config.external_agent
            else None
        )
        self.workspace_orchestrator = WorkspaceOrchestrator(
            repo_dir=str(self.repo_dir),
            worktree_root=self.config.worktree_root,
            base_port=self.config.base_port,
            max_port=self.config.max_port,
            default_db_type=self.config.default_db_type,
            sandbox_backend=self.config.sandbox_backend,
            llm_client=self.llm_client,
            external_agent=ext_adapter,
        )

        # 5. Shared Context Wiki & RAG Memory
        self.vector_store = VectorStore(
            embedding_engine=EmbeddingEngine.create_best_available(dim=64)
        )
        self.wiki_graph = WikiGraph()
        self.rag_service = RAGService(self.vector_store, self.wiki_graph)
        self.context_injector = SemanticContextInjector(
            self.vector_store,
            self.wiki_graph,
            self.rag_service,
            semantic_dim=self.config.semantic_dim,
        )
        self.graph_builder.set_context_injector(self.context_injector)

        # 6. Active Agent States, MARL Policy State & Telemetry
        self.centralized_critic: Optional[CentralizedCritic] = None
        self.obs_adapter: Optional[CoordinatorObsAdapter] = None
        self.experience_buffer = OnlineExperienceBuffer()
        self.calibrator = TelemetryCalibrator()

        self.agent_states: Dict[str, AgentState] = {}
        self.telemetry_history: List[Dict[str, Any]] = []
        self.callbacks: List[Callable[[Dict[str, Any]], None]] = []

        # 7. Predictions, Policy Tracking & Cache
        self.latest_predictions: Dict[str, Any] = {}
        self.latest_semantic_x: Optional[torch.Tensor] = None
        self.latest_marl_decisions: Dict[str, Any] = {}
        self.active_tasks_dispatched: Dict[str, str] = {}  # task_id -> agent_id
        self.task_buffers: Dict[str, float] = {}
        self.task_initial_estimates: Dict[str, float] = {}
        self.task_context_notes: Dict[str, str] = {}
        self.task_conflict_risks: Dict[str, float] = {}
        self.pending_conflict_reports: Dict[str, Dict[str, Any]] = {}
        self.repo_map_cache: str = ""
        self.dev_modes: Dict[str, int] = {}
        self.dev_tasks_completed: Dict[str, int] = {}
        self.dev_recent_fails: Dict[str, float] = {}
        self.active_pm_preset: int = 1
        self.active_pm_preset_name: str = PM_PRESET_NAMES[1]
        self.active_reward_weights: List[float] = PM_WEIGHT_PRESETS[1].tolist()
        self.total_conflicts: int = 0
        self.total_tests_passed: int = 0
        self.total_regressions: int = 0

        self._initialize_agent_states()
        self._load_models_if_available()

    def _initialize_agent_states(self) -> None:
        """Initializes state tracking for all swarm agents."""
        self.agent_states["scheduling_agent"] = AgentState(
            agent_id="scheduling_agent",
            role=AgentRole.SCHEDULING,
            skills=["dispatch", "cpm"],
        )
        self.agent_states["risk_agent"] = AgentState(
            agent_id="risk_agent",
            role=AgentRole.RISK,
            skills=["buffer_injection", "preflight_test"],
        )
        self.agent_states["pm_agent"] = AgentState(
            agent_id="pm_agent",
            role=AgentRole.PM_COORDINATOR,
            skills=["reward_arbitration"],
        )
        for m in range(self.config.num_developers):
            dev_id = f"developer_agent_{m}"
            self.agent_states[dev_id] = AgentState(
                agent_id=dev_id,
                role=AgentRole.DEVELOPER,
                skills=["python", "ast", "testing"],
            )
            self.dev_modes[dev_id] = 1
            self.dev_tasks_completed[dev_id] = 0
            self.dev_recent_fails[dev_id] = 0.0

    def _load_models_if_available(self) -> None:
        """Loads checkpointed STGAT and CTDE MARL weights if present on disk."""
        # 1. Load STGAT with semantic projection adapter
        stgat_path = Path(self.config.stgat_checkpoint) if self.config.stgat_checkpoint else None
        if stgat_path and stgat_path.exists():
            try:
                self.stgat_model = STGATModel(
                    node_feature_dim=DEFAULT_FEATURE_DIM,
                    spatial_hidden=24,
                    spatial_output=48,
                    spatial_layers=2,
                    spatial_heads=4,
                    edge_dim=1,
                    temporal_hidden=48,
                    temporal_output=48,
                    temporal_backend="lstm",
                    temporal_layers=2,
                    dropout=0.0,
                    semantic_dim=self.config.semantic_dim,
                )
                ckpt = torch.load(str(stgat_path), map_location="cpu")
                state_dict = ckpt.get("model_state_dict", ckpt)
                self.stgat_model.load_state_dict(state_dict, strict=False)
                self.stgat_model.eval()
                logger.info("Loaded STGAT model from %s (semantic_dim=%d)", stgat_path, self.config.semantic_dim)
            except Exception as e:
                logger.warning("Failed to load STGAT checkpoint: %s. Using initialized model.", e)

        # Fallback STGAT model if checkpoint absent
        if self.stgat_model is None:
            self.stgat_model = STGATModel(
                node_feature_dim=DEFAULT_FEATURE_DIM,
                spatial_hidden=24,
                spatial_output=48,
                edge_dim=1,
                temporal_output=48,
                semantic_dim=self.config.semantic_dim,
            )
            self.stgat_model.eval()

        # 2. Load CTDE MAPPO Swarm & Centralized Critic
        marl_path = Path(self.config.marl_checkpoint) if self.config.marl_checkpoint else None
        if marl_path and marl_path.exists():
            try:
                swarm, critic, ckpt_cfg = load_swarm_and_critic_from_checkpoint(
                    str(marl_path), device="cpu"
                )
                swarm.eval()
                critic.eval()
                self.marl_swarm = swarm
                self.centralized_critic = critic
                self.obs_adapter = CoordinatorObsAdapter(
                    model_max_tasks=int(ckpt_cfg["max_tasks"]),
                    model_num_devs=int(ckpt_cfg["num_developers"]),
                )
                logger.info(
                    "Loaded CTDE MARL swarm from %s (max_tasks=%d, num_devs=%d)",
                    marl_path,
                    ckpt_cfg["max_tasks"],
                    ckpt_cfg["num_developers"],
                )
            except Exception as e:
                logger.warning("Failed to load MARL checkpoint: %s. Using initialized swarm.", e)

        if self.marl_swarm is None:
            adapter = CoordinatorObsAdapter(
                model_max_tasks=self.config.max_tasks,
                model_num_devs=self.config.num_developers,
            )
            self.marl_swarm = MultiAgentActorSwarm(
                sched_obs_dim=adapter.sched_obs_dim,
                risk_obs_dim=adapter.risk_obs_dim,
                dev_obs_dim=adapter.dev_obs_dim,
                pm_obs_dim=adapter.pm_obs_dim,
                num_developers=self.config.num_developers,
                max_tasks=self.config.max_tasks,
                share_dev_params=True,
            )
            self.marl_swarm.eval()
            self.centralized_critic = CentralizedCritic(state_dim=adapter.state_dim)
            self.centralized_critic.eval()
            self.obs_adapter = adapter

    def register_callback(self, callback: Callable[[Dict[str, Any]], None]) -> None:
        """Registers a listener callback for real-time telemetry events."""
        self.callbacks.append(callback)

    def emit_telemetry(self, event_type: str, data: Dict[str, Any]) -> None:
        """Emits an event to all registered listeners and saves to history."""
        payload = {
            "timestamp": time.time(),
            "step": self.current_step,
            "event_type": event_type,
            "data": data,
        }
        self.telemetry_history.append(payload)
        for cb in self.callbacks:
            try:
                cb(payload)
            except Exception as e:
                logger.debug("Telemetry callback error: %s", e)

    def ingest_project(
        self,
        tasks: Optional[List[TaskNode]] = None,
        analyze_code: bool = True,
        max_commits: int = 100,
    ) -> ProjectGraphState:
        """
        Ingests project tasks and codebase structure into unified spatiotemporal graph.
        """
        if tasks:
            self.graph_builder.set_tasks(tasks)
            for t in tasks:
                self.task_initial_estimates[t.task_id] = float(t.estimated_duration)
                self.task_buffers.setdefault(t.task_id, 0.0)

        if analyze_code and self.repo_dir.exists():
            try:
                self.graph_builder.analyze_codebase(str(self.repo_dir), max_commits=max_commits)
            except Exception as e:
                logger.warning("Codebase analysis warning: %s", e)

        state = self.graph_builder.build_unified_graph()
        if self.graph_builder.modules:
            repo_map_gen = RepoMapGenerator(
                analyzer=self.graph_builder.ast_analyzer,
                modules=self.graph_builder.modules,
                edges=self.graph_builder.edges,
            )
            self.repo_map_cache = repo_map_gen.generate_repo_map(max_tokens=600)
        self._record_feature_snapshot()
        self.compute_stgat_predictions()

        self.emit_telemetry("PROJECT_INGESTED", {
            "num_tasks": len(self.graph_builder.tasks),
            "num_modules": len(self.graph_builder.modules),
            "num_edges": len(self.graph_builder.edges),
            "makespan": state.project_makespan,
            "critical_path": state.critical_path,
        })
        return state

    def ingest_external_issues(
        self,
        issues: List[IssueRecord],
        analyze_code: bool = False,
    ) -> ProjectGraphState:
        """Converts GitHub/Linear IssueRecords into AON TaskNodes and ingests into the project graph."""
        importer = IssueGraphImporter(
            wiki_graph=self.wiki_graph,
            rag_service=self.rag_service,
            known_modules=list(self.graph_builder.modules.keys()),
        )
        tasks = importer.import_issues(issues)
        state = self.ingest_project(tasks=tasks, analyze_code=analyze_code)
        self.emit_telemetry("EXTERNAL_ISSUES_INGESTED", {
            "count": len(tasks),
            "task_ids": [t.task_id for t in tasks],
        })
        return state

    def record_pr_ci_outcome(
        self,
        task_id: str,
        pr_number: int,
        ci_status: str,
        summary: str = "",
        module_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Records PR merge & CI status in bitemporal WikiGraph and VectorStore memory."""
        task = self.graph_builder.tasks.get(task_id)
        mods = module_ids if module_ids is not None else (task.impacted_modules if task else [])
        pr_node = self.wiki_graph.record_pr_outcome(
            task_id=task_id,
            module_ids=mods,
            pr_number=pr_number,
            ci_status=ci_status,
            summary=summary or f"PR #{pr_number} CI={ci_status}",
        )
        self.vector_store.add_document(
            doc_id=f"pr_{pr_number}_{task_id}",
            text=f"PR #{pr_number} for {task_id} finished with CI status {ci_status}. {summary}",
            metadata={"task_id": task_id, "pr_number": pr_number, "ci_status": ci_status},
        )
        payload = {
            "pr_node_id": pr_node.node_id,
            "task_id": task_id,
            "pr_number": pr_number,
            "ci_status": ci_status,
            "module_ids": mods,
        }
        self.emit_telemetry("PR_CI_RECORDED", payload)
        return payload

    def _record_feature_snapshot(self) -> None:
        """Records current node feature tensor snapshot for temporal modeling."""
        tensors = self.graph_builder.to_tensors()
        x_tensor = torch.from_numpy(tensors["x"]).float()
        if self.feature_history and self.feature_history[-1].size(0) != x_tensor.size(0):
            self.feature_history.clear()
        self.feature_history.append(x_tensor)
        if len(self.feature_history) > self.config.temporal_window:
            self.feature_history.pop(0)

    def compute_stgat_predictions(self) -> Dict[str, Any]:
        """
        Executes STGAT forward inference to predict task delays, critical path logits,
        global makespan, structural fragility scores, and spatial attention weights.
        """
        if not self.stgat_model or not self.graph_builder.tasks:
            return {}

        tensors = self.graph_builder.to_tensors()
        num_nodes = tensors["num_nodes"]
        num_edges = tensors["num_edges"]

        if num_nodes == 0:
            return {}

        edge_index = torch.from_numpy(tensors["edge_index"]).long()
        edge_attr = torch.from_numpy(tensors["edge_attr"]).float()
        task_mask = torch.from_numpy(tensors["task_mask"]).bool()
        semantic_x = (
            torch.from_numpy(tensors["semantic_x"]).float()
            if "semantic_x" in tensors
            else None
        )
        self.latest_semantic_x = semantic_x

        # Build temporal sequence window, ensuring dimension matches current node count
        if not self.feature_history or self.feature_history[-1].size(0) != num_nodes:
            self.feature_history.clear()
            self._record_feature_snapshot()

        x_seq = list(self.feature_history)
        while len(x_seq) < self.config.temporal_window:
            x_seq.insert(0, x_seq[0].clone())

        with torch.no_grad():
            preds = self.stgat_model(
                x_seq=x_seq,
                edge_index=edge_index,
                edge_attr=edge_attr,
                task_mask=task_mask,
                semantic_x=semantic_x,
            )

        # Extract numerical arrays
        delay_mu = preds["delay_mu"].squeeze(-1).cpu().numpy()
        delay_logvar = preds["delay_logvar"].squeeze(-1).cpu().numpy()
        delay_sigma = np.sqrt(np.exp(np.clip(delay_logvar, -5.0, 5.0)))
        critical_probs = torch.sigmoid(preds["critical_logits"]).squeeze(-1).cpu().numpy()
        fragility = preds["fragility_scores"].cpu().numpy()
        attention_weights = preds["attention_weights"].cpu().numpy() if preds["attention_weights"] is not None else np.ones(num_edges)
        predicted_makespan = float(preds["makespan"].item())

        # Map back to tasks
        task_predictions: Dict[str, Dict[str, float]] = {}
        for task_id, idx in self.graph_builder.node_to_idx.items():
            if task_id in self.graph_builder.tasks:
                task_predictions[task_id] = {
                    "delay_mean_hrs": round(float(delay_mu[idx]), 2),
                    "delay_std_hrs": round(float(delay_sigma[idx]), 2),
                    "critical_path_prob": round(float(critical_probs[idx]), 4),
                    "fragility_score": round(float(fragility[idx]), 4),
                }

        # Map edge attention weights back to DependencyEdge instances
        edge_attentions: List[Dict[str, Any]] = []
        for i, edge in enumerate(self.graph_builder.edges):
            if i < len(attention_weights):
                edge.attention_weight = float(attention_weights[i])
                edge_attentions.append({
                    "source": edge.source,
                    "target": edge.target,
                    "edge_type": edge.edge_type.value,
                    "attention_weight": round(float(attention_weights[i]), 4),
                })

        self.latest_predictions = {
            "predicted_makespan_hrs": round(predicted_makespan, 2),
            "task_predictions": task_predictions,
            "edge_attentions": edge_attentions,
            "avg_fragility": round(float(np.mean(fragility)), 4) if len(fragility) > 0 else 0.0,
        }

        return self.latest_predictions

    def step(self) -> Dict[str, Any]:
        """
        Executes one discrete orchestration dispatch step:
            1. Identifies eligible pending tasks whose predecessors have completed.
            2. Runs live CTDE MARL inference (PM, Risk, Scheduling, Developer actors)
               when policy_mode == "mappo", or falls back to heuristic dispatch.
            3. Dispatches ready tasks to idle developer worktrees.
            4. Executes physical code modifications (with PromptQL context injection),
               testing, and commits in sandboxes.
            5. Records realized STGAT outcomes and MARL transitions for online calibration.
            6. Updates shared context wiki with API interface drift.
        """
        self.current_step += 1
        logger.info("Executing Orchestration Step %d (policy=%s)", self.current_step, self.config.policy_mode)

        # 1. Update CPM schedule and ready task list
        prev_makespan, _ = self.graph_builder.aon_builder.compute_cpm()
        completed_task_ids = {
            t.task_id for t in self.graph_builder.tasks.values()
            if t.status == ExecutionStatus.COMPLETED
        }

        ready_tasks = [
            t for t in self.graph_builder.tasks.values()
            if t.is_ready(completed_task_ids) and t.task_id not in self.active_tasks_dispatched
        ]

        dispatches: List[Dict[str, Any]] = []
        marl_decision: Optional[MARLStepDecision] = None

        # 2. Policy Decision: CTDE MARL Swarm vs Heuristic
        if (
            self.config.policy_mode == "mappo"
            and self.marl_swarm is not None
            and self.obs_adapter is not None
            and self.graph_builder.tasks
        ):
            marl_decision = self.obs_adapter.select_actions(
                swarm=self.marl_swarm,
                critic=self.centralized_critic,
                graph_builder=self.graph_builder,
                agent_states=self.agent_states,
                active_dispatches=self.active_tasks_dispatched,
                latest_predictions=self.latest_predictions,
                task_buffers=self.task_buffers,
                dev_modes=self.dev_modes,
                active_weights=np.array(self.active_reward_weights, dtype=np.float32),
                current_step=self.current_step,
                deterministic=self.config.deterministic_policy,
                total_conflicts=self.total_conflicts,
                active_conflicts=len(self.pending_conflict_reports),
                total_tests_passed=self.total_tests_passed,
                total_regressions=self.total_regressions,
                dev_tasks_completed=self.dev_tasks_completed,
                dev_recent_fails=self.dev_recent_fails,
                task_conflict_risks=self.task_conflict_risks,
            )

            # Apply PM Agent reward arbitration preset
            self.active_pm_preset = marl_decision.pm_preset
            self.active_pm_preset_name = marl_decision.pm_preset_name
            self.active_reward_weights = marl_decision.reward_weights

            # Apply Developer Agent execution mode choices
            for did, mode in marl_decision.dev_modes.items():
                self.dev_modes[did] = mode

            # Apply Risk Agent buffer injection
            if marl_decision.risk_target_task_id and marl_decision.risk_buffer_hours > 0.0:
                risk_tid = marl_decision.risk_target_task_id
                risk_task = self.graph_builder.tasks.get(risk_tid)
                if risk_task and risk_task.status == ExecutionStatus.PENDING:
                    risk_task.estimated_duration += marl_decision.risk_buffer_hours
                    self.task_buffers[risk_tid] = self.task_buffers.get(risk_tid, 0.0) + marl_decision.risk_buffer_hours
                    logger.info(
                        "MARL RiskActor injected +%.1fh buffer to task %s",
                        marl_decision.risk_buffer_hours,
                        risk_tid,
                    )

            # Apply Scheduling Agent dispatches
            for tid, dev_id in marl_decision.dispatches:
                task = self.graph_builder.tasks[tid]
                dev_mode = self.dev_modes.get(dev_id, 1)
                workspace = self._provision_agent_sandbox(dev_id, task, execution_mode=dev_mode)
                self.active_tasks_dispatched[task.task_id] = dev_id

                task.status = ExecutionStatus.IN_PROGRESS
                task.assigned_agent_id = dev_id
                self.agent_states[dev_id].is_idle = False
                self.agent_states[dev_id].current_task_id = task.task_id
                self.agent_states[dev_id].worktree_path = workspace.worktree_path
                self.agent_states[dev_id].allocated_port = workspace.resources.ports.primary_port

                dispatches.append({
                    "task_id": task.task_id,
                    "agent_id": dev_id,
                    "worktree_path": workspace.worktree_path,
                    "primary_port": workspace.resources.ports.primary_port,
                    "execution_mode": DEV_MODE_NAMES.get(dev_mode, "Balanced"),
                    "buffer_injected": self.task_buffers.get(task.task_id, 0.0),
                })

            self.latest_marl_decisions = {
                "policy_mode": "mappo",
                "pm_preset": marl_decision.pm_preset,
                "pm_preset_name": marl_decision.pm_preset_name,
                "reward_weights": marl_decision.reward_weights,
                "risk_target_task_id": marl_decision.risk_target_task_id,
                "risk_buffer_hours": marl_decision.risk_buffer_hours,
                "dev_modes": {
                    k: DEV_MODE_NAMES.get(v, "Balanced")
                    for k, v in marl_decision.dev_modes.items()
                },
                "state_value": round(marl_decision.state_value, 4),
            }
        else:
            # Heuristic fallback mode
            def sort_key(task: TaskNode) -> Tuple[int, float, float]:
                fragility = self.latest_predictions.get("task_predictions", {}).get(task.task_id, {}).get("fragility_score", 0.0)
                return (-task.priority, -fragility, task.total_slack)

            ready_tasks.sort(key=sort_key)

            idle_devs = [
                dev_id for dev_id, state in self.agent_states.items()
                if state.role == AgentRole.DEVELOPER and state.is_idle
            ]

            for task in list(ready_tasks):
                if not idle_devs:
                    break
                dev_id = idle_devs.pop(0)
                workspace = self._provision_agent_sandbox(dev_id, task)
                self.active_tasks_dispatched[task.task_id] = dev_id

                task.status = ExecutionStatus.IN_PROGRESS
                task.assigned_agent_id = dev_id
                self.agent_states[dev_id].is_idle = False
                self.agent_states[dev_id].current_task_id = task.task_id
                self.agent_states[dev_id].worktree_path = workspace.worktree_path
                self.agent_states[dev_id].allocated_port = workspace.resources.ports.primary_port

                fragility = self.latest_predictions.get("task_predictions", {}).get(task.task_id, {}).get("fragility_score", 0.0)
                buffer_hours = 0.0
                if fragility > 1.2 or task.is_critical:
                    buffer_hours = round(task.estimated_duration * 0.20, 1)
                    task.estimated_duration += buffer_hours
                    self.task_buffers[task.task_id] = self.task_buffers.get(task.task_id, 0.0) + buffer_hours
                    logger.info("RiskAgent heuristic injected +%.1fh buffer to fragile task %s", buffer_hours, task.task_id)

                dispatches.append({
                    "task_id": task.task_id,
                    "agent_id": dev_id,
                    "worktree_path": workspace.worktree_path,
                    "primary_port": workspace.resources.ports.primary_port,
                    "execution_mode": DEV_MODE_NAMES.get(self.dev_modes.get(dev_id, 1), "Balanced"),
                    "buffer_injected": buffer_hours,
                })

            self.latest_marl_decisions = {
                "policy_mode": "heuristic",
                "pm_preset": self.active_pm_preset,
                "pm_preset_name": self.active_pm_preset_name,
                "reward_weights": self.active_reward_weights,
            }

        # 3. Advance progress on active workspaces
        completed_this_step: List[str] = []
        failures_this_step = 0
        for task_id, dev_id in list(self.active_tasks_dispatched.items()):
            task = self.graph_builder.tasks[task_id]
            task.elapsed_duration += 1.0

            # Execute code development in sandbox via MCP runner + PromptQL context
            exec_ok = self._execute_sandbox_work(dev_id, task)
            if not exec_ok:
                failures_this_step += 1
                self.total_regressions += 1
                self.dev_recent_fails[dev_id] = 1.0
            else:
                self.dev_recent_fails[dev_id] = max(0.0, self.dev_recent_fails.get(dev_id, 0.0) - 0.2)

            # Check if task duration completed
            if task.elapsed_duration >= task.estimated_duration:
                # Task finished: verify conflicts, record STGAT outcome, and merge
                merge_ok = self._finalize_task_sandbox(dev_id, task)
                if merge_ok:
                    task.status = ExecutionStatus.COMPLETED
                    completed_this_step.append(task_id)
                    self.total_tests_passed += 1
                    self.dev_tasks_completed[dev_id] = self.dev_tasks_completed.get(dev_id, 0) + 1
                    del self.active_tasks_dispatched[task_id]
                    self.agent_states[dev_id].is_idle = True
                    self.agent_states[dev_id].current_task_id = None
                    self.agent_states[dev_id].worktree_path = None
                    self.agent_states[dev_id].allocated_port = None

                    if self.config.enable_experience_recording:
                        self._record_stgat_outcome(task, prev_makespan, exec_ok)

        # 4. Recompute predictions and snapshot features
        makespan, _ = self.graph_builder.aon_builder.compute_cpm()
        self._record_feature_snapshot()
        predictions = self.compute_stgat_predictions()

        # 5. Compute step reward and record MARL transition for online calibration
        all_done = (
            bool(self.graph_builder.tasks)
            and all(t.status == ExecutionStatus.COMPLETED for t in self.graph_builder.tasks.values())
        )
        if marl_decision is not None and self.config.enable_experience_recording:
            step_reward = self._compute_step_reward(
                prev_makespan=prev_makespan,
                new_makespan=makespan,
                completed_count=len(completed_this_step),
                failures_count=failures_this_step,
            )
            self.experience_buffer.add_marl_transition(
                MARLTransitionRecord(
                    step=self.current_step,
                    global_state=marl_decision.global_state,
                    observations=marl_decision.raw_observations,
                    actions=marl_decision.raw_actions,
                    log_probs=marl_decision.raw_log_probs,
                    action_masks=marl_decision.raw_action_masks,
                    state_value=marl_decision.state_value,
                    reward=step_reward,
                    done=all_done,
                )
            )

        step_summary = {
            "step": self.current_step,
            "policy_mode": self.config.policy_mode if marl_decision is not None else "heuristic",
            "pm_preset": self.active_pm_preset,
            "pm_preset_name": self.active_pm_preset_name,
            "reward_weights": self.active_reward_weights,
            "marl_decisions": self.latest_marl_decisions,
            "dispatches": dispatches,
            "completed_tasks": completed_this_step,
            "active_tasks_count": len(self.active_tasks_dispatched),
            "pending_tasks_count": len([t for t in self.graph_builder.tasks.values() if t.status == ExecutionStatus.PENDING]),
            "completed_tasks_total": len([t for t in self.graph_builder.tasks.values() if t.status == ExecutionStatus.COMPLETED]),
            "predicted_makespan": predictions.get("predicted_makespan_hrs", makespan),
            "experience_buffer": self.experience_buffer.summary(),
        }

        self.emit_telemetry("STEP_COMPLETED", step_summary)
        return step_summary

    def _compute_step_reward(
        self,
        prev_makespan: float,
        new_makespan: float,
        completed_count: int,
        failures_count: int,
    ) -> float:
        """Computes multi-objective step reward matching ProjectSchedulingEnv formulation."""
        w = self.active_reward_weights
        makespan_delta = max(0.0, new_makespan - prev_makespan)
        r_makespan = -makespan_delta
        r_risk = -float(self.latest_predictions.get("avg_fragility", 0.0))
        r_conflict = 0.0
        idle_devs = sum(
            1 for st in self.agent_states.values()
            if st.role == AgentRole.DEVELOPER and st.is_idle
        )
        completed_ids = {
            t.task_id for t in self.graph_builder.tasks.values()
            if t.status == ExecutionStatus.COMPLETED
        }
        ready_cnt = sum(
            1 for t in self.graph_builder.tasks.values()
            if t.is_ready(completed_ids) and t.task_id not in self.active_tasks_dispatched
        )
        r_idle = -float(idle_devs) if ready_cnt > 0 else 0.0
        r_quality = (1.5 * completed_count) - (2.0 * failures_count)
        return float(
            w[0] * r_makespan
            + w[1] * r_risk
            + w[2] * r_conflict
            + w[3] * r_idle
            + w[4] * r_quality
        )

    def _record_stgat_outcome(
        self,
        completed_task: TaskNode,
        realized_makespan: float,
        tests_passed: bool,
    ) -> None:
        """Captures realized task delay and graph snapshot for STGAT online calibration."""
        if not self.graph_builder.tasks or not self.feature_history:
            return
        tensors = self.graph_builder.to_tensors()
        num_nodes = tensors["num_nodes"]
        if num_nodes == 0:
            return

        x_seq = [t.clone() for t in self.feature_history]
        if x_seq[-1].size(0) != num_nodes:
            x_seq = [torch.from_numpy(tensors["x"]).float()]
        while len(x_seq) < self.config.temporal_window:
            x_seq.insert(0, x_seq[0].clone())

        sem_x = (
            torch.from_numpy(tensors["semantic_x"]).float()
            if "semantic_x" in tensors
            else None
        )
        edge_index = torch.from_numpy(tensors["edge_index"]).long()
        edge_attr = torch.from_numpy(tensors["edge_attr"]).float()
        task_mask = torch.from_numpy(tensors["task_mask"]).bool()

        gt_delay = torch.zeros((num_nodes, 1), dtype=torch.float32)
        gt_crit = torch.zeros((num_nodes, 1), dtype=torch.float32)
        for tid, idx in self.graph_builder.node_to_idx.items():
            if tid in self.graph_builder.tasks:
                t_obj = self.graph_builder.tasks[tid]
                init_est = self.task_initial_estimates.get(tid, t_obj.estimated_duration)
                realized_delta = max(0.0, t_obj.elapsed_duration - init_est)
                gt_delay[idx, 0] = realized_delta
                gt_crit[idx, 0] = 1.0 if t_obj.is_critical else 0.0

        init_est_c = self.task_initial_estimates.get(
            completed_task.task_id, completed_task.estimated_duration
        )
        actual_delay = max(0.0, completed_task.elapsed_duration - init_est_c)
        pred_delay = float(
            self.latest_predictions.get("task_predictions", {})
            .get(completed_task.task_id, {})
            .get("delay_mean_hrs", 0.0)
        )

        self.experience_buffer.add_stgat_outcome(
            STGATOutcomeRecord(
                task_id=completed_task.task_id,
                x_seq=x_seq,
                semantic_x=sem_x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                task_mask=task_mask,
                target_delay=gt_delay,
                target_is_critical=gt_crit,
                target_makespan=torch.tensor([realized_makespan], dtype=torch.float32),
                predicted_delay=pred_delay,
                actual_delay=actual_delay,
                tests_passed=tests_passed,
            )
        )

    def _provision_agent_sandbox(
        self,
        agent_id: str,
        task: TaskNode,
        execution_mode: Optional[int] = None,
    ) -> SandboxedWorkspace:
        """Provisions an isolated Git worktree and resource sandbox."""
        if execution_mode is None:
            fragility = self.latest_predictions.get("task_predictions", {}).get(task.task_id, {}).get("fragility_score", 0.0)
            execution_mode = 2 if fragility > 1.5 else (0 if task.priority <= 2 else 1)

        workspace = self.workspace_orchestrator.provision_workspace(
            agent_id=agent_id,
            task_id=task.task_id,
            execution_mode=execution_mode,
        )
        return workspace

    def _execute_sandbox_work(self, agent_id: str, task: TaskNode) -> bool:
        """Performs code development inside the agent worktree with PromptQL context injection."""
        key = (agent_id, task.task_id)
        workspace = self.workspace_orchestrator._workspaces.get(key)
        if not workspace:
            return True

        # Ensure runner uses the latest DeveloperActor execution mode
        if agent_id in self.dev_modes:
            workspace.runner.execution_mode = self.dev_modes[agent_id]

        # Generate and cache PromptQL shared organizational memory context (+ PageRank RepoMap)
        focus_repo_map = ""
        if self.graph_builder.modules:
            repo_map_gen = RepoMapGenerator(
                analyzer=self.graph_builder.ast_analyzer,
                modules=self.graph_builder.modules,
                edges=self.graph_builder.edges,
            )
            focus_repo_map = repo_map_gen.generate_repo_map(
                focus_modules=task.impacted_modules, max_tokens=450
            )
        context_notes = self.context_injector.generate_agent_prompt_context(
            agent_id, task, repo_map=focus_repo_map or self.repo_map_cache or None
        )
        self.task_context_notes[task.task_id] = context_notes

        # Prepare target paths
        target_files = [
            mod_id if mod_id.endswith(".py") else f"{mod_id}.py"
            for mod_id in task.impacted_modules
        ]

        if self.config.use_agent_loop and target_files:
            exec_res = workspace.runner.run_agent_loop(
                task_title=task.title,
                task_description=task.description,
                target_files=target_files,
                test_path=None,
                llm_client=self.llm_client,
                context_notes=context_notes,
                commit_message=f"feat({task.task_id}): {task.title} by {agent_id}",
            )
            return bool(exec_res.success and exec_res.tests_passed)

        # Direct synthesis path
        mod_files = {}
        for target_path in target_files:
            read_res = workspace.mcp_server.read_file(target_path)
            existing_code = read_res.content if not read_res.is_error else ""

            synthesized = self.llm_client.synthesize_code(
                task_title=task.title,
                task_description=task.description,
                file_path=target_path,
                existing_code=existing_code,
                context_notes=context_notes,
            )
            mod_files[target_path] = synthesized

        if mod_files:
            exec_res = workspace.runner.apply_code_modifications(
                modifications=mod_files,
                commit_message=f"feat({task.task_id}): {task.title} by {agent_id}",
            )
            return bool(exec_res.success and exec_res.tests_passed)
        return True

    def _finalize_task_sandbox(self, agent_id: str, task: TaskNode) -> bool:
        """
        Runs mandatory pre-merge AST conflict gate, attempts syntax-aware 3-way
        auto-merge on non-overlapping edits, escalates true symbol collisions,
        updates wiki graph with interface changes, and merges clean branches.
        """
        # 1. Mandatory pre-merge conflict check across sibling worktrees and base branch
        pre_report = self.workspace_orchestrator.pre_merge_check(agent_id, task.task_id)
        self.task_conflict_risks[task.task_id] = pre_report.conflict_risk_score

        should_merge = self.config.auto_merge_on_complete and self.workspace_orchestrator.worktree_mgr.is_git_repo()
        if should_merge:
            can_git_merge = self.workspace_orchestrator.worktree_mgr.can_merge_cleanly(agent_id, task.task_id)
            needs_ast_reconcile = (
                pre_report.recommendation == "BLOCKING_MERGE_DISPUTE"
                or (pre_report.has_file_collision and not can_git_merge)
                or not can_git_merge
            )
            if needs_ast_reconcile:
                if self.config.auto_resolve_ast_conflicts:
                    outcome = self.workspace_orchestrator.attempt_ast_auto_merge(
                        agent_id=agent_id,
                        task_id=task.task_id,
                        wiki_graph=self.wiki_graph,
                    )
                    if outcome.success:
                        self.emit_telemetry("AST_CONFLICT_AUTO_MERGED", {
                            "task_id": task.task_id,
                            "agent_id": agent_id,
                            "merged_files": list(outcome.merged_files.keys()),
                        })
                    else:
                        return self._block_on_merge_dispute(
                            agent_id, task, pre_report, outcome.escalation_payload
                        )
                else:
                    return self._block_on_merge_dispute(agent_id, task, pre_report, None)

        # 2. Update shared context wiki with module changes
        for mod_id in task.impacted_modules:
            symbol_name = f"execute_{task.task_id.lower().replace('-', '_')}"
            if mod_id not in self.wiki_graph.nodes:
                self.wiki_graph.add_module(mod_id, name=Path(mod_id).stem, path=mod_id)
            self.wiki_graph.update_module_interface(
                module_id=mod_id,
                new_exported_symbols=[symbol_name],
                agent_id=agent_id,
                task_id=task.task_id,
            )
            self.vector_store.add_document(
                doc_id=f"doc_{task.task_id}_{mod_id}",
                text=f"Task {task.task_id} implemented {symbol_name} in module {mod_id}. {task.description}",
                metadata={"task_id": task.task_id, "module_id": mod_id},
            )

        # 3. Teardown sandbox with merge if enabled
        try:
            merged = self.workspace_orchestrator.teardown_workspace(
                agent_id=agent_id,
                task_id=task.task_id,
                merge=should_merge,
            )
            if should_merge and not merged:
                return self._block_on_merge_dispute(agent_id, task, pre_report, None)
            self.pending_conflict_reports.pop(task.task_id, None)
            return True
        except Exception as e:
            logger.warning("Error tearing down workspace for %s: %s", task.task_id, e)
            return True

    def _block_on_merge_dispute(
        self,
        agent_id: str,
        task: TaskNode,
        pre_report: Any,
        escalation_payload: Optional[Dict[str, Any]],
    ) -> bool:
        """Halts merge on a true semantic collision and preserves worktree for HITL/resolver."""
        self.total_conflicts += 1
        task.status = ExecutionStatus.BLOCKED
        report_payload = escalation_payload or {
            "status": "BLOCKING_MERGE_DISPUTE",
            "branch_a": pre_report.branch_a,
            "branch_b": pre_report.branch_b,
            "overlapping_files": pre_report.overlapping_files,
            "collisions": pre_report.symbol_collisions,
            "conflict_risk_score": pre_report.conflict_risk_score,
        }
        self.pending_conflict_reports[task.task_id] = report_payload
        self.active_tasks_dispatched.pop(task.task_id, None)
        if agent_id in self.agent_states:
            self.agent_states[agent_id].is_idle = True
            self.agent_states[agent_id].current_task_id = None
        self.emit_telemetry("MERGE_CONFLICT_BLOCKED", {
            "task_id": task.task_id,
            "agent_id": agent_id,
            **report_payload,
        })
        logger.warning("Blocked merge for %s due to AST symbol collision", task.task_id)
        return False

    def apply_intervention(self, intervention_type: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Human-in-the-Loop intervention interface:
            - PRIORITY_OVERRIDE: Changes task priority (1-5).
            - INSERT_TASK: Injects an ad-hoc task into the backlog.
            - FORCE_MERGE: Manually overrides merge conflicts.
            - INJECT_BUFFER: Manually injects safety buffer hours.
        """
        result = {"status": "success", "intervention": intervention_type, "params": params}

        if intervention_type == "PRIORITY_OVERRIDE":
            task_id = params.get("task_id")
            new_prio = int(params.get("priority", 3))
            if task_id in self.graph_builder.tasks:
                self.graph_builder.tasks[task_id].priority = max(1, min(5, new_prio))
                result["message"] = f"Priority of {task_id} updated to {new_prio}"
            else:
                result["status"] = "error"
                result["message"] = f"Task {task_id} not found"

        elif intervention_type == "INSERT_TASK":
            new_task = TaskNode(
                task_id=params.get("task_id", f"MANUAL-{int(time.time()) % 1000}"),
                title=params.get("title", "Manual Intervention Task"),
                description=params.get("description", "Injected by operator"),
                estimated_duration=float(params.get("duration", 4.0)),
                predecessors=params.get("predecessors", []),
                impacted_modules=params.get("impacted_modules", []),
                priority=int(params.get("priority", 3)),
            )
            self.graph_builder.tasks[new_task.task_id] = new_task
            self.graph_builder.aon_builder.add_task(new_task)
            self.graph_builder.build_unified_graph()
            result["task_id"] = new_task.task_id
            result["message"] = f"Inserted manual task {new_task.task_id}"

        elif intervention_type == "INJECT_BUFFER":
            task_id = params.get("task_id")
            buffer_hrs = float(params.get("buffer_hours", 2.0))
            if task_id in self.graph_builder.tasks:
                self.graph_builder.tasks[task_id].estimated_duration += buffer_hrs
                self.graph_builder.aon_builder.compute_cpm()
                result["message"] = f"Injected +{buffer_hrs}h buffer into {task_id}"
            else:
                result["status"] = "error"
                result["message"] = f"Task {task_id} not found"

        elif intervention_type == "FORCE_MERGE":
            task_id = params.get("task_id")
            task = self.graph_builder.tasks.get(task_id) if task_id else None
            if task and task.assigned_agent_id:
                merged = self.workspace_orchestrator.teardown_workspace(
                    agent_id=task.assigned_agent_id,
                    task_id=task.task_id,
                    merge=bool(params.get("merge", True)),
                )
                task.status = ExecutionStatus.COMPLETED
                self.pending_conflict_reports.pop(task.task_id, None)
                self.agent_states[task.assigned_agent_id].is_idle = True
                self.agent_states[task.assigned_agent_id].current_task_id = None
                self.agent_states[task.assigned_agent_id].worktree_path = None
                self.agent_states[task.assigned_agent_id].allocated_port = None
                result["message"] = f"Force-resolved {task_id} (merged={merged})"
            else:
                result["status"] = "error"
                result["message"] = f"Task {task_id} or assigned worktree not found"

        else:
            result["status"] = "error"
            result["message"] = f"Unknown intervention type: {intervention_type}"

        # Recompute predictions
        self.compute_stgat_predictions()
        self.emit_telemetry("INTERVENTION_APPLIED", result)
        return result

    def get_project_state(self) -> Dict[str, Any]:
        """Serializes complete snapshot of the current project graph state."""
        state = self.graph_builder.build_unified_graph()
        tasks_dict = {
            tid: {
                "task_id": t.task_id,
                "title": t.title,
                "description": t.description,
                "estimated_duration": t.estimated_duration,
                "elapsed_duration": t.elapsed_duration,
                "status": t.status.value,
                "predecessors": t.predecessors,
                "successors": t.successors,
                "impacted_modules": t.impacted_modules,
                "priority": t.priority,
                "early_start": t.early_start,
                "early_finish": t.early_finish,
                "late_start": t.late_start,
                "late_finish": t.late_finish,
                "total_slack": t.total_slack,
                "is_critical": t.is_critical,
                "assigned_agent_id": t.assigned_agent_id,
            }
            for tid, t in self.graph_builder.tasks.items()
        }

        modules_dict = {
            mid: {
                "module_id": m.module_id,
                "file_path": m.file_path,
                "loc": m.lines_of_code,
                "cyclomatic_complexity": m.cyclomatic_complexity,
                "functions_count": m.functions_count,
                "classes_count": m.classes_count,
                "git_churn_score": m.git_churn_score,
            }
            for mid, m in self.graph_builder.modules.items()
        }

        edges_list = [
            {
                "source": e.source,
                "target": e.target,
                "edge_type": e.edge_type.value,
                "weight": e.weight,
                "attention_weight": e.attention_weight,
            }
            for e in self.graph_builder.edges
        ]

        return {
            "project_id": self.config.project_id,
            "current_step": self.current_step,
            "policy_mode": self.config.policy_mode,
            "pm_preset": self.active_pm_preset,
            "pm_preset_name": self.active_pm_preset_name,
            "reward_weights": self.active_reward_weights,
            "marl_decisions": self.latest_marl_decisions,
            "experience_buffer": self.experience_buffer.summary(),
            "task_conflict_risks": dict(self.task_conflict_risks),
            "pending_conflicts": dict(self.pending_conflict_reports),
            "makespan": state.project_makespan,
            "critical_path": state.critical_path,
            "total_slack": state.total_project_slack,
            "risk_index": state.risk_index,
            "tasks": tasks_dict,
            "modules": modules_dict,
            "edges": edges_list,
            "predictions": self.latest_predictions,
            "active_dispatches": dict(self.active_tasks_dispatched),
        }

    def get_gantt_data(self) -> List[Dict[str, Any]]:
        """Returns sorted Gantt timeline bars for all tasks."""
        items = []
        for t in self.graph_builder.tasks.values():
            items.append({
                "task_id": t.task_id,
                "title": t.title,
                "start": t.early_start,
                "duration": t.estimated_duration,
                "end": t.early_finish,
                "late_start": t.late_start,
                "late_finish": t.late_finish,
                "total_slack": t.total_slack,
                "status": t.status.value,
                "is_critical": t.is_critical,
                "assigned_agent_id": t.assigned_agent_id,
                "priority": t.priority,
            })
        items.sort(key=lambda x: (x["start"], -x["priority"]))
        return items

    def get_agent_statuses(self) -> List[Dict[str, Any]]:
        """Returns status of all swarm agents and active worktrees."""
        results = []
        for aid, st in self.agent_states.items():
            entry: Dict[str, Any] = {
                "agent_id": aid,
                "role": st.role.value,
                "is_idle": st.is_idle,
                "current_task_id": st.current_task_id,
                "allocated_port": st.allocated_port,
                "worktree_path": st.worktree_path,
                "health_score": st.health_score,
                "skills": st.skills,
            }
            if st.role == AgentRole.DEVELOPER:
                mode_idx = self.dev_modes.get(aid, 1)
                entry["execution_mode"] = DEV_MODE_NAMES.get(mode_idx, "Balanced")
            results.append(entry)
        return results

    def query_memory(self, query_text: str, top_k: int = 3, target_module: Optional[str] = None):
        """Convenience method to query the PromptQL RAG memory service."""
        query = ContextQuery(query_text=query_text, top_k=top_k, target_module=target_module)
        return self.rag_service.query(query)

    def calibrate_from_experience(
        self,
        stgat_epochs: int = 3,
        ppo_epochs: int = 3,
    ) -> Dict[str, Any]:
        """Runs incremental sim-to-real fine-tuning on STGAT and MAPPO from recorded telemetry."""
        stgat_metrics: Dict[str, Any] = {"status": "skipped", "reason": "no_model"}
        if self.stgat_model is not None:
            stgat_metrics = self.calibrator.calibrate_stgat(
                self.stgat_model,
                self.experience_buffer.stgat_outcomes,
                epochs=stgat_epochs,
            )

        marl_metrics: Dict[str, Any] = {"status": "skipped", "reason": "no_swarm"}
        if self.marl_swarm is not None and self.centralized_critic is not None:
            marl_metrics = self.calibrator.calibrate_mappo(
                self.marl_swarm,
                self.centralized_critic,
                self.experience_buffer.marl_transitions,
                ppo_epochs=ppo_epochs,
            )

        result = {"stgat": stgat_metrics, "mappo": marl_metrics}
        self.emit_telemetry("MODELS_CALIBRATED", result)
        return result

    def export_experience_buffer(self, filepath: str) -> Dict[str, Any]:
        """Persists recorded online telemetry experience buffer to disk."""
        self.experience_buffer.save(filepath)
        return {"status": "saved", "filepath": filepath, **self.experience_buffer.summary()}

    def reset(self, new_tasks: Optional[List[TaskNode]] = None) -> None:
        """Resets the coordinator and tears down all active worktrees."""
        self.workspace_orchestrator.teardown_all()
        self.active_tasks_dispatched.clear()
        self.task_buffers.clear()
        self.task_context_notes.clear()
        self.task_conflict_risks.clear()
        self.pending_conflict_reports.clear()
        self.latest_marl_decisions.clear()
        self.current_step = 0
        self.total_conflicts = 0
        self.total_tests_passed = 0
        self.total_regressions = 0
        self.telemetry_history.clear()
        self._initialize_agent_states()
        if new_tasks:
            self.ingest_project(tasks=new_tasks)
