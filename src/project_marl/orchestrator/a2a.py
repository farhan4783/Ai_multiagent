"""
Google Agent2Agent (A2A) Protocol Adapter for STGAT-MARL.

Provides:
    - Standard `/.well-known/agent.json` Agent Card metadata.
    - Task submission & execution (`POST /a2a/tasks`) with optional SSE streaming.
    - Task status & artifact lookup (`GET /a2a/tasks/{task_id}`).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import json
import time
import uuid

from pydantic import BaseModel, Field

from project_marl.core.schemas import TaskNode
from project_marl.integrations.issue_sync import GitHubAdapter, LinearAdapter, IssueGraphImporter


class A2ATaskSubmission(BaseModel):
    """A2A Task Request supporting structured tasks, GitHub/Linear payloads, or text prompts."""
    id: Optional[str] = Field(default=None, description="Optional caller-assigned A2A task ID")
    message: Optional[Dict[str, Any]] = Field(default=None, description="A2A message with parts")
    tasks: Optional[List[Dict[str, Any]]] = Field(default=None, description="Optional explicit TaskNode dicts")
    issues: Optional[List[Dict[str, Any]]] = Field(default=None, description="Optional raw GitHub/Linear issues")
    source: str = Field(default="github", description="Issue source when `issues` is supplied: github|linear")
    steps: int = Field(default=1, ge=0, le=50, description="Number of orchestration dispatch steps to run")
    stream: bool = Field(default=False, description="Stream SSE status and artifact updates")


@dataclass
class A2ATaskRecord:
    """Stored A2A task execution state and produced artifacts."""
    task_id: str
    state: str  # "submitted", "working", "completed", "failed"
    summary: str
    artifacts: List[Dict[str, Any]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.task_id,
            "status": {
                "state": self.state,
                "message": {
                    "role": "agent",
                    "parts": [{"type": "text", "text": self.summary}],
                },
                "timestamp": self.updated_at,
            },
            "artifacts": self.artifacts,
        }


def build_agent_card(base_url: str = "http://127.0.0.1:8000", project_id: str = "stgat-marl-system") -> Dict[str, Any]:
    """Constructs the A2A Agent Card served at `/.well-known/agent.json`."""
    return {
        "name": "STGAT-MARL Autonomous Project Orchestrator",
        "description": (
            "Spatiotemporal Graph Attention (GATv2 + Graph-LSTM) and CTDE Multi-Agent RL "
            "scheduler with sandboxed Git worktree execution, polyglot AST auto-merge, and PromptQL memory."
        ),
        "url": base_url.rstrip("/"),
        "version": "1.0.0",
        "projectId": project_id,
        "capabilities": {
            "streaming": True,
            "pushNotifications": False,
            "stateTransitionHistory": True,
        },
        "defaultInputModes": ["text", "application/json"],
        "defaultOutputModes": ["text", "application/json"],
        "skills": [
            {
                "id": "schedule_project",
                "name": "Dynamic CTDE MARL Project Scheduling",
                "description": "Schedules task DAGs across parallel developer worktrees using MAPPO and STGAT risk forecasts.",
                "tags": ["marl", "rcpsp", "scheduling", "git-worktree"],
            },
            {
                "id": "risk_forecast",
                "name": "STGAT Critical Path & Delay Forecasting",
                "description": "Computes per-task delay distributions, structural fragility scores, and GATv2 attention weights.",
                "tags": ["stgat", "gnn", "risk"],
            },
            {
                "id": "ast_conflict_gate",
                "name": "Polyglot 3-Way AST Conflict Detection & Auto-Merge",
                "description": "Detects symbol collisions across Python/TypeScript branches and reconciles non-overlapping AST edits.",
                "tags": ["ast", "merge", "tree-sitter"],
            },
            {
                "id": "memory_rag",
                "name": "PromptQL Shared Context & Bitemporal Wiki RAG",
                "description": "Sub-100ms retrieval of ADRs, API contracts, PR history, and interface drift alerts.",
                "tags": ["rag", "knowledge-graph", "adr"],
            },
        ],
    }


class A2ATaskManager:
    """Executes and tracks delegated A2A tasks against an AutonomousProjectCoordinator."""

    def __init__(self, coordinator: Any) -> None:
        self.coordinator = coordinator
        self.tasks: Dict[str, A2ATaskRecord] = {}

    def execute_submission(self, req: A2ATaskSubmission) -> A2ATaskRecord:
        a2a_id = req.id or f"a2a-{uuid.uuid4().hex[:10]}"
        task_nodes: Optional[List[TaskNode]] = None

        if req.tasks:
            task_nodes = [TaskNode(**t) for t in req.tasks]
        elif req.issues:
            if req.source == "linear":
                records = LinearAdapter().parse_linear_payload(req.issues)
            else:
                records = GitHubAdapter().parse_issues_payload(req.issues)
            importer = IssueGraphImporter(
                wiki_graph=self.coordinator.wiki_graph,
                rag_service=self.coordinator.rag_service,
                known_modules=list(self.coordinator.graph_builder.modules.keys()),
            )
            task_nodes = importer.import_issues(records)
        elif req.message:
            text_parts = [
                p.get("text", "") for p in req.message.get("parts", [])
                if isinstance(p, dict) and p.get("type") == "text"
            ]
            prompt_text = " ".join(text_parts).strip() or "Delegated A2A Orchestration Task"
            task_nodes = [
                TaskNode(
                    task_id=f"A2A-{a2a_id[-6:].upper()}",
                    title=prompt_text[:80],
                    description=prompt_text,
                    estimated_duration=2.0,
                    impacted_modules=list(self.coordinator.graph_builder.modules.keys())[:1] or ["src/a2a_task.py"],
                    priority=4,
                )
            ]

        if task_nodes:
            self.coordinator.ingest_project(tasks=task_nodes, analyze_code=False)

        step_summaries: List[Dict[str, Any]] = []
        for _ in range(req.steps):
            step_summaries.append(self.coordinator.step())

        snapshot = self.coordinator.get_project_state()
        summary_text = (
            f"Executed {len(step_summaries)} orchestration step(s); "
            f"makespan={snapshot.get('makespan', 0.0):.1f}h, "
            f"predicted={snapshot.get('predictions', {}).get('predicted_makespan_hrs', 0.0):.2f}h."
        )

        record = A2ATaskRecord(
            task_id=a2a_id,
            state="completed",
            summary=summary_text,
            artifacts=[
                {
                    "name": "stgat_marl_schedule",
                    "parts": [
                        {
                            "type": "data",
                            "data": {
                                "step_summaries": step_summaries,
                                "makespan": snapshot.get("makespan"),
                                "critical_path": snapshot.get("critical_path"),
                                "predictions": snapshot.get("predictions"),
                                "active_dispatches": snapshot.get("active_dispatches"),
                            },
                        }
                    ],
                }
            ],
        )
        self.tasks[a2a_id] = record
        return record

    def get_task(self, a2a_task_id: str) -> Optional[A2ATaskRecord]:
        return self.tasks.get(a2a_task_id)

    @staticmethod
    def format_sse_events(record: A2ATaskRecord) -> List[str]:
        """Formats an A2A task record into SSE status + artifact update frames."""
        status_evt = json.dumps({
            "type": "TaskStatusUpdateEvent",
            "id": record.task_id,
            "status": record.to_dict()["status"],
            "final": False,
        })
        artifact_evt = json.dumps({
            "type": "TaskArtifactUpdateEvent",
            "id": record.task_id,
            "artifact": record.artifacts[0] if record.artifacts else {},
            "final": True,
        })
        return [
            f"event: status\ndata: {status_evt}\n\n",
            f"event: artifact\ndata: {artifact_evt}\n\n",
        ]
