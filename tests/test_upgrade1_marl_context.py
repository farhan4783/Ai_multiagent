"""
Integration and Unit Tests for Upgrade 1:
Live CTDE MARL Policy Execution, End-to-End Semantic Context Injection,
and Sim-to-Real Telemetry Calibration.
"""

from pathlib import Path
import os
import tempfile
import pytest
import numpy as np
import torch
from fastapi.testclient import TestClient

from project_marl.agents.mappo import load_swarm_and_critic_from_checkpoint
from project_marl.core.constants import ExecutionStatus
from project_marl.core.schemas import TaskNode
from project_marl.graph.builder import ProjectGraphBuilder
from project_marl.memory.context_injector import SemanticContextInjector
from project_marl.memory.vector_store import VectorStore
from project_marl.memory.wiki_graph import WikiGraph
from project_marl.models.stgat import STGATModel
from project_marl.orchestrator.api import create_app
from project_marl.orchestrator.calibration import OnlineExperienceBuffer
from project_marl.orchestrator.coordinator import (
    AutonomousProjectCoordinator,
    OrchestratorConfig,
)
from project_marl.orchestrator.marl_adapter import CoordinatorObsAdapter


def _build_sample_tasks(count: int = 4) -> list[TaskNode]:
    tasks = [
        TaskNode(
            task_id="U1-T1",
            title="Design Core Auth Schema",
            description="Create user table and HMAC token config",
            estimated_duration=2.0,
            impacted_modules=["src/auth_schema.py"],
            priority=5,
        )
    ]
    for i in range(2, count + 1):
        tasks.append(
            TaskNode(
                task_id=f"U1-T{i}",
                title=f"Implement Feature Module {i}",
                description=f"Build service logic for module {i}",
                estimated_duration=2.0,
                predecessors=["U1-T1"] if i <= 3 else [f"U1-T{i-1}"],
                impacted_modules=[f"src/mod_{i}.py"],
                priority=4 if i % 2 == 0 else 3,
            )
        )
    return tasks


def test_checkpoint_shape_inference_and_slot_windowing() -> None:
    ckpt_path = Path("checkpoints/mappo_latest.pt")
    assert ckpt_path.exists(), "Expected pretrained checkpoints/mappo_latest.pt"

    swarm, critic, cfg = load_swarm_and_critic_from_checkpoint(str(ckpt_path))
    assert cfg["max_tasks"] == 8
    assert cfg["num_developers"] == 2

    adapter = CoordinatorObsAdapter(
        model_max_tasks=cfg["max_tasks"],
        model_num_devs=cfg["num_developers"],
    )

    # Test with MORE tasks (12 > 8) and MORE devs (3 > 2) than the checkpoint
    with tempfile.TemporaryDirectory() as tmp_dir:
        coord = AutonomousProjectCoordinator(
            OrchestratorConfig(
                project_id="window-test",
                repo_dir=tmp_dir,
                worktree_root=str(Path(tmp_dir) / ".worktrees"),
                num_developers=3,
                marl_checkpoint=str(ckpt_path),
                auto_merge_on_complete=False,
            )
        )
        coord.ingest_project(tasks=_build_sample_tasks(12), analyze_code=False)

        decision = adapter.select_actions(
            swarm=swarm,
            critic=critic,
            graph_builder=coord.graph_builder,
            agent_states=coord.agent_states,
            active_dispatches=coord.active_tasks_dispatched,
            latest_predictions=coord.latest_predictions,
            task_buffers=coord.task_buffers,
            dev_modes=coord.dev_modes,
            active_weights=np.array(coord.active_reward_weights, dtype=np.float32),
            current_step=1,
            deterministic=True,
        )

        assert decision.raw_observations["scheduling_agent"].shape == (adapter.sched_obs_dim,)
        assert decision.raw_observations["risk_agent"].shape == (adapter.risk_obs_dim,)
        assert decision.raw_observations["pm_agent"].shape == (adapter.pm_obs_dim,)
        assert decision.global_state.shape == (adapter.state_dim,)
        assert decision.pm_preset in (0, 1, 2, 3)
        assert len(decision.dev_modes) == 3
        # Must dispatch U1-T1 without deadlocking
        assert len(decision.dispatches) >= 1
        assert decision.dispatches[0][0] == "U1-T1"


def test_semantic_context_end_to_end_in_graph_and_stgat() -> None:
    store = VectorStore(dim=64)
    wiki = WikiGraph()
    wiki.add_module("src/auth_schema.py", "AuthSchema")
    wiki.add_adr(
        adr_id="ADR-HMAC",
        title="HMAC Token Signing",
        status="ACCEPTED",
        decision="Use HMAC-SHA256 for stateless session verification.",
        related_modules=["src/auth_schema.py"],
    )
    injector = SemanticContextInjector(store, wiki, semantic_dim=16)

    builder = ProjectGraphBuilder("sem-test", feature_dim=16, context_injector=injector)
    builder.set_tasks(_build_sample_tasks(3))
    builder.build_unified_graph()
    tensors = builder.to_tensors()

    assert "semantic_x" in tensors
    assert "x_enriched" in tensors
    assert tensors["semantic_x"].shape == (tensors["num_nodes"], 16)
    assert tensors["x_enriched"].shape == (tensors["num_nodes"], 32)

    # STGAT with semantic_dim=16 loads checkpoints/best_stgat.pt cleanly
    model = STGATModel(
        node_feature_dim=16,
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
        semantic_dim=16,
    )
    ckpt = torch.load("checkpoints/best_stgat.pt", map_location="cpu")
    model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    model.eval()

    x = torch.from_numpy(tensors["x"]).float()
    sem_x = torch.from_numpy(tensors["semantic_x"]).float()
    ei = torch.from_numpy(tensors["edge_index"]).long()
    ea = torch.from_numpy(tensors["edge_attr"]).float()
    tm = torch.from_numpy(tensors["task_mask"]).bool()

    out = model([x, x, x], ei, ea, tm, semantic_x=sem_x)
    assert out["delay_mu"].shape == (tensors["num_nodes"], 1)
    assert not torch.isnan(out["makespan"]).any()


def test_live_mappo_execution_context_injection_and_calibration(monkeypatch) -> None:
    captured_contexts: list[str] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        cfg = OrchestratorConfig(
            project_id="upgrade1-e2e",
            repo_dir=tmp_dir,
            worktree_root=str(Path(tmp_dir) / ".worktrees"),
            num_developers=2,
            stgat_checkpoint="checkpoints/best_stgat.pt",
            marl_checkpoint="checkpoints/mappo_latest.pt",
            auto_merge_on_complete=False,
            policy_mode="mappo",
        )
        coord = AutonomousProjectCoordinator(cfg)

        # Seed organizational memory before ingestion
        coord.wiki_graph.add_module("src/auth_schema.py", "AuthSchema")
        coord.wiki_graph.add_adr(
            adr_id="ADR-007",
            title="Zero-Trust Auth",
            status="ACCEPTED",
            decision="Rotate signing keys every 24h.",
            related_modules=["src/auth_schema.py"],
        )

        orig_synth = coord.llm_client.synthesize_code

        def spy_synthesize(*args, **kwargs):
            captured_contexts.append(kwargs.get("context_notes", ""))
            return orig_synth(*args, **kwargs)

        monkeypatch.setattr(coord.llm_client, "synthesize_code", spy_synthesize)

        coord.ingest_project(tasks=_build_sample_tasks(4), analyze_code=False)
        assert coord.latest_semantic_x is not None

        # Run until all 4 tasks complete
        last_summary = {}
        for _ in range(15):
            last_summary = coord.step()
            assert last_summary["policy_mode"] == "mappo"
            assert "pm_preset_name" in last_summary
            assert "dev_modes" in last_summary["marl_decisions"]
            if last_summary["completed_tasks_total"] == 4:
                break

        assert last_summary["completed_tasks_total"] == 4
        assert any("ADR-007" in ctx or "Zero-Trust Auth" in ctx for ctx in captured_contexts)

        # Agent statuses report execution_mode
        statuses = coord.get_agent_statuses()
        dev_statuses = [s for s in statuses if s["role"] == "developer_agent"]
        assert all("execution_mode" in s for s in dev_statuses)

        # Experience buffer populated and serializable
        exp_summary = coord.experience_buffer.summary()
        assert exp_summary["marl_transitions"] >= 2
        assert exp_summary["stgat_outcomes"] == 4

        exp_path = os.path.join(tmp_dir, "exp.pt")
        coord.export_experience_buffer(exp_path)
        reloaded = OnlineExperienceBuffer.load(exp_path)
        assert len(reloaded.stgat_outcomes) == 4

        # Calibration updates both STGAT and MAPPO cleanly
        cal_res = coord.calibrate_from_experience(stgat_epochs=2, ppo_epochs=2)
        assert cal_res["stgat"]["status"] == "calibrated"
        assert cal_res["mappo"]["status"] == "calibrated"

        # FastAPI /api/orchestrator/calibrate works too
        app = create_app(coord)
        client = TestClient(app)
        resp = client.post("/api/orchestrator/calibrate?stgat_epochs=1&ppo_epochs=1")
        assert resp.status_code == 200
        assert resp.json()["stgat"]["status"] == "calibrated"
        coord.reset()


def test_heuristic_policy_mode_fallback() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        cfg = OrchestratorConfig(
            project_id="heuristic-ab",
            repo_dir=tmp_dir,
            worktree_root=str(Path(tmp_dir) / ".worktrees"),
            num_developers=2,
            auto_merge_on_complete=False,
            policy_mode="heuristic",
        )
        coord = AutonomousProjectCoordinator(cfg)
        coord.ingest_project(tasks=_build_sample_tasks(3), analyze_code=False)
        summary = coord.step()
        assert summary["policy_mode"] == "heuristic"
        assert len(summary["dispatches"]) == 1
        coord.reset()
