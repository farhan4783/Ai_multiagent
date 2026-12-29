"""
Unit and Integration Tests for Upgrade 4:
Bidirectional GitHub/Linear Issue & PR/CI Sync, Bitemporal WikiGraph & Embeddings,
Google A2A Protocol Endpoints, and Real-Repo Multi-PR Replay Benchmark.
"""

from io import BytesIO
from pathlib import Path
import json
import tempfile
import pytest
import numpy as np
from fastapi.testclient import TestClient

from project_marl.baselines.real_repo_benchmark import (
    GitHistoryEpisodeMiner,
    RealRepoReplayEvaluator,
    format_markdown_report,
)
from project_marl.integrations.issue_sync import (
    GitHubAdapter,
    IssueGraphImporter,
    LinearAdapter,
)
from project_marl.memory.vector_store import EmbeddingEngine
from project_marl.memory.wiki_graph import WikiGraph
from project_marl.orchestrator.api import create_app
from project_marl.orchestrator.coordinator import (
    AutonomousProjectCoordinator,
    OrchestratorConfig,
)


def test_github_and_linear_issue_import_and_pr_ci(monkeypatch) -> None:
    gh = GitHubAdapter(token="test-token")
    gh_issues = gh.parse_issues_payload([
        {
            "number": 10,
            "title": "Build token validator",
            "body": "Implement HMAC validator in `src/auth.py`. Estimate: 3h",
            "labels": [{"name": "P0-critical"}],
            "html_url": "https://github.com/org/repo/issues/10",
        },
        {
            "number": 11,
            "title": "Add auth middleware",
            "body": "Depends on #10. Wire middleware into `src/api.py`.",
            "labels": [{"name": "high"}, {"name": "5h"}],
            "html_url": "https://github.com/org/repo/issues/11",
        },
    ])
    assert len(gh_issues) == 2
    assert gh_issues[0].external_id == "GH-10"
    assert gh_issues[0].priority == 5
    assert gh_issues[0].estimated_duration == 3.0
    assert "GH-10" in gh_issues[1].blocked_by
    assert gh_issues[1].estimated_duration == 5.0

    lin = LinearAdapter(api_key="lin-key")
    lin_issues = lin.parse_linear_payload([
        {
            "identifier": "ENG-101",
            "title": "Refactor graph cache",
            "description": "Update `src/cache.py`",
            "priority": 1,
            "estimate": 4,
            "labels": {"nodes": [{"name": "backend"}]},
            "inverseRelations": {"nodes": []},
        },
        {
            "identifier": "ENG-102",
            "title": "Benchmark cache throughput",
            "description": "Add throughput test",
            "priority": 2,
            "estimate": 2,
            "labels": {"nodes": []},
            "inverseRelations": {"nodes": [{"type": "blocks", "issue": {"identifier": "ENG-101"}}]},
        },
    ])
    assert lin_issues[0].priority == 5
    assert "ENG-101" in lin_issues[1].blocked_by

    # Mock GitHub PR creation + CI Check Runs
    class _FakeResp:
        def __init__(self, data: dict) -> None:
            self._buf = json.dumps(data).encode("utf-8")

        def read(self) -> bytes:
            return self._buf

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    captured_reqs: list[tuple[str, str]] = []

    def fake_urlopen(req, timeout=15.0):
        captured_reqs.append((req.get_method(), req.full_url))
        if req.full_url.endswith("/pulls"):
            body_json = json.loads(req.data.decode("utf-8"))
            assert "Structural Fragility Score" in body_json["body"]
            return _FakeResp({"number": 42, "html_url": "https://github.com/org/repo/pull/42", "state": "open"})
        if req.full_url.endswith("/check-runs"):
            return _FakeResp({
                "check_runs": [
                    {"name": "pytest", "status": "completed", "conclusion": "success"},
                    {"name": "ruff", "status": "completed", "conclusion": "success"},
                ]
            })
        raise AssertionError(f"Unexpected URL: {req.full_url}")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    pr_info = gh.create_pull_request(
        owner="org",
        repo="repo",
        title="feat: auth validator",
        head_branch="agent/dev_0/GH-10",
        fragility_score=1.42,
        conflict_summary="SAFE_TO_MERGE",
    )
    assert pr_info.pr_number == 42
    ci_status = gh.fetch_pr_check_runs("org", "repo", "agent/dev_0/GH-10")
    assert ci_status.status == "success"
    assert ci_status.passed_checks == 2

    # Import into coordinator
    with tempfile.TemporaryDirectory() as tmp_dir:
        coord = AutonomousProjectCoordinator(
            OrchestratorConfig(
                project_id="gh-sync-test",
                repo_dir=tmp_dir,
                worktree_root=str(Path(tmp_dir) / ".worktrees"),
                num_developers=2,
                auto_merge_on_complete=False,
            )
        )
        state = coord.ingest_external_issues(gh_issues)
        assert set(state.tasks.keys()) == {"GH-10", "GH-11"}
        assert state.project_makespan == 8.0
        coord.reset()


def test_bitemporal_wikigraph_and_best_available_embeddings() -> None:
    wiki = WikiGraph()
    wiki.add_module("src/auth.py", "AuthService", "src/auth.py", ["verify"])
    wiki.add_task("GH-10", "Auth PR 1", ["src/auth.py"])
    wiki.add_task("GH-11", "Auth PR 2", ["src/auth.py"])

    wiki.record_pr_outcome("GH-10", ["src/auth.py"], pr_number=101, ci_status="success", summary="Initial JWT", timestamp=1000.0)
    wiki.record_pr_outcome("GH-11", ["src/auth.py"], pr_number=102, ci_status="success", summary="Rotate HMAC", timestamp=2000.0)

    # At t=1500, PR-101 -> src/auth.py is active
    snap_t1 = wiki.query_subgraph_at_time(["src/auth.py"], as_of=1500.0)
    active_t1_srcs = {e["source"] for e in wiki.get_active_edges(as_of=1500.0)}
    assert "PR-101" in active_t1_srcs
    assert "PR-102" not in active_t1_srcs

    # At t=2500, PR-102 supersedes PR-101
    active_t2 = wiki.get_active_edges(as_of=2500.0)
    pr_to_auth = [e for e in active_t2 if e["target"] == "src/auth.py" and e["relation"] == "delivers_pr"]
    assert len(pr_to_auth) == 1
    assert pr_to_auth[0]["source"] == "PR-102"
    assert snap_t1["active_edges_count"] >= 1

    # Round-trip bitemporal serialization
    reloaded = WikiGraph.from_dict(wiki.to_dict())
    assert len(reloaded.pr_history) == 2
    assert len(reloaded.get_active_edges(as_of=1500.0)) == len(wiki.get_active_edges(as_of=1500.0))

    # Offline-safe neural / fallback embedding factory
    engine = EmbeddingEngine.create_best_available(dim=64)
    vec = engine.embed_text("Bitemporal knowledge graph PR telemetry")
    assert vec.ndim == 1
    assert pytest.approx(float(np.linalg.norm(vec)), abs=1e-4) == 1.0


def test_a2a_protocol_and_integration_api_endpoints() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        coord = AutonomousProjectCoordinator(
            OrchestratorConfig(
                project_id="a2a-proj",
                repo_dir=tmp_dir,
                worktree_root=str(Path(tmp_dir) / ".worktrees"),
                num_developers=2,
                auto_merge_on_complete=False,
            )
        )
        app = create_app(coord)
        client = TestClient(app)

        # 1. A2A Agent Card
        card_res = client.get("/.well-known/agent.json")
        assert card_res.status_code == 200
        card = card_res.json()
        assert card["capabilities"]["streaming"] is True
        assert any(s["id"] == "schedule_project" for s in card["skills"])

        # 2. Import GitHub issues via REST endpoint
        imp_res = client.post(
            "/api/integrations/issues/import",
            json={
                "source": "github",
                "issues": [
                    {"number": 1, "title": "Init API", "body": "Estimate: 2h", "labels": [{"name": "P0"}]},
                    {"number": 2, "title": "Add Tests", "body": "Blocked by #1. Estimate: 2h", "labels": []},
                ],
            },
        )
        assert imp_res.status_code == 200
        assert imp_res.json()["tasks_imported"] == 2
        assert imp_res.json()["makespan"] == 4.0

        # 3. Record PR/CI webhook
        pr_res = client.post(
            "/api/integrations/pr/webhook",
            json={"task_id": "GH-1", "pr_number": 77, "ci_status": "success", "summary": "All checks green"},
        )
        assert pr_res.status_code == 200
        assert pr_res.json()["pr_node_id"] == "PR-77"

        # 4. A2A Task submission (JSON + SSE stream)
        a2a_res = client.post(
            "/a2a/tasks",
            json={
                "id": "a2a-job-1",
                "message": {"role": "user", "parts": [{"type": "text", "text": "Schedule auth sprint"}]},
                "steps": 1,
            },
        )
        assert a2a_res.status_code == 200
        a2a_data = a2a_res.json()
        assert a2a_data["id"] == "a2a-job-1"
        assert a2a_data["status"]["state"] == "completed"
        assert len(a2a_data["artifacts"]) == 1

        # Lookup A2A task
        get_res = client.get("/a2a/tasks/a2a-job-1")
        assert get_res.status_code == 200
        assert get_res.json()["id"] == "a2a-job-1"

        # Stream A2A SSE
        sse_res = client.post(
            "/a2a/tasks",
            json={"id": "a2a-job-2", "steps": 1, "stream": True},
            headers={"Accept": "text/event-stream"},
        )
        assert sse_res.status_code == 200
        assert "TaskStatusUpdateEvent" in sse_res.text
        assert "TaskArtifactUpdateEvent" in sse_res.text
        coord.reset()


def test_real_repo_replay_benchmark_on_current_repo() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    evaluator = RealRepoReplayEvaluator(
        repo_dir=str(repo_root),
        stgat_checkpoint=str(repo_root / "checkpoints" / "best_stgat.pt"),
        marl_checkpoint=str(repo_root / "checkpoints" / "mappo_latest.pt"),
        num_developers=2,
    )
    results = evaluator.run_benchmark(max_commits=40, tasks_per_episode=6, num_episodes=2)

    assert results["num_episodes"] == 2
    assert results["or_tools_mean_makespan_hrs"] > 0.0
    assert "CPM" in results["policy_comparison"]
    assert "LPT" in results["policy_comparison"]
    assert "STGAT-MAPPO" in results["policy_comparison"]
    assert "delay_rmse_hrs" in results["stgat_accuracy"]
    md = format_markdown_report(results)
    assert "Real-Repo Multi-PR Replay Benchmark Report" in md
