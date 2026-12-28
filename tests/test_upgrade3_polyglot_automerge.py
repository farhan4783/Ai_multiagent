"""
Unit and Integration Tests for Upgrade 3:
Polyglot AST Parser (Python + TypeScript/TSX), PageRank RepoMapGenerator,
Structural 3-Way AST Auto-Merge, and Mandatory Pre-Merge Conflict Gate.
"""

from pathlib import Path
import subprocess
import tempfile
import pytest

from project_marl.core.constants import EdgeType, ExecutionStatus
from project_marl.core.schemas import TaskNode
from project_marl.graph.ast_parser import CodeASTAnalyzer
from project_marl.graph.repo_map import RepoMapGenerator
from project_marl.orchestrator.coordinator import (
    AutonomousProjectCoordinator,
    OrchestratorConfig,
)
from project_marl.workspace.conflict_resolver import ASTConflictResolver
from project_marl.workspace.orchestrator import WorkspaceOrchestrator


def _init_git_repo(repo_path: Path) -> None:
    repo_path.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main"], cwd=str(repo_path), check=True, capture_output=True, stdin=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.name", "Test Agent"], cwd=str(repo_path), check=True, capture_output=True, stdin=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.email", "agent@test.local"], cwd=str(repo_path), check=True, capture_output=True, stdin=subprocess.DEVNULL)

    (repo_path / "app.py").write_text(
        "import os\n\n"
        "def hello():\n"
        "    return 'world'\n\n"
        "def compute(x):\n"
        "    return x + 1\n",
        encoding="utf-8",
    )
    (repo_path / "Widget.tsx").write_text(
        "import React from 'react';\n\n"
        "export interface WidgetProps {\n"
        "  title: string;\n"
        "}\n\n"
        "export function HeaderPanel(props: WidgetProps) {\n"
        "  return <h1>{props.title}</h1>;\n"
        "}\n\n"
        "export function FooterPanel() {\n"
        "  return <footer>v1</footer>;\n"
        "}\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=str(repo_path), check=True, capture_output=True, stdin=subprocess.DEVNULL)
    subprocess.run(["git", "commit", "-m", "Initial polyglot commit"], cwd=str(repo_path), check=True, capture_output=True, stdin=subprocess.DEVNULL)


def test_polyglot_ast_analyzer_on_src_and_web_and_repomap() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    analyzer = CodeASTAnalyzer(root_dir=str(repo_root))
    analyzer.analyze_directory(str(repo_root / "src"))
    analyzer.analyze_directory(str(repo_root / "web" / "src"))

    languages = {m.language for m in analyzer.modules.values()}
    assert "python" in languages
    assert "typescript" in languages

    # Verify web/src/App.tsx and components are parsed with JSX/import edges
    app_mod = next((m for k, m in analyzer.modules.items() if k.endswith("web/src/App.tsx")), None)
    assert app_mod is not None
    assert "React" in str(app_mod.imports) or "react" in app_mod.imports
    assert "GraphVisualizer" in app_mod.functions_called

    edges = analyzer.build_code_dependency_edges()
    assert any(
        e.source.endswith("web/src/App.tsx") and e.target.endswith("GraphVisualizer.tsx")
        for e in edges
    )

    repo_map_gen = RepoMapGenerator(analyzer=analyzer, edges=edges)
    ranked = repo_map_gen.rank_modules(focus_modules=["web/src/App.tsx"])
    assert len(ranked) > 0

    repomap_text = repo_map_gen.generate_repo_map(
        focus_modules=["web/src/App.tsx"],
        max_tokens=300,
    )
    assert "Repository Structural Map" in repomap_text
    assert len(repomap_text) <= 300 * 4 + 200


def test_ast_three_way_automerge_python_and_typescript() -> None:
    resolver = ASTConflictResolver()

    # 1. Python: two agents edit distinct functions + add distinct imports in same file
    py_base = (
        "import os\n\n"
        "def hello():\n"
        "    return 'world'\n\n"
        "def compute(x):\n"
        "    return x + 1\n"
    )
    py_ours = (
        "import os\n"
        "import json\n\n"
        "def hello():\n"
        "    return json.dumps({'msg': 'hi'})\n\n"
        "def compute(x):\n"
        "    return x + 1\n"
    )
    py_theirs = (
        "import os\n"
        "import math\n\n"
        "def hello():\n"
        "    return 'world'\n\n"
        "def compute(x):\n"
        "    return int(math.sqrt(x))\n"
    )
    py_res = resolver.merge_file_three_way(py_base, py_ours, py_theirs, "app.py")
    assert py_res.success is True
    assert "import json" in py_res.merged_content
    assert "import math" in py_res.merged_content
    assert "json.dumps" in py_res.merged_content
    assert "math.sqrt" in py_res.merged_content
    assert "<<<<<<<" not in py_res.merged_content

    # 2. TypeScript/TSX: two agents edit distinct functions in same Widget.tsx
    ts_base = (
        "import React from 'react';\n\n"
        "export function HeaderPanel() {\n"
        "  return <h1>v1</h1>;\n"
        "}\n\n"
        "export function FooterPanel() {\n"
        "  return <footer>v1</footer>;\n"
        "}\n"
    )
    ts_ours = (
        "import React from 'react';\n\n"
        "export function HeaderPanel() {\n"
        "  return <h1>v2-ours</h1>;\n"
        "}\n\n"
        "export function FooterPanel() {\n"
        "  return <footer>v1</footer>;\n"
        "}\n"
    )
    ts_theirs = (
        "import React from 'react';\n\n"
        "export function HeaderPanel() {\n"
        "  return <h1>v1</h1>;\n"
        "}\n\n"
        "export function FooterPanel() {\n"
        "  return <footer>v2-theirs</footer>;\n"
        "}\n"
    )
    ts_report = resolver.analyze_contents(
        {"Widget.tsx": ts_base}, {"Widget.tsx": ts_ours}, {"Widget.tsx": ts_theirs}
    )
    assert ts_report.has_file_collision is True
    assert ts_report.has_symbol_collision is False
    assert ts_report.recommendation == "LOW_RISK_DIFF"

    ts_res = resolver.merge_file_three_way(ts_base, ts_ours, ts_theirs, "Widget.tsx")
    assert ts_res.success is True
    assert "v2-ours" in ts_res.merged_content
    assert "v2-theirs" in ts_res.merged_content
    assert "<<<<<<<" not in ts_res.merged_content


def test_workspace_orchestrator_automerge_across_git_worktrees() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        repo_path = Path(tmp_dir) / "repo"
        _init_git_repo(repo_path)

        orch = WorkspaceOrchestrator(repo_dir=str(repo_path), base_port=22000)
        ws_a = orch.provision_workspace("dev_0", "T-A")
        ws_b = orch.provision_workspace("dev_1", "T-B")

        # Agent A edits hello() and merges into main
        ws_a.mcp_server.write_file(
            "app.py",
            "import os\n\n"
            "def hello():\n"
            "    return 'from_agent_a'\n\n"
            "def compute(x):\n"
            "    return x + 1\n",
        )
        ws_a.mcp_server.git_commit("Agent A updates hello")
        assert orch.teardown_workspace("dev_0", "T-A", merge=True) is True

        # Agent B edits compute() on older base (would conflict line-wise or diverge on app.py)
        ws_b.mcp_server.write_file(
            "app.py",
            "import os\n\n"
            "def hello():\n"
            "    return 'world'\n\n"
            "def compute(x):\n"
            "    return x * 42\n",
        )
        ws_b.mcp_server.git_commit("Agent B updates compute")

        outcome = orch.attempt_ast_auto_merge("dev_1", "T-B")
        assert outcome.success is True
        assert orch.teardown_workspace("dev_1", "T-B", merge=True) is True

        final_app = (repo_path / "app.py").read_text(encoding="utf-8")
        assert "from_agent_a" in final_app
        assert "x * 42" in final_app
        assert "<<<<<<<" not in final_app


def test_coordinator_premerge_gate_blocks_same_symbol_collision() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        repo_path = Path(tmp_dir) / "repo"
        _init_git_repo(repo_path)

        cfg = OrchestratorConfig(
            project_id="conflict-gate-test",
            repo_dir=str(repo_path),
            worktree_root=str(Path(tmp_dir) / ".worktrees"),
            num_developers=2,
            auto_merge_on_complete=True,
            auto_resolve_ast_conflicts=True,
            policy_mode="heuristic",
        )
        coord = AutonomousProjectCoordinator(cfg)
        tasks = [
            TaskNode(
                task_id="T1",
                title="Update compute A",
                estimated_duration=1.0,
                impacted_modules=["app.py"],
                priority=5,
            ),
            TaskNode(
                task_id="T2",
                title="Update compute B",
                estimated_duration=2.0,
                impacted_modules=["app.py"],
                priority=4,
            ),
        ]
        coord.ingest_project(tasks=tasks, analyze_code=True)

        events: list[dict] = []
        coord.register_callback(events.append)

        # Provision both worktrees directly on the same base commit and make conflicting edits to compute()
        ws1 = coord.workspace_orchestrator.provision_workspace("developer_agent_0", "T1")
        ws2 = coord.workspace_orchestrator.provision_workspace("developer_agent_1", "T2")

        ws1.mcp_server.write_file(
            "app.py",
            "import os\n\ndef hello():\n    return 'world'\n\ndef compute(x):\n    return x + 100\n",
        )
        ws1.mcp_server.git_commit("T1 changes compute")

        ws2.mcp_server.write_file(
            "app.py",
            "import os\n\ndef hello():\n    return 'world'\n\ndef compute(x):\n    return x - 999\n",
        )
        ws2.mcp_server.git_commit("T2 changes compute differently")

        # T1 lands cleanly on main
        assert coord._finalize_task_sandbox("developer_agent_0", tasks[0]) is True
        tasks[0].status = ExecutionStatus.COMPLETED

        # T2 collides on compute() -> mandatory gate MUST block merge and escalate
        merged_t2 = coord._finalize_task_sandbox("developer_agent_1", tasks[1])
        assert merged_t2 is False
        assert tasks[1].status == ExecutionStatus.BLOCKED
        assert "T2" in coord.pending_conflict_reports
        assert coord.pending_conflict_reports["T2"]["status"] == "BLOCKING_MERGE_DISPUTE"
        assert coord.task_conflict_risks["T2"] >= 0.70
        assert any(e["event_type"] == "MERGE_CONFLICT_BLOCKED" for e in events)
        assert "<<<<<<<" not in (repo_path / "app.py").read_text(encoding="utf-8")

        coord.reset()
