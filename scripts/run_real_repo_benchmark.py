#!/usr/bin/env python3
"""
CLI Runner for the Real-Repo Multi-PR Replay Benchmark Suite.

Mines historical commit DAG clusters from a real Git repository and evaluates
STGAT-MAPPO, OR-Tools CP-SAT, and classical RCPSP heuristics.

Usage:
    python scripts/run_real_repo_benchmark.py --repo-dir . --episodes 3 --tasks 8
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from project_marl.baselines.real_repo_benchmark import (
    RealRepoReplayEvaluator,
    format_markdown_report,
)
from project_marl.core.logging import setup_logger

logger = setup_logger("run_real_repo_benchmark")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run STGAT-MARL Real-Repo Replay Benchmark")
    parser.add_argument("--repo-dir", type=str, default=".", help="Git repository directory to mine")
    parser.add_argument("--max-commits", type=int, default=60, help="Max historical commits to mine")
    parser.add_argument("--tasks", type=int, default=8, help="Tasks per replayed episode")
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes to replay")
    parser.add_argument("--devs", type=int, default=2, help="Number of parallel developers")
    parser.add_argument("--output-dir", type=str, default="data", help="Output directory for JSON/MD reports")
    args = parser.parse_args()

    evaluator = RealRepoReplayEvaluator(
        repo_dir=args.repo_dir,
        num_developers=args.devs,
    )
    results = evaluator.run_benchmark(
        max_commits=args.max_commits,
        tasks_per_episode=args.tasks,
        num_episodes=args.episodes,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "real_repo_benchmark_results.json"
    md_path = out_dir / "real_repo_benchmark_report.md"

    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    md_report = format_markdown_report(results)
    md_path.write_text(md_report, encoding="utf-8")

    print("\n" + md_report)
    logger.info("Exported real-repo benchmark results to %s and %s", json_path, md_path)


if __name__ == "__main__":
    main()
