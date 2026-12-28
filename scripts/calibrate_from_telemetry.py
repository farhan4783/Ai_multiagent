#!/usr/bin/env python3
"""
Sim-to-Real Calibration Runner for STGAT-MARL.

Fine-tunes STGATModel (including the semantic context projection) and CTDE MAPPO
from an exported OnlineExperienceBuffer or by executing a live replay rollout
in a temporary sandboxed coordinator session.

Usage:
    python scripts/calibrate_from_telemetry.py --experience-file data/live_experience.pt
    python scripts/calibrate_from_telemetry.py --simulate-live --steps 12
"""

import argparse
import os
import sys
import tempfile
from pathlib import Path
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from project_marl.agents.mappo import MAPPOTrainer
from project_marl.core.schemas import TaskNode
from project_marl.orchestrator.calibration import OnlineExperienceBuffer, TelemetryCalibrator
from project_marl.orchestrator.coordinator import AutonomousProjectCoordinator, OrchestratorConfig
from project_marl.core.logging import setup_logger

logger = setup_logger("calibrate_from_telemetry")


def _default_tasks() -> list[TaskNode]:
    return [
        TaskNode(task_id="CAL-01", title="Core Schema Setup", estimated_duration=2.0, impacted_modules=["src/core.py"], priority=5),
        TaskNode(task_id="CAL-02", title="API Auth Service", estimated_duration=3.0, predecessors=["CAL-01"], impacted_modules=["src/auth.py"], priority=4),
        TaskNode(task_id="CAL-03", title="Worker Pipeline", estimated_duration=2.0, predecessors=["CAL-01"], impacted_modules=["src/worker.py"], priority=3),
        TaskNode(task_id="CAL-04", title="End-to-End Tests", estimated_duration=2.0, predecessors=["CAL-02", "CAL-03"], impacted_modules=["tests/test_cal.py"], priority=5),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate STGAT and MAPPO from live telemetry")
    parser.add_argument("--experience-file", type=str, default=None, help="Path to saved OnlineExperienceBuffer (.pt)")
    parser.add_argument("--stgat-checkpoint", type=str, default="checkpoints/best_stgat.pt", help="Input STGAT checkpoint")
    parser.add_argument("--marl-checkpoint", type=str, default="checkpoints/mappo_latest.pt", help="Input MAPPO checkpoint")
    parser.add_argument("--output-stgat", type=str, default="checkpoints/stgat_calibrated.pt", help="Output calibrated STGAT path")
    parser.add_argument("--output-marl", type=str, default="checkpoints/mappo_calibrated.pt", help="Output calibrated MAPPO path")
    parser.add_argument("--stgat-epochs", type=int, default=5, help="STGAT fine-tuning epochs")
    parser.add_argument("--ppo-epochs", type=int, default=4, help="MAPPO fine-tuning epochs")
    parser.add_argument("--simulate-live", action="store_true", help="Run a temporary live coordinator rollout if no experience file is supplied")
    parser.add_argument("--steps", type=int, default=12, help="Number of coordinator steps to run when --simulate-live is set")
    args = parser.parse_args()

    tmp_dir = tempfile.mkdtemp(prefix="stgat_cal_")
    cfg = OrchestratorConfig(
        project_id="telemetry-calibration",
        repo_dir=tmp_dir,
        worktree_root=str(Path(tmp_dir) / ".worktrees"),
        num_developers=2,
        stgat_checkpoint=args.stgat_checkpoint,
        marl_checkpoint=args.marl_checkpoint,
        auto_merge_on_complete=False,
        policy_mode="mappo",
    )
    coordinator = AutonomousProjectCoordinator(cfg)

    if args.experience_file and Path(args.experience_file).exists():
        coordinator.experience_buffer = OnlineExperienceBuffer.load(args.experience_file)
        logger.info("Loaded experience buffer from %s", args.experience_file)
    elif args.simulate_live or not args.experience_file:
        coordinator.ingest_project(tasks=_default_tasks(), analyze_code=False)
        for _ in range(args.steps):
            summary = coordinator.step()
            if summary["pending_tasks_count"] == 0 and summary["active_tasks_count"] == 0:
                break
        coordinator.reset()

    summary_before = coordinator.experience_buffer.summary()
    logger.info("Experience Buffer Summary: %s", summary_before)

    metrics = coordinator.calibrate_from_experience(
        stgat_epochs=args.stgat_epochs,
        ppo_epochs=args.ppo_epochs,
    )

    if coordinator.stgat_model is not None and metrics["stgat"].get("status") == "calibrated":
        Path(args.output_stgat).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": coordinator.stgat_model.state_dict(),
                "calibration_metrics": metrics["stgat"],
            },
            args.output_stgat,
        )
        logger.info("Saved calibrated STGAT checkpoint to %s", args.output_stgat)

    if (
        coordinator.marl_swarm is not None
        and coordinator.centralized_critic is not None
        and metrics["mappo"].get("status") == "calibrated"
    ):
        trainer = MAPPOTrainer(
            swarm=coordinator.marl_swarm,
            critic=coordinator.centralized_critic,
        )
        trainer.save_checkpoint(args.output_marl)

    print("\n" + "=" * 60)
    print("      SIM-TO-REAL TELEMETRY CALIBRATION RESULTS")
    print("=" * 60)
    print(f"  Experience Summary: {summary_before}")
    print(f"  STGAT Calibration:  {metrics['stgat']}")
    print(f"  MAPPO Calibration:  {metrics['mappo']}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
