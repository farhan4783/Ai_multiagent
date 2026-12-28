"""
Sim-to-Real Online Telemetry Experience Buffer and Calibration Engine.

Captures live orchestrator execution outcomes (MARL step transitions and
STGAT delay/makespan realizations) and performs incremental fine-tuning
for both STGATModel and CTDE MAPPO policies.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any
import time
import numpy as np
import torch
import torch.nn as nn

from project_marl.models.stgat import STGATModel, STGATLoss
from project_marl.agents.policies import MultiAgentActorSwarm
from project_marl.agents.critics import CentralizedCritic
from project_marl.agents.mappo import MAPPORolloutBuffer, MAPPOTrainer
from project_marl.core.logging import setup_logger

logger = setup_logger("calibration")


@dataclass
class MARLTransitionRecord:
    """Single live coordinator step transition for CTDE MAPPO replay."""
    step: int
    global_state: np.ndarray
    observations: Dict[str, np.ndarray]
    actions: Dict[str, int]
    log_probs: Dict[str, float]
    action_masks: Dict[str, np.ndarray]
    state_value: float
    reward: float
    done: bool
    timestamp: float = field(default_factory=time.time)


@dataclass
class STGATOutcomeRecord:
    """Realized project graph outcome for supervised STGAT calibration."""
    task_id: str
    x_seq: List[torch.Tensor]
    semantic_x: Optional[torch.Tensor]
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    task_mask: torch.Tensor
    target_delay: torch.Tensor
    target_is_critical: torch.Tensor
    target_makespan: torch.Tensor
    predicted_delay: float = 0.0
    actual_delay: float = 0.0
    tests_passed: bool = True
    had_conflict: bool = False
    timestamp: float = field(default_factory=time.time)


class OnlineExperienceBuffer:
    """Stores live MARL transitions and realized STGAT outcomes for calibration."""

    def __init__(self, max_records: int = 2000) -> None:
        self.max_records = max_records
        self.marl_transitions: List[MARLTransitionRecord] = []
        self.stgat_outcomes: List[STGATOutcomeRecord] = []

    def add_marl_transition(self, record: MARLTransitionRecord) -> None:
        self.marl_transitions.append(record)
        if len(self.marl_transitions) > self.max_records:
            self.marl_transitions.pop(0)

    def add_stgat_outcome(self, record: STGATOutcomeRecord) -> None:
        self.stgat_outcomes.append(record)
        if len(self.stgat_outcomes) > self.max_records:
            self.stgat_outcomes.pop(0)

    def clear(self) -> None:
        self.marl_transitions.clear()
        self.stgat_outcomes.clear()

    def summary(self) -> Dict[str, Any]:
        avg_reward = (
            float(np.mean([r.reward for r in self.marl_transitions]))
            if self.marl_transitions else 0.0
        )
        avg_abs_delay_err = (
            float(np.mean([abs(r.predicted_delay - r.actual_delay) for r in self.stgat_outcomes]))
            if self.stgat_outcomes else 0.0
        )
        return {
            "marl_transitions": len(self.marl_transitions),
            "stgat_outcomes": len(self.stgat_outcomes),
            "avg_step_reward": round(avg_reward, 4),
            "avg_delay_mae_hrs": round(avg_abs_delay_err, 4),
        }

    def save(self, filepath: str) -> None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "marl_transitions": self.marl_transitions,
            "stgat_outcomes": self.stgat_outcomes,
        }
        torch.save(payload, str(path))
        logger.info("Saved online experience buffer (%d MARL, %d STGAT) to %s",
                    len(self.marl_transitions), len(self.stgat_outcomes), path)

    @classmethod
    def load(cls, filepath: str) -> "OnlineExperienceBuffer":
        payload = torch.load(str(filepath), map_location="cpu", weights_only=False)
        buf = cls()
        buf.marl_transitions = list(payload.get("marl_transitions", []))
        buf.stgat_outcomes = list(payload.get("stgat_outcomes", []))
        return buf


class TelemetryCalibrator:
    """
    Performs incremental sim-to-real fine-tuning on STGATModel and CTDE MAPPO
    using live execution outcomes captured by OnlineExperienceBuffer.
    """

    def calibrate_stgat(
        self,
        model: STGATModel,
        outcomes: List[STGATOutcomeRecord],
        epochs: int = 5,
        lr: float = 5e-4,
        device: str = "cpu",
    ) -> Dict[str, Any]:
        """Fine-tunes STGATModel (including semantic_proj) on realized task delays and makespans."""
        if not outcomes:
            return {"status": "skipped", "reason": "no_stgat_outcomes", "num_samples": 0}

        dev = torch.device(device)
        model.to(dev)
        criterion = STGATLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        def eval_outcomes() -> Dict[str, float]:
            model.eval()
            tot_loss = 0.0
            tot_delay_mse = 0.0
            with torch.no_grad():
                for rec in outcomes:
                    x_seq = [x.to(dev) for x in rec.x_seq]
                    sem_x = rec.semantic_x.to(dev) if rec.semantic_x is not None else None
                    ei = rec.edge_index.to(dev)
                    ea = rec.edge_attr.to(dev)
                    tm = rec.task_mask.to(dev)
                    targets = {
                        "delay": rec.target_delay.to(dev),
                        "is_critical": rec.target_is_critical.to(dev),
                        "makespan": rec.target_makespan.to(dev),
                    }
                    preds = model(x_seq, ei, ea, tm, semantic_x=sem_x)
                    losses = criterion(preds, targets, tm)
                    tot_loss += float(losses["total"].item())
                    tot_delay_mse += float(losses["delay_mse"].item())
            n = max(len(outcomes), 1)
            return {"loss": tot_loss / n, "delay_mse": tot_delay_mse / n}

        before = eval_outcomes()
        model.train()
        for _ in range(epochs):
            for rec in outcomes:
                x_seq = [x.to(dev) for x in rec.x_seq]
                sem_x = rec.semantic_x.to(dev) if rec.semantic_x is not None else None
                ei = rec.edge_index.to(dev)
                ea = rec.edge_attr.to(dev)
                tm = rec.task_mask.to(dev)
                targets = {
                    "delay": rec.target_delay.to(dev),
                    "is_critical": rec.target_is_critical.to(dev),
                    "makespan": rec.target_makespan.to(dev),
                }
                optimizer.zero_grad()
                preds = model(x_seq, ei, ea, tm, semantic_x=sem_x)
                losses = criterion(preds, targets, tm)
                losses["total"].backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

        after = eval_outcomes()
        model.eval()
        return {
            "status": "calibrated",
            "num_samples": len(outcomes),
            "epochs": epochs,
            "initial_loss": round(before["loss"], 4),
            "final_loss": round(after["loss"], 4),
            "initial_delay_mse": round(before["delay_mse"], 4),
            "final_delay_mse": round(after["delay_mse"], 4),
        }

    def calibrate_mappo(
        self,
        swarm: MultiAgentActorSwarm,
        critic: CentralizedCritic,
        transitions: List[MARLTransitionRecord],
        ppo_epochs: int = 4,
        lr_actor: float = 1e-4,
        lr_critic: float = 5e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        device: str = "cpu",
    ) -> Dict[str, Any]:
        """Fine-tunes MultiAgentActorSwarm and CentralizedCritic via CTDE PPO."""
        if len(transitions) < 2:
            return {
                "status": "skipped",
                "reason": "insufficient_marl_transitions",
                "num_transitions": len(transitions),
            }

        dev = torch.device(device)
        first = transitions[0]
        state_dim = int(first.global_state.shape[0])
        agent_obs_dims = {ag: int(obs.shape[0]) for ag, obs in first.observations.items()}
        agent_action_dims = {ag: int(mask.shape[0]) for ag, mask in first.action_masks.items()}

        buffer = MAPPORolloutBuffer(
            buffer_size=len(transitions),
            state_dim=state_dim,
            agent_obs_dims=agent_obs_dims,
            agent_action_dims=agent_action_dims,
            device=dev,
        )

        for rec in transitions:
            buffer.insert(
                state=rec.global_state,
                obs_dict=rec.observations,
                actions_dict=rec.actions,
                log_probs_dict=rec.log_probs,
                value=rec.state_value,
                reward=rec.reward,
                done=rec.done,
                action_masks_dict=rec.action_masks,
            )

        last_rec = transitions[-1]
        with torch.no_grad():
            last_val = float(critic.to(dev).evaluate_state(last_rec.global_state).item())

        buffer.compute_returns_and_advantages(
            last_value=last_val,
            last_done=last_rec.done,
            gamma=gamma,
            gae_lambda=gae_lambda,
        )

        trainer = MAPPOTrainer(
            swarm=swarm,
            critic=critic,
            lr_actor=lr_actor,
            lr_critic=lr_critic,
            ppo_epochs=ppo_epochs,
            batch_size=min(32, len(transitions)),
            device=dev,
        )
        swarm.train()
        metrics = trainer.train_step(buffer)
        swarm.eval()

        return {
            "status": "calibrated",
            "num_transitions": len(transitions),
            "ppo_epochs": ppo_epochs,
            "actor_loss": round(metrics.get("actor_loss", 0.0), 4),
            "critic_loss": round(metrics.get("critic_loss", 0.0), 4),
            "entropy": round(metrics.get("entropy", 0.0), 4),
            "approx_kl": round(metrics.get("approx_kl", 0.0), 4),
        }
