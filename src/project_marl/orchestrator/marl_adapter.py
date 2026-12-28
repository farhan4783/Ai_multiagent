"""
Observation, Action-Mask, and Global-State Adapter bridging
AutonomousProjectCoordinator with the CTDE MultiAgentActorSwarm and CentralizedCritic.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import torch

from project_marl.core.constants import ExecutionStatus, AgentRole
from project_marl.core.schemas import TaskNode, AgentState
from project_marl.graph.builder import ProjectGraphBuilder
from project_marl.agents.policies import MultiAgentActorSwarm
from project_marl.agents.critics import CentralizedCritic
from project_marl.sim.project_env import PM_WEIGHT_PRESETS
from project_marl.core.logging import setup_logger

logger = setup_logger("marl_adapter")

PM_PRESET_NAMES: Dict[int, str] = {
    0: "Speed Priority",
    1: "Balanced",
    2: "Quality & Safety Priority",
    3: "Resource Efficiency Priority",
}

DEV_MODE_NAMES: Dict[int, str] = {
    0: "Aggressive",
    1: "Balanced",
    2: "Conservative",
}


@dataclass
class MARLStepDecision:
    """Structured output of a live CTDE MARL inference pass."""
    pm_preset: int
    pm_preset_name: str
    reward_weights: List[float]
    risk_target_task_id: Optional[str]
    risk_buffer_hours: float
    dispatches: List[Tuple[str, str]]  # [(task_id, dev_id), ...]
    dev_modes: Dict[str, int]
    raw_observations: Dict[str, np.ndarray]
    raw_action_masks: Dict[str, np.ndarray]
    raw_actions: Dict[str, int]
    raw_log_probs: Dict[str, float]
    global_state: np.ndarray
    state_value: float


class CoordinatorObsAdapter:
    """
    Translates live coordinator graph state, STGAT predictions, and sandboxed agent states
    into exact observation tensors, binary action masks, and centralized state vectors
    compatible with MultiAgentActorSwarm and CentralizedCritic.

    Handles both exact-match dimensions and larger live projects/swarms via priority
    slot windowing into the checkpoint's (max_tasks, num_developers) dimensions.
    """

    def __init__(
        self,
        model_max_tasks: int,
        model_num_devs: int,
        deadline_factor: float = 1.35,
    ) -> None:
        self.max_tasks = model_max_tasks
        self.num_developers = model_num_devs
        self.deadline_factor = deadline_factor

        self.sched_obs_dim = 6 + 4 * self.max_tasks + 5 * self.num_developers + 3
        self.risk_obs_dim = 5 * self.max_tasks + 3
        self.dev_obs_dim = self.num_developers + 3 + 6 + 3
        self.pm_obs_dim = 13
        self.state_dim = 8 + 5 * self.num_developers + 8 * self.max_tasks + 5 + 1

    def build_slot_mappings(
        self,
        graph_builder: ProjectGraphBuilder,
        agent_states: Dict[str, AgentState],
        active_dispatches: Dict[str, str],
        latest_predictions: Dict[str, Any],
    ) -> Tuple[List[str], List[str]]:
        """
        Selects ordered task IDs (up to model max_tasks) and developer IDs (up to model num_devs).
        Prioritizes ready, in-progress, and pending high-fragility/critical tasks so active
        candidates always fit inside the policy's slot window.
        """
        completed_ids = {
            t.task_id for t in graph_builder.tasks.values()
            if t.status == ExecutionStatus.COMPLETED
        }
        task_preds = latest_predictions.get("task_predictions", {})

        def task_slot_priority(task: TaskNode) -> Tuple[int, int, float, float, str]:
            is_ready = task.is_ready(completed_ids) and task.task_id not in active_dispatches
            is_active = task.status == ExecutionStatus.IN_PROGRESS
            is_pending = task.status == ExecutionStatus.PENDING
            tier = 0 if is_ready else (1 if is_active else (2 if is_pending else 3))
            frag = float(task_preds.get(task.task_id, {}).get("fragility_score", 0.0))
            return (tier, -task.priority, -frag, task.total_slack, task.task_id)

        sorted_tasks = sorted(graph_builder.tasks.values(), key=task_slot_priority)
        slot_tasks = [t.task_id for t in sorted_tasks[: self.max_tasks]]

        # Order developers: idle first if live count exceeds checkpoint slot count, else natural order
        dev_ids = sorted(
            [aid for aid, st in agent_states.items() if st.role == AgentRole.DEVELOPER]
        )
        if len(dev_ids) > self.num_developers:
            dev_ids.sort(key=lambda d: (0 if agent_states[d].is_idle else 1, d))
        slot_devs = dev_ids[: self.num_developers]

        return slot_tasks, slot_devs

    def encode_observations_and_masks(
        self,
        graph_builder: ProjectGraphBuilder,
        agent_states: Dict[str, AgentState],
        active_dispatches: Dict[str, str],
        latest_predictions: Dict[str, Any],
        task_buffers: Dict[str, float],
        dev_modes: Dict[str, int],
        active_weights: np.ndarray,
        current_step: int,
        total_conflicts: int = 0,
        active_conflicts: int = 0,
        total_tests_passed: int = 0,
        total_regressions: int = 0,
        dev_tasks_completed: Optional[Dict[str, int]] = None,
        dev_recent_fails: Optional[Dict[str, float]] = None,
        task_conflict_risks: Optional[Dict[str, float]] = None,
        allow_noop_when_idle: bool = False,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray, List[str], List[str]]:
        """
        Builds observations, binary action masks, and centralized critic state vector.
        """
        slot_tasks, slot_devs = self.build_slot_mappings(
            graph_builder, agent_states, active_dispatches, latest_predictions
        )
        dev_tasks_completed = dev_tasks_completed or {}
        dev_recent_fails = dev_recent_fails or {}

        tasks = graph_builder.tasks
        num_tasks_actual = len(slot_tasks)
        completed_ids = {
            t.task_id for t in tasks.values() if t.status == ExecutionStatus.COMPLETED
        }
        ready_set = {
            t.task_id for t in tasks.values()
            if t.is_ready(completed_ids) and t.task_id not in active_dispatches
        }
        task_preds = latest_predictions.get("task_predictions", {})

        # Compute deadline and current elapsed time proxy
        cpm_makespan = max(
            [t.early_finish for t in tasks.values()] or [1.0]
        )
        deadline = max(cpm_makespan * self.deadline_factor, 1.0)
        current_time = float(current_step)

        # Build pairwise coupling intensity from graph edges + live conflict risks
        task_coupling = self._compute_task_coupling_vector(
            slot_tasks, graph_builder, task_preds, task_conflict_risks=task_conflict_risks
        )

        # 1. Scheduling Observation
        sched_obs = np.zeros(self.sched_obs_dim, dtype=np.float32)
        n = max(num_tasks_actual, 1)
        slot_task_objs = [tasks[tid] for tid in slot_tasks]
        pending_cnt = sum(1 for t in slot_task_objs if t.status == ExecutionStatus.PENDING)
        in_prog_cnt = sum(1 for t in slot_task_objs if t.status == ExecutionStatus.IN_PROGRESS)
        done_cnt = sum(1 for t in slot_task_objs if t.status == ExecutionStatus.COMPLETED)
        blocked_cnt = sum(1 for t in slot_task_objs if t.status == ExecutionStatus.BLOCKED)
        crit_ready_cnt = sum(1 for t in slot_task_objs if t.task_id in ready_set and t.is_critical)

        avg_prog = (
            float(np.mean([
                min(1.0, t.elapsed_duration / max(t.estimated_duration, 0.1))
                for t in slot_task_objs
            ]))
            if slot_task_objs else 0.0
        )

        sched_obs[0] = pending_cnt / n
        sched_obs[1] = in_prog_cnt / n
        sched_obs[2] = done_cnt / n
        sched_obs[3] = blocked_cnt / n
        sched_obs[4] = crit_ready_cnt / n
        sched_obs[5] = avg_prog

        idx = 6
        for i, tid in enumerate(slot_tasks):
            if tid in ready_set:
                sched_obs[idx + i] = 1.0
        idx += self.max_tasks

        for i, tid in enumerate(slot_tasks):
            sched_obs[idx + i] = min(tasks[tid].estimated_duration / 40.0, 3.0)
        idx += self.max_tasks

        for i, tid in enumerate(slot_tasks):
            crit_prob = float(task_preds.get(tid, {}).get("critical_path_prob", 0.0))
            if tasks[tid].is_critical or crit_prob > 0.6:
                sched_obs[idx + i] = 1.0
        idx += self.max_tasks

        for i, tid in enumerate(slot_tasks):
            sched_obs[idx + i] = min(tasks[tid].total_slack / 20.0, 3.0)
        idx += self.max_tasks

        for m in range(self.num_developers):
            if m < len(slot_devs):
                did = slot_devs[m]
                st = agent_states[did]
                curr = st.current_task_id
                sched_obs[idx] = 1.0 if st.is_idle else 0.0
                sched_obs[idx + 1] = dev_modes.get(did, 1) / 2.0
                sched_obs[idx + 2] = st.health_score
                sched_obs[idx + 3] = (slot_tasks.index(curr) / self.max_tasks) if curr in slot_tasks else -1.0
                if curr and curr in tasks:
                    rem = max(0.0, tasks[curr].estimated_duration - tasks[curr].elapsed_duration)
                    sched_obs[idx + 4] = min(rem / 20.0, 3.0)
            else:
                sched_obs[idx] = 0.0
                sched_obs[idx + 3] = -1.0
            idx += 5

        sched_obs[idx] = min(current_time / deadline, 3.0)
        sched_obs[idx + 1] = len(completed_ids) / max(len(tasks), 1)
        sched_obs[idx + 2] = min(active_conflicts / 5.0, 2.0)

        # 2. Risk Observation
        risk_obs = np.zeros(self.risk_obs_dim, dtype=np.float32)
        r_idx = 0
        for i, tid in enumerate(slot_tasks):
            crit_prob = float(task_preds.get(tid, {}).get("critical_path_prob", 0.0))
            if tasks[tid].is_critical or crit_prob > 0.6:
                risk_obs[r_idx + i] = 1.0
        r_idx += self.max_tasks

        for i, tid in enumerate(slot_tasks):
            risk_obs[r_idx + i] = min(tasks[tid].total_slack / 20.0, 3.0)
        r_idx += self.max_tasks

        for i, tid in enumerate(slot_tasks):
            delay_mu = float(task_preds.get(tid, {}).get("delay_mean_hrs", 0.0))
            est_fail = max(tasks[tid].historical_failure_rate, min(1.0, max(0.0, delay_mu) / 10.0))
            risk_obs[r_idx + i] = est_fail
        r_idx += self.max_tasks

        for i, tid in enumerate(slot_tasks):
            risk_obs[r_idx + i] = min(task_buffers.get(tid, 0.0) / 10.0, 2.0)
        r_idx += self.max_tasks

        for i in range(num_tasks_actual):
            risk_obs[r_idx + i] = task_coupling[i]
        r_idx += self.max_tasks

        avg_fragility = float(latest_predictions.get("avg_fragility", 0.0))
        crit_tasks = [t for t in tasks.values() if t.is_critical]
        crit_done = sum(1 for t in crit_tasks if t.task_id in completed_ids)
        risk_obs[r_idx] = min(avg_fragility / 10.0, 3.0)
        risk_obs[r_idx + 1] = min(active_conflicts / 5.0, 2.0)
        risk_obs[r_idx + 2] = crit_done / max(len(crit_tasks), 1)

        # 3. Developer Observations
        dev_observations: Dict[str, np.ndarray] = {}
        for m, did in enumerate(slot_devs):
            dev_observations[f"developer_agent_{m}"] = self._encode_dev_obs(
                slot_idx=m,
                dev_id=did,
                agent_states=agent_states,
                tasks=tasks,
                dev_modes=dev_modes,
                total_conflicts=total_conflicts,
                dev_tasks_completed=dev_tasks_completed,
                dev_recent_fails=dev_recent_fails,
            )

        # 4. PM Observation
        pm_obs = np.zeros(self.pm_obs_dim, dtype=np.float32)
        total_n = max(len(tasks), 1)
        idle_count = sum(
            1 for did in slot_devs if agent_states[did].is_idle
        )
        avg_health = (
            float(np.mean([agent_states[did].health_score for did in slot_devs]))
            if slot_devs else 1.0
        )
        pm_obs[0] = len(completed_ids) / total_n
        pm_obs[1] = min(current_time / deadline, 3.0)
        pm_obs[2] = 1.0 if current_time > deadline else 0.0
        pm_obs[3] = min(total_tests_passed / total_n, 2.0)
        pm_obs[4] = min(total_regressions / total_n, 2.0)
        pm_obs[5] = min(total_conflicts / 10.0, 2.0)
        pm_obs[6] = idle_count / max(len(slot_devs), 1)
        pm_obs[7] = avg_health
        pm_obs[8:13] = active_weights[:5]

        observations: Dict[str, np.ndarray] = {
            "scheduling_agent": sched_obs,
            "risk_agent": risk_obs,
            **dev_observations,
            "pm_agent": pm_obs,
        }

        # Action Masks
        sched_mask = np.zeros(self.max_tasks * self.num_developers + 1, dtype=np.float32)
        valid_pairs = 0
        for t_idx, tid in enumerate(slot_tasks):
            if tid in ready_set:
                for d_idx, did in enumerate(slot_devs):
                    if agent_states[did].is_idle:
                        sched_mask[t_idx * self.num_developers + d_idx] = 1.0
                        valid_pairs += 1

        # Prevent deadlock if zero tasks are active while ready tasks & idle devs exist
        if allow_noop_when_idle or valid_pairs == 0 or len(active_dispatches) > 0:
            sched_mask[self.max_tasks * self.num_developers] = 1.0

        risk_mask = np.zeros(self.max_tasks + 1, dtype=np.float32)
        for t_idx, tid in enumerate(slot_tasks):
            task = tasks[tid]
            # Allow buffering pending tasks that haven't already been heavily buffered
            max_buf = max(2.0, task.estimated_duration * 0.5)
            if task.status == ExecutionStatus.PENDING and task_buffers.get(tid, 0.0) < max_buf:
                risk_mask[t_idx] = 1.0
        risk_mask[self.max_tasks] = 1.0  # NO_OP always valid

        action_masks: Dict[str, np.ndarray] = {
            "scheduling_agent": sched_mask,
            "risk_agent": risk_mask,
            **{f"developer_agent_{m}": np.ones(3, dtype=np.float32) for m in range(len(slot_devs))},
            "pm_agent": np.ones(4, dtype=np.float32),
        }

        # Global Centralized State
        global_state = self._encode_global_state(
            tasks=tasks,
            slot_tasks=slot_tasks,
            slot_devs=slot_devs,
            agent_states=agent_states,
            completed_ids=completed_ids,
            ready_set=ready_set,
            task_buffers=task_buffers,
            dev_modes=dev_modes,
            active_weights=active_weights,
            avg_fragility=avg_fragility,
            current_time=current_time,
            deadline=deadline,
            current_step=current_step,
            total_conflicts=total_conflicts,
            active_conflicts=active_conflicts,
            total_tests_passed=total_tests_passed,
            total_regressions=total_regressions,
            dev_tasks_completed=dev_tasks_completed,
            dev_recent_fails=dev_recent_fails,
        )

        return observations, action_masks, global_state, slot_tasks, slot_devs

    def encode_live_dev_observation(
        self,
        dev_id: str,
        slot_idx: int,
        agent_states: Dict[str, AgentState],
        tasks: Dict[str, TaskNode],
        dev_modes: Dict[str, int],
        total_conflicts: int,
        dev_tasks_completed: Dict[str, int],
        dev_recent_fails: Dict[str, float],
    ) -> np.ndarray:
        """Encodes observation for any live developer (supporting > model_num_devs via slot clamping)."""
        return self._encode_dev_obs(
            slot_idx=slot_idx % max(self.num_developers, 1),
            dev_id=dev_id,
            agent_states=agent_states,
            tasks=tasks,
            dev_modes=dev_modes,
            total_conflicts=total_conflicts,
            dev_tasks_completed=dev_tasks_completed,
            dev_recent_fails=dev_recent_fails,
        )

    def _encode_dev_obs(
        self,
        slot_idx: int,
        dev_id: str,
        agent_states: Dict[str, AgentState],
        tasks: Dict[str, TaskNode],
        dev_modes: Dict[str, int],
        total_conflicts: int,
        dev_tasks_completed: Dict[str, int],
        dev_recent_fails: Dict[str, float],
    ) -> np.ndarray:
        obs = np.zeros(self.dev_obs_dim, dtype=np.float32)
        if 0 <= slot_idx < self.num_developers:
            obs[slot_idx] = 1.0
        idx = self.num_developers

        st = agent_states[dev_id]
        curr = st.current_task_id
        obs[idx] = 1.0 if st.is_idle else 0.0
        obs[idx + 1] = dev_modes.get(dev_id, 1) / 2.0
        obs[idx + 2] = st.health_score
        idx += 3

        if curr and curr in tasks:
            task = tasks[curr]
            tot_dur = max(task.estimated_duration, 0.1)
            rem = max(0.0, tot_dur - task.elapsed_duration)
            obs[idx] = 1.0
            obs[idx + 1] = min(task.estimated_duration / 40.0, 3.0)
            obs[idx + 2] = min(rem / tot_dur, 1.0)
            obs[idx + 3] = 1.0 if task.is_critical else 0.0
            obs[idx + 4] = task.historical_failure_rate
            obs[idx + 5] = min(len(task.impacted_modules) / 5.0, 2.0)
        idx += 6

        obs[idx] = min(total_conflicts / 10.0, 2.0)
        obs[idx + 1] = min(dev_tasks_completed.get(dev_id, 0) / 10.0, 3.0)
        obs[idx + 2] = dev_recent_fails.get(dev_id, 0.0)
        return obs

    def _compute_task_coupling_vector(
        self,
        slot_tasks: List[str],
        graph_builder: ProjectGraphBuilder,
        task_preds: Dict[str, Any],
        task_conflict_risks: Optional[Dict[str, float]] = None,
    ) -> np.ndarray:
        coupling = np.zeros(len(slot_tasks), dtype=np.float32)
        conflict_risks = task_conflict_risks or {}
        for i, tid_i in enumerate(slot_tasks):
            mods_i = set(graph_builder.tasks[tid_i].impacted_modules)
            overlap_score = 0.0
            for j, tid_j in enumerate(slot_tasks):
                if i == j:
                    continue
                mods_j = set(graph_builder.tasks[tid_j].impacted_modules)
                if mods_i.intersection(mods_j):
                    overlap_score += 0.5 * len(mods_i.intersection(mods_j))
            frag = float(task_preds.get(tid_i, {}).get("fragility_score", 0.0))
            live_conflict = float(conflict_risks.get(tid_i, 0.0)) * 2.0
            coupling[i] = min((overlap_score + frag + live_conflict) / 5.0, 3.0)
        return coupling

    def _encode_global_state(
        self,
        tasks: Dict[str, TaskNode],
        slot_tasks: List[str],
        slot_devs: List[str],
        agent_states: Dict[str, AgentState],
        completed_ids: set[str],
        ready_set: set[str],
        task_buffers: Dict[str, float],
        dev_modes: Dict[str, int],
        active_weights: np.ndarray,
        avg_fragility: float,
        current_time: float,
        deadline: float,
        current_step: int,
        total_conflicts: int,
        active_conflicts: int,
        total_tests_passed: int,
        total_regressions: int,
        dev_tasks_completed: Dict[str, int],
        dev_recent_fails: Dict[str, float],
    ) -> np.ndarray:
        s = np.zeros(self.state_dim, dtype=np.float32)
        n = max(len(tasks), 1)
        s[0] = len(completed_ids) / n
        s[1] = min(current_time / deadline, 3.0)
        s[2] = 1.0 if current_time > deadline else 0.0
        s[3] = min(total_tests_passed / n, 2.0)
        s[4] = min(total_regressions / n, 2.0)
        s[5] = min(total_conflicts / 10.0, 2.0)
        s[6] = min(active_conflicts / 5.0, 2.0)
        s[7] = min(current_step / 100.0, 1.0)
        idx = 8

        for m in range(self.num_developers):
            if m < len(slot_devs):
                did = slot_devs[m]
                st = agent_states[did]
                s[idx] = 1.0 if st.is_idle else 0.0
                s[idx + 1] = dev_modes.get(did, 1) / 2.0
                s[idx + 2] = st.health_score
                s[idx + 3] = min(dev_tasks_completed.get(did, 0) / 10.0, 3.0)
                s[idx + 4] = dev_recent_fails.get(did, 0.0)
            idx += 5

        for i in range(self.max_tasks):
            if i < len(slot_tasks):
                tid = slot_tasks[i]
                task = tasks[tid]
                s[idx] = 1.0 if tid in ready_set else 0.0
                s[idx + 1] = 1.0 if tid in completed_ids else 0.0
                s[idx + 2] = 1.0 if task.status == ExecutionStatus.IN_PROGRESS else 0.0
                s[idx + 3] = 1.0 if task.is_critical else 0.0
                s[idx + 4] = min(task.estimated_duration / 40.0, 3.0)
                s[idx + 5] = min(task.total_slack / 20.0, 3.0)
                s[idx + 6] = task.historical_failure_rate
                s[idx + 7] = min(task_buffers.get(tid, 0.0) / 10.0, 2.0)
            idx += 8

        s[idx: idx + 5] = active_weights[:5]
        idx += 5
        s[idx] = min(avg_fragility / 10.0, 3.0)
        return s

    @torch.no_grad()
    def select_actions(
        self,
        swarm: MultiAgentActorSwarm,
        critic: Optional[CentralizedCritic],
        graph_builder: ProjectGraphBuilder,
        agent_states: Dict[str, AgentState],
        active_dispatches: Dict[str, str],
        latest_predictions: Dict[str, Any],
        task_buffers: Dict[str, float],
        dev_modes: Dict[str, int],
        active_weights: np.ndarray,
        current_step: int,
        deterministic: bool = True,
        total_conflicts: int = 0,
        active_conflicts: int = 0,
        total_tests_passed: int = 0,
        total_regressions: int = 0,
        dev_tasks_completed: Optional[Dict[str, int]] = None,
        dev_recent_fails: Optional[Dict[str, float]] = None,
        task_conflict_risks: Optional[Dict[str, float]] = None,
    ) -> MARLStepDecision:
        """
        Executes a full CTDE MARL inference pass across PM, Risk, Scheduling (iterative SGS),
        and Developer actors, returning concrete dispatch & policy decisions alongside the
        raw rollout transition tensors.
        """
        swarm.eval()
        dev_tasks_completed = dev_tasks_completed or {}
        dev_recent_fails = dev_recent_fails or {}

        obs, masks, global_state, slot_tasks, slot_devs = self.encode_observations_and_masks(
            graph_builder=graph_builder,
            agent_states=agent_states,
            active_dispatches=active_dispatches,
            latest_predictions=latest_predictions,
            task_buffers=task_buffers,
            dev_modes=dev_modes,
            active_weights=active_weights,
            current_step=current_step,
            total_conflicts=total_conflicts,
            active_conflicts=active_conflicts,
            total_tests_passed=total_tests_passed,
            total_regressions=total_regressions,
            dev_tasks_completed=dev_tasks_completed,
            dev_recent_fails=dev_recent_fails,
            task_conflict_risks=task_conflict_risks,
            allow_noop_when_idle=False,
        )

        actions, log_probs, _ = swarm.act(obs, masks, deterministic=deterministic)
        state_val = float(critic.evaluate_state(global_state).item()) if critic is not None else 0.0

        # 1. PM Preset
        pm_preset = int(actions.get("pm_agent", 1))
        if pm_preset not in PM_WEIGHT_PRESETS:
            pm_preset = 1
        reward_weights = PM_WEIGHT_PRESETS[pm_preset].tolist()

        # 2. Risk Agent Buffer Target
        risk_act = int(actions.get("risk_agent", self.max_tasks))
        risk_target_task_id: Optional[str] = None
        risk_buffer_hours = 0.0
        if 0 <= risk_act < len(slot_tasks):
            candidate_tid = slot_tasks[risk_act]
            task_obj = graph_builder.tasks[candidate_tid]
            if task_obj.status == ExecutionStatus.PENDING:
                risk_target_task_id = candidate_tid
                risk_buffer_hours = round(max(1.0, task_obj.estimated_duration * 0.20), 1)

        # 3. Iterative Masked Scheduling Dispatch (Schedule Generation Scheme)
        # Tracks virtual dispatches within this step so all idle devs can be fed
        dispatches: List[Tuple[str, str]] = []
        virtual_dispatches = dict(active_dispatches)
        virtual_idle = {did: st.is_idle for did, st in agent_states.items() if st.role == AgentRole.DEVELOPER}

        # First dispatch comes from primary SchedulingActor sample above
        first_sched_act = int(actions.get("scheduling_agent", self.max_tasks * self.num_developers))
        if 0 <= first_sched_act < self.max_tasks * self.num_developers:
            t_slot = first_sched_act // self.num_developers
            d_slot = first_sched_act % self.num_developers
            if t_slot < len(slot_tasks) and d_slot < len(slot_devs):
                tid = slot_tasks[t_slot]
                did = slot_devs[d_slot]
                if virtual_idle.get(did, False) and tid not in virtual_dispatches:
                    dispatches.append((tid, did))
                    virtual_dispatches[tid] = did
                    virtual_idle[did] = False

        # Continue dispatching additional idle developers in the same step if ready tasks exist
        max_extra = max(len(virtual_idle) - len(dispatches), 0)
        for _ in range(max_extra):
            if not any(virtual_idle.values()):
                break
            # Build virtual agent_states view for subsequent SGS picks
            virtual_states = {
                aid: (
                    st.model_copy(update={"is_idle": virtual_idle[aid]})
                    if aid in virtual_idle
                    else st
                )
                for aid, st in agent_states.items()
            }
            sub_obs, sub_masks, _, sub_slot_tasks, sub_slot_devs = self.encode_observations_and_masks(
                graph_builder=graph_builder,
                agent_states=virtual_states,
                active_dispatches=virtual_dispatches,
                latest_predictions=latest_predictions,
                task_buffers=task_buffers,
                dev_modes=dev_modes,
                active_weights=np.array(reward_weights, dtype=np.float32),
                current_step=current_step,
                total_conflicts=total_conflicts,
                active_conflicts=active_conflicts,
                total_tests_passed=total_tests_passed,
                total_regressions=total_regressions,
                dev_tasks_completed=dev_tasks_completed,
                dev_recent_fails=dev_recent_fails,
                allow_noop_when_idle=True,
            )
            # Check if any valid dispatch pair exists
            sched_m = sub_masks["scheduling_agent"]
            if sched_m[:-1].sum() == 0:
                break
            sub_act, _, _ = swarm.sched_actor.sample(
                sub_obs["scheduling_agent"], sched_m, deterministic=deterministic
            )
            act_int = int(sub_act.item())
            if act_int >= self.max_tasks * self.num_developers:
                break
            t_slot = act_int // self.num_developers
            d_slot = act_int % self.num_developers
            if t_slot >= len(sub_slot_tasks) or d_slot >= len(sub_slot_devs):
                break
            tid = sub_slot_tasks[t_slot]
            did = sub_slot_devs[d_slot]
            if not virtual_idle.get(did, False) or tid in virtual_dispatches:
                break
            dispatches.append((tid, did))
            virtual_dispatches[tid] = did
            virtual_idle[did] = False

        # 4. Developer Execution Mode decisions for all live developers
        chosen_dev_modes: Dict[str, int] = {}
        all_live_devs = sorted(
            [aid for aid, st in agent_states.items() if st.role == AgentRole.DEVELOPER]
        )
        for idx_d, did in enumerate(all_live_devs):
            if did in slot_devs:
                slot_i = slot_devs.index(did)
                ag_key = f"developer_agent_{slot_i}"
                chosen_dev_modes[did] = int(actions.get(ag_key, dev_modes.get(did, 1)))
            else:
                # Extra developer beyond checkpoint slot count uses shared dev actor (or slot 0 actor)
                extra_obs = self.encode_live_dev_observation(
                    dev_id=did,
                    slot_idx=idx_d,
                    agent_states=agent_states,
                    tasks=graph_builder.tasks,
                    dev_modes=dev_modes,
                    total_conflicts=total_conflicts,
                    dev_tasks_completed=dev_tasks_completed,
                    dev_recent_fails=dev_recent_fails,
                )
                dev_actor = getattr(swarm, "shared_dev_actor", swarm.get_actor("developer_agent_0"))
                act_d, _, _ = dev_actor.sample(extra_obs, np.ones(3, dtype=np.float32), deterministic=deterministic)
                chosen_dev_modes[did] = int(act_d.item())

        raw_lp = {k: float(v.item()) for k, v in log_probs.items()}

        return MARLStepDecision(
            pm_preset=pm_preset,
            pm_preset_name=PM_PRESET_NAMES.get(pm_preset, "Balanced"),
            reward_weights=reward_weights,
            risk_target_task_id=risk_target_task_id,
            risk_buffer_hours=risk_buffer_hours,
            dispatches=dispatches,
            dev_modes=chosen_dev_modes,
            raw_observations=obs,
            raw_action_masks=masks,
            raw_actions=actions,
            raw_log_probs=raw_lp,
            global_state=global_state,
            state_value=state_val,
        )
