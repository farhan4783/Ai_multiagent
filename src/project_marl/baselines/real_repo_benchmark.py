"""
Real-Repo Multi-PR / Commit History Replay Benchmark Suite.

Mines historical commit clusters from an actual Git repository (extracting real
touched files, churn magnitudes, inter-commit file dependencies, and realized
duration proxies) and evaluates STGAT-MAPPO against OR-Tools CP-SAT and
classical RCPSP heuristics (CPM, LPT, SPT, MSF, Random).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import json
import math
import subprocess
import numpy as np
import torch

from project_marl.core.constants import DEFAULT_FEATURE_DIM
from project_marl.core.schemas import TaskNode, CodebaseModuleNode
from project_marl.graph.builder import ProjectGraphBuilder
from project_marl.models.stgat import STGATModel
from project_marl.sim.project_env import ProjectSchedulingEnv
from project_marl.baselines.classical_solvers import (
    CPMPolicy,
    LPTPolicy,
    MSFPolicy,
    RandomPolicy,
    SPTPolicy,
    solve_rcpsp_exact,
)
from project_marl.agents.mappo import load_swarm_and_critic_from_checkpoint
from project_marl.core.logging import setup_logger

logger = setup_logger("real_repo_benchmark")


@dataclass
class MinedCommit:
    sha: str
    timestamp: int
    subject: str
    files: List[str]
    lines_changed: int


@dataclass
class RealRepoEpisode:
    """A mined multi-commit project DAG episode from real Git history."""
    episode_id: int
    tasks: List[TaskNode]
    realized_durations: Dict[str, float]
    realized_delays: Dict[str, float]
    file_overlap_pairs: int


class GitHistoryEpisodeMiner:
    """Mines multi-task DAG episodes from real repository Git commit history."""

    def __init__(self, repo_dir: str = ".") -> None:
        self.repo_dir = Path(repo_dir).resolve()

    def mine_commits(self, max_commits: int = 80) -> List[MinedCommit]:
        res = subprocess.run(
            [
                "git", "-C", str(self.repo_dir),
                "log", f"-n{max_commits}", "--numstat", "--reverse",
                "--format=__COMMIT__|%H|%ct|%s",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
        )
        if res.returncode != 0:
            raise RuntimeError(f"git log failed in {self.repo_dir}: {res.stderr}")

        commits: List[MinedCommit] = []
        curr: Optional[MinedCommit] = None

        for raw_line in res.stdout.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("__COMMIT__|"):
                if curr is not None and curr.files:
                    commits.append(curr)
                parts = line.split("|", 3)
                sha = parts[1] if len(parts) > 1 else ""
                ts = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 0
                subj = parts[3] if len(parts) > 3 else "Commit"
                curr = MinedCommit(sha=sha, timestamp=ts, subject=subj, files=[], lines_changed=0)
            elif curr is not None:
                cols = line.split("\t")
                if len(cols) >= 3:
                    added = int(cols[0]) if cols[0].isdigit() else 0
                    deleted = int(cols[1]) if cols[1].isdigit() else 0
                    fpath = cols[2].strip()
                    curr.files.append(fpath)
                    curr.lines_changed += added + deleted

        if curr is not None and curr.files:
            commits.append(curr)

        return commits

    def build_episodes(
        self,
        max_commits: int = 60,
        tasks_per_episode: int = 8,
        num_episodes: int = 3,
    ) -> List[RealRepoEpisode]:
        commits = self.mine_commits(max_commits=max_commits)
        if not commits:
            return []

        episodes: List[RealRepoEpisode] = []
        stride = max(1, min(tasks_per_episode, len(commits) // max(num_episodes, 1)))

        for ep_idx in range(num_episodes):
            start = (ep_idx * stride) % max(1, len(commits))
            window = commits[start: start + tasks_per_episode]
            if len(window) < min(3, len(commits)):
                window = commits[-min(tasks_per_episode, len(commits)):]

            tasks: List[TaskNode] = []
            realized_durations: Dict[str, float] = {}
            realized_delays: Dict[str, float] = {}
            last_touch: Dict[str, str] = {}
            overlap_pairs = 0

            for i, c in enumerate(window):
                tid = f"PR-{ep_idx}-{i:02d}"
                # Baseline estimate from file count + normalized churn
                est = max(1.0, min(16.0, round(1.0 + len(c.files) * 0.6 + min(c.lines_changed / 120.0, 6.0), 1)))
                # Realized duration incorporates commit interval + heavy churn overrun
                dt_hrs = 0.0
                if i > 0 and c.timestamp > window[i - 1].timestamp:
                    dt_hrs = min(4.0, (c.timestamp - window[i - 1].timestamp) / 3600.0)
                churn_overrun = max(0.0, (c.lines_changed - 150) / 180.0)
                realized = max(1.0, round(est + min(4.0, 0.4 * dt_hrs + churn_overrun), 2))
                delay = max(0.0, round(realized - est, 2))

                preds: List[str] = []
                for f in c.files:
                    prev_tid = last_touch.get(f)
                    if prev_tid and prev_tid not in preds:
                        preds.append(prev_tid)
                        overlap_pairs += 1
                    last_touch[f] = tid

                tasks.append(TaskNode(
                    task_id=tid,
                    title=c.subject[:72] or f"Commit {c.sha[:7]}",
                    description=f"Replay commit {c.sha[:8]} touching {len(c.files)} file(s)",
                    estimated_duration=est,
                    predecessors=preds,
                    impacted_modules=c.files[:5],
                    priority=min(5, max(1, 2 + len(c.files) // 2)),
                    historical_failure_rate=min(0.45, 0.05 + len(c.files) * 0.03),
                ))
                realized_durations[tid] = realized
                realized_delays[tid] = delay

            episodes.append(RealRepoEpisode(
                episode_id=ep_idx,
                tasks=tasks,
                realized_durations=realized_durations,
                realized_delays=realized_delays,
                file_overlap_pairs=overlap_pairs,
            ))

        return episodes


class RealRepoReplayEvaluator:
    """Evaluates STGAT + MARL + OR-Tools + Classical Heuristics on mined real-repo episodes."""

    def __init__(
        self,
        repo_dir: str = ".",
        stgat_checkpoint: Optional[str] = "checkpoints/best_stgat.pt",
        marl_checkpoint: Optional[str] = "checkpoints/mappo_latest.pt",
        num_developers: int = 2,
        seed: int = 42,
    ) -> None:
        self.repo_dir = repo_dir
        self.stgat_checkpoint = stgat_checkpoint
        self.marl_checkpoint = marl_checkpoint
        self.num_developers = num_developers
        self.seed = seed
        self.miner = GitHistoryEpisodeMiner(repo_dir=repo_dir)

    def run_benchmark(
        self,
        max_commits: int = 60,
        tasks_per_episode: int = 8,
        num_episodes: int = 3,
    ) -> Dict[str, Any]:
        episodes = self.miner.build_episodes(
            max_commits=max_commits,
            tasks_per_episode=tasks_per_episode,
            num_episodes=num_episodes,
        )
        if not episodes:
            raise RuntimeError(f"No git episodes could be mined from {self.repo_dir}")

        # 1. Exact OR-Tools CP-SAT lower bound on mined episodes
        opt_makespans: List[float] = []
        for ep in episodes:
            realized_tasks = [
                t.model_copy(update={"estimated_duration": ep.realized_durations.get(t.task_id, t.estimated_duration)})
                for t in ep.tasks
            ]
            sol = solve_rcpsp_exact(realized_tasks, num_resources=self.num_developers, time_limit_seconds=5.0)
            opt_makespans.append(float(sol.makespan))
        mean_opt = float(np.mean(opt_makespans))

        # 2. Evaluate Classical Heuristics on mined episodes
        policies = {
            "CPM": CPMPolicy(),
            "LPT": LPTPolicy(),
            "SPT": SPTPolicy(),
            "MSF": MSFPolicy(),
            "Random": RandomPolicy(seed=self.seed),
        }
        policy_results: Dict[str, Dict[str, Any]] = {}

        max_t = max(len(ep.tasks) for ep in episodes)
        for name, pol in policies.items():
            ms_list, conf_list, reg_list = self._eval_heuristic_episodes(pol, episodes, max_t)
            mean_ms = float(np.mean(ms_list))
            gap = ((mean_ms - mean_opt) / max(mean_opt, 1e-4)) * 100.0
            policy_results[name] = {
                "mean_makespan_hrs": round(mean_ms, 2),
                "optimality_gap_pct": round(gap, 2),
                "mean_conflicts": round(float(np.mean(conf_list)), 2),
                "mean_regressions": round(float(np.mean(reg_list)), 2),
            }

        # 3. Evaluate CTDE MAPPO checkpoint on mined episodes
        mappo_res = self._eval_mappo_episodes(episodes, mean_opt)
        policy_results["STGAT-MAPPO"] = mappo_res

        # 4. Evaluate STGAT delay RMSE & critical path accuracy against mined real-repo realizations
        stgat_metrics = self._eval_stgat_accuracy(episodes)

        return {
            "repo_dir": str(Path(self.repo_dir).resolve()),
            "num_episodes": len(episodes),
            "tasks_per_episode": tasks_per_episode,
            "num_developers": self.num_developers,
            "or_tools_mean_makespan_hrs": round(mean_opt, 2),
            "policy_comparison": policy_results,
            "stgat_accuracy": stgat_metrics,
        }

    def _eval_heuristic_episodes(
        self,
        policy: Any,
        episodes: List[RealRepoEpisode],
        max_tasks: int,
    ) -> Tuple[List[float], List[float], List[float]]:
        env = ProjectSchedulingEnv(
            num_developers=self.num_developers,
            max_tasks=max_tasks,
            max_modules=25,
            stochastic_duration=False,
            seed=self.seed,
        )
        ms_list: List[float] = []
        conf_list: List[float] = []
        reg_list: List[float] = []

        for ep in episodes:
            opts = {"tasks": [t.model_copy(deep=True) for t in ep.tasks]}
            env.reset(seed=self.seed + ep.episode_id, options=opts)
            # Inject realized historical durations
            for tid, dur in ep.realized_durations.items():
                if tid in env.task_actual_durations:
                    env.task_actual_durations[tid] = dur
                    env.task_remaining_work[tid] = dur
            done = False
            while not done and env.agents:
                actions = policy.get_actions(env)
                _, _, terms, truncs, _ = env.step(actions)
                done = all(terms.values()) or all(truncs.values())
            ms_list.append(float(env.current_time))
            conf_list.append(float(env.total_conflicts))
            reg_list.append(float(env.total_regressions))

        env.close()
        return ms_list, conf_list, reg_list

    def _eval_mappo_episodes(self, episodes: List[RealRepoEpisode], mean_opt: float) -> Dict[str, Any]:
        ckpt_path = Path(self.marl_checkpoint) if self.marl_checkpoint else None
        if not ckpt_path or not ckpt_path.exists():
            return {"status": "skipped", "reason": "checkpoint_missing"}

        swarm, _, ckpt_cfg = load_swarm_and_critic_from_checkpoint(str(ckpt_path), device="cpu")
        swarm.eval()
        env_devs = int(ckpt_cfg["num_developers"])
        env_tasks = max(int(ckpt_cfg["max_tasks"]), max(len(ep.tasks) for ep in episodes))

        if env_tasks != int(ckpt_cfg["max_tasks"]) or env_devs != int(ckpt_cfg["num_developers"]):
            # Use checkpoint's native task/dev capacity with truncation if episodes exceed checkpoint
            env_tasks = int(ckpt_cfg["max_tasks"])

        env = ProjectSchedulingEnv(
            num_developers=env_devs,
            max_tasks=env_tasks,
            max_modules=25,
            stochastic_duration=False,
            seed=self.seed,
        )
        ms_list: List[float] = []
        conf_list: List[float] = []
        reg_list: List[float] = []

        for ep in episodes:
            ep_tasks = [t.model_copy(deep=True) for t in ep.tasks[:env_tasks]]
            valid_ids = {t.task_id for t in ep_tasks}
            for t in ep_tasks:
                t.predecessors = [p for p in t.predecessors if p in valid_ids]

            obs, _ = env.reset(seed=self.seed + ep.episode_id, options={"tasks": ep_tasks})
            for tid in valid_ids:
                if tid in ep.realized_durations:
                    env.task_actual_durations[tid] = ep.realized_durations[tid]
                    env.task_remaining_work[tid] = ep.realized_durations[tid]

            done = False
            while not done and env.agents:
                masks = env.get_action_masks()
                with torch.no_grad():
                    actions, _, _ = swarm.act(obs, masks, deterministic=True)
                obs, _, terms, truncs, _ = env.step(actions)
                done = all(terms.values()) or all(truncs.values())

            ms_list.append(float(env.current_time))
            conf_list.append(float(env.total_conflicts))
            reg_list.append(float(env.total_regressions))

        env.close()
        mean_ms = float(np.mean(ms_list))
        gap = ((mean_ms - mean_opt) / max(mean_opt, 1e-4)) * 100.0
        return {
            "mean_makespan_hrs": round(mean_ms, 2),
            "optimality_gap_pct": round(gap, 2),
            "mean_conflicts": round(float(np.mean(conf_list)), 2),
            "mean_regressions": round(float(np.mean(reg_list)), 2),
        }

    def _eval_stgat_accuracy(self, episodes: List[RealRepoEpisode]) -> Dict[str, Any]:
        model = STGATModel(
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
        )
        ckpt_path = Path(self.stgat_checkpoint) if self.stgat_checkpoint else None
        if ckpt_path and ckpt_path.exists():
            ckpt = torch.load(str(ckpt_path), map_location="cpu")
            model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
        model.eval()

        sq_errors: List[float] = []
        crit_correct = 0
        crit_total = 0

        for ep in episodes:
            builder = ProjectGraphBuilder(project_id=f"real-ep-{ep.episode_id}", feature_dim=DEFAULT_FEATURE_DIM)
            builder.set_tasks([t.model_copy(deep=True) for t in ep.tasks])
            for t in builder.tasks.values():
                for mod_id in t.impacted_modules:
                    if mod_id not in builder.modules:
                        builder.add_explicit_module(CodebaseModuleNode(
                            module_id=mod_id,
                            file_path=mod_id,
                            lines_of_code=120,
                            cyclomatic_complexity=3.0,
                        ))
            builder.build_unified_graph()
            tensors = builder.to_tensors()

            x = torch.from_numpy(tensors["x"]).float()
            ei = torch.from_numpy(tensors["edge_index"]).long()
            ea = torch.from_numpy(tensors["edge_attr"]).float()
            tm = torch.from_numpy(tensors["task_mask"]).bool()

            with torch.no_grad():
                preds = model([x, x, x], ei, ea, tm)

            delay_mu = preds["delay_mu"].squeeze(-1).numpy()
            crit_logits = preds["critical_logits"].squeeze(-1).numpy()

            for tid, idx in builder.node_to_idx.items():
                if tid in builder.tasks:
                    gt_delay = ep.realized_delays.get(tid, 0.0)
                    sq_errors.append(float((delay_mu[idx] - gt_delay) ** 2))
                    pred_crit = crit_logits[idx] > 0.0
                    gt_crit = builder.tasks[tid].is_critical
                    crit_correct += int(pred_crit == gt_crit)
                    crit_total += 1

        rmse = math.sqrt(float(np.mean(sq_errors))) if sq_errors else 0.0
        return {
            "delay_rmse_hrs": round(rmse, 4),
            "critical_path_accuracy": round(crit_correct / max(crit_total, 1), 4),
            "evaluated_tasks": crit_total,
        }


def format_markdown_report(results: Dict[str, Any]) -> str:
    lines = [
        "# STGAT-MARL Real-Repo Multi-PR Replay Benchmark Report",
        "",
        f"- **Repository:** `{results['repo_dir']}`",
        f"- **Episodes Evaluated:** {results['num_episodes']} ({results['tasks_per_episode']} tasks/episode, {results['num_developers']} developers)",
        f"- **OR-Tools CP-SAT Exact Lower Bound:** `{results['or_tools_mean_makespan_hrs']} hrs`",
        "",
        "## Policy Comparison on Mined Git History",
        "",
        "| Policy | Mean Makespan (hrs) | Optimality Gap vs CP-SAT | Mean Conflicts | Mean Regressions |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for pname, metrics in results["policy_comparison"].items():
        if "mean_makespan_hrs" not in metrics:
            continue
        lines.append(
            f"| **{pname}** | {metrics['mean_makespan_hrs']} | {metrics['optimality_gap_pct']:+.2f}% | "
            f"{metrics['mean_conflicts']} | {metrics['mean_regressions']} |"
        )
    st = results["stgat_accuracy"]
    lines.extend([
        "",
        "## STGAT Predictive Accuracy on Real Commit Delays",
        "",
        f"- **Delay RMSE:** `{st['delay_rmse_hrs']} hrs`",
        f"- **Critical Path Accuracy:** `{st['critical_path_accuracy'] * 100:.1f}%` ({st['evaluated_tasks']} tasks)",
        "",
    ])
    return "\n".join(lines)
