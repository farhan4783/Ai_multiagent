# STAG-MARL: 5 Next Upgrades Roadmap (`upgrade.md`)

> **Codebase Audit + 2025–2026 Industry & Research Landscape Synthesis**  
> Based on a full inspection of `src/project_marl/`, `scripts/`, `tests/`, `web/`, and `checkpoints/`, benchmarked against modern multi-agent coding orchestrators, Graph-MARL scheduling research, AST merge tooling, and standardized agent protocols.

---

## Where STAG-MARL Stands Today vs. the Ecosystem

STAG-MARL already has a strong foundation across Phases 0–7:
- **Predictive Graph Engine:** Python AST + Git co-churn + CPM graph builder ([`ProjectGraphBuilder`](src/project_marl/graph/builder.py)) feeding a pure-PyTorch GATv2 + Graph-LSTM/GatedTCN ([`STGATModel`](src/project_marl/models/stgat.py)).
- **CTDE MARL + Baselines:** PettingZoo [`ProjectSchedulingEnv`](src/project_marl/sim/project_env.py), Google OR-Tools CP-SAT solver, MAPPO ([`MultiAgentActorSwarm`](src/project_marl/agents/policies.py)), and QMIX.
- **Physical Isolation & Memory:** Git worktree manager ([`GitWorktreeManager`](src/project_marl/workspace/worktree_manager.py)), atomic port/DB isolation, in-process [`MCPServer`](src/project_marl/workspace/mcp_server.py), Python [`ASTConflictResolver`](src/project_marl/workspace/conflict_resolver.py), [`VectorStore`](src/project_marl/memory/vector_store.py) + [`WikiGraph`](src/project_marl/memory/wiki_graph.py), FastAPI server, and React+Vite dashboard.

However, a deep code audit shows **critical disconnects inside the live orchestrator loop** alongside major leaps across the 2025–2026 ecosystem (**Gas Town**, **Vibe Kanban**, **OpenHands**, **Microsoft Conductor**, **Mergiraf**, **Aider RepoMap**, **MCP Streamable HTTP**, **Google A2A**, **E2B/Dagger**, and **GATv2-MARL RCPSP** research):

| Area | Current State in STAG-MARL | State of the Art on the Internet (2025–2026) |
| :--- | :--- | :--- |
| **Policy Execution** | `coordinator.py` declares `self.marl_swarm` and `self.context_injector`, but `step()` uses a greedy heuristic (`sort_key`) and static `if fragility > 1.2` buffer rules. | End-to-end GNN-MARL policies with constraint-aware Schedule Generation Schemes (SGS) and online sim-to-real calibration. |
| **Agent Coding Loop** | `LLMClient.synthesize_code()` does single-shot whole-file replacement; `MCPServer.run_command()` runs directly on host OS (`shell=True`). | Multi-turn ReAct/tool-use diff editing loops (OpenHands, Claude Code, Codex) inside Docker/E2B microVMs over MCP Streamable HTTP. |
| **AST & Merge Engine** | Python-only `ast.parse` (`ast_parser.py`, `conflict_resolver.py`); `check_conflicts()` is never called in `coordinator._finalize_task_sandbox()`. | Polyglot **Tree-sitter** RepoMaps (Aider) + syntax-aware 3-way AST merging (**Mergiraf** / GumTree) that resolves non-overlapping conflicts automatically. |
| **Task Sources & Eval** | Synthetic LogNormal DAGs (`SyntheticProjectGenerator`) and hardcoded sample backlogs. | **Linear / GitHub PR** bidirectional MCP loops, **A2A** interoperability, and **SWE-bench / multi-PR Git replay** evaluations. |
| **Operator UX & State** | In-memory coordinator state; monitoring dashboard without diff approval gates, persistent crash recovery, or stall watchdogs. | **Vibe Kanban** diff-review gates + **Gas Town** persistent task ledgers (Beads) and Witness/Deacon stall watchdogs. |

---

## Upgrade 1: Close the Live CTDE MARL & Semantic Context Loop (Inference + Online Calibration) ✅ COMPLETED

### Why & Landscape Context
Modern GNN-MARL dynamic RCPSP systems pair **GATv2/STGAT** structural encoders directly with **constraint-masked PPO actor-critics** and **Schedule Generation Schemes (SGS)** during live execution, rather than leaving the trained policy unused at inference time. Simultaneously, GraphRAG-enabled agents inject semantic task embeddings directly into graph node representations so topology and requirements inform risk prediction together.

### Current Gap in STAG-MARL
In [`src/project_marl/orchestrator/coordinator.py`](src/project_marl/orchestrator/coordinator.py):
- `self.marl_swarm` (`Optional[MultiAgentActorSwarm]`) is declared on line 96, **but never loaded from `checkpoints/mappo_latest.pt` or invoked**.
- `step()` dispatches tasks using a hand-coded `sort_key` (`(-task.priority, -fragility, task.total_slack)`) and injects buffers with a hardcoded threshold (`if fragility > 1.2 or task.is_critical`).
- `self.context_injector` ([`SemanticContextInjector`](src/project_marl/memory/context_injector.py)) is instantiated, **but neither `enrich_task_node_features()` nor `generate_agent_prompt_context()` is called** in `ingest_project()` or `_execute_sandbox_work()`.

### Implementation Blueprint
1. **Load & Run `MultiAgentActorSwarm` in `AutonomousProjectCoordinator`:**
   - Add an observation-and-mask adapter (`CoordinatorObsAdapter`) translating `ProjectGraphBuilder` + `agent_states` + `latest_predictions` into the exact observation tensors and valid action masks expected by [`SchedulingActor`](src/project_marl/agents/policies.py), [`RiskActor`](src/project_marl/agents/policies.py), [`DeveloperActor`](src/project_marl/agents/policies.py), and [`PMActor`](src/project_marl/agents/policies.py).
   - Load `checkpoints/mappo_latest.pt` in `_load_models_if_available()` and replace the hardcoded sorting/buffer heuristic in `step()` with deterministic/masked MARL inference (keeping a `--policy heuristic|mappo` flag for A/B comparison).
2. **Wire `SemanticContextInjector` End-to-End:**
   - Pass semantic embeddings from `build_task_semantic_vector()` into `ProjectGraphBuilder` node features (updating `DEFAULT_FEATURE_DIM` or projecting via a learned linear adapter in `STGATModel`).
   - Inject `generate_agent_prompt_context(dev_id, task)` directly into `LLMClient.synthesize_code(..., context_notes=...)`.
3. **Sim-to-Real Online Replay & Calibration:**
   - Log real execution metrics (`actual_duration`, `tests_passed`, `merge_conflicts`, `drift_events`) to an experience buffer and add an incremental fine-tuning job (`scripts/calibrate_from_telemetry.py`) that updates both `STGATModel` (fixing duration/delay bias) and `MAPPO` weights from real repository runs.

### Acceptance Criteria
- `AutonomousProjectCoordinator.step()` executes live `SchedulingActor`, `RiskActor`, `DeveloperActor`, and `PMActor` actions using `checkpoints/mappo_latest.pt`.
- Telemetry logs record chosen `DeveloperActor` mode (`0/1/2`) and `PMActor` weight preset per step.
- Unit + integration tests verify observation shapes, action-mask validity, and semantic vector enrichment with zero regressions.

---

## Upgrade 2: Multi-Turn Agentic Coding Loop & Containerized MCP Execution (Docker/E2B + MCP Streamable HTTP) ✅ COMPLETED

### Why & Landscape Context
Leading agentic coding platforms (**OpenHands**, **Claude Code**, **Codex CLI**, **Dagger**, **E2B**) have moved far beyond single-shot file overwrites. They run **iterative tool-calling loops** (`read` → `grep`/`AST query` → targeted `apply_patch` diff → `run_tests` → inspect stack trace → fix) inside **isolated container or microVM sandboxes** connected via standardized **MCP (Model Context Protocol)** transports (`stdio` and `Streamable HTTP`). Additionally, orchestrators like **Vibe Kanban** and **Conductor** solve "worktree cold-start" by automatically hydrating dependencies (`.venv`, `node_modules`, `.env`) inside new worktrees.

### Current Gap in STAG-MARL
- [`LLMClient.synthesize_code()`](src/project_marl/workspace/llm_client.py) makes a single REST call asking the model to rewrite an entire file from scratch (and its fallback just appends a dummy `execute_<slug>() -> bool` function).
- [`MCPAgentRunner.apply_code_modifications()`](src/project_marl/workspace/mcp_runner.py) writes files once, runs `pytest`, and commits—with no iterative error-repair loop when tests fail.
- [`MCPServer`](src/project_marl/workspace/mcp_server.py) is only an in-process Python class; `run_command()` executes directly on the host machine via `subprocess.run(..., shell=True)`, posing a security boundary gap if untrusted LLM-generated code runs.

### Implementation Blueprint
1. **Multi-Turn Tool-Calling `MCPAgentRunner`:**
   - Add `apply_patch` (unified diff / search-and-replace) and `search_code` tools to `MCPServer`.
   - Upgrade `MCPAgentRunner` to run an iterative tool-use loop against `LLMClient` (or spawn external CLI coding agents such as `claude`, `codex`, `aider`, or `openhands` via an `ExternalAgentAdapter`) where max repair iterations and test scope are governed by `DeveloperActor`'s chosen execution mode (`Aggressive`: 1 pass; `Balanced`: up to 3 test-fix turns; `Conservative`: AST check + full suite + up to 5 turns).
2. **True MCP Protocol Transport (`stdio` & `Streamable HTTP`):**
   - Implement a standard JSON-RPC 2.0 MCP server entrypoint (`python -m project_marl.workspace.mcp_server --transport stdio|http`) using the official `mcp` Python SDK so any external MCP-compatible client can attach directly to a provisioned worktree.
3. **Containerized Sandboxing & Worktree Hydration:**
   - Add a `SandboxBackend` abstraction in [`WorkspaceOrchestrator`](src/project_marl/workspace/orchestrator.py) supporting `local` (dev), `docker` (ephemeral container per worktree with read-only base mounts, memory/CPU caps, and isolated network), and optional `e2b` cloud microVMs.
   - Add worktree hydration hooks in [`GitWorktreeManager`](src/project_marl/workspace/worktree_manager.py) to symlink/copy `.env`, Python virtualenvs, or `node_modules` safely on creation.

### Acceptance Criteria
- An agent in `Balanced` or `Conservative` mode intentionally recovers from a seeded failing unit test across >=2 tool-call turns without human help.
- `MCPServer` passes MCP Inspector / JSON-RPC `tools/list` and `tools/call` conformance over `stdio` or `Streamable HTTP`.
- `docker` sandbox mode blocks host filesystem writes outside the mounted worktree and enforces command timeouts/memory limits.

---

## Upgrade 3: Polyglot Tree-sitter RepoMap & Syntax-Aware Auto-Merge (`Mergiraf`-Style + Live Conflict Gate) ✅ COMPLETED

### Why & Landscape Context
Line-based Git merges fail constantly when parallel agents modify different functions, imports, or signatures in the same file. Modern developer tooling solves this with two primitives:
1. **Tree-sitter** incremental CST/AST parsing across 20+ languages (used by **Aider's RepoMap** with graph-ranked symbol summaries to stay within token budgets).
2. **Syntax-aware 3-way merge drivers** like **Mergiraf** (which matches syntax-tree nodes between base, branch A, and branch B using GumTree-style tree differencing and merges non-overlapping AST subtrees automatically).

### Current Gap in STAG-MARL
- [`CodeASTAnalyzer`](src/project_marl/graph/ast_parser.py) and [`ASTConflictResolver`](src/project_marl/workspace/conflict_resolver.py) only parse `.py` files via Python's stdlib `ast`—ignoring TypeScript/React files in [`web/`](web/src/App.tsx) and any multi-language target repository.
- [`WorkspaceOrchestrator.check_conflicts()`](src/project_marl/workspace/orchestrator.py) exists, **but `AutonomousProjectCoordinator._finalize_task_sandbox()` never calls it before merging** (`teardown_workspace(..., merge=True)`).
- `ASTConflictResolver` only outputs a diagnostic `ConflictReport` (`AST_COLLISION_WARNING`, `BLOCKING_MERGE_DISPUTE`); it cannot auto-merge non-overlapping AST edits or resolve conflicts.

### Implementation Blueprint
1. **Tree-sitter Polyglot Parser & PageRank RepoMap:**
   - Add `tree-sitter` + language pack (`tree-sitter-python`, `tree-sitter-typescript`, `tree-sitter-javascript`, `tree-sitter-go`, `tree-sitter-rust`) behind a clean parser registry in `src/project_marl/graph/ast_parser.py`.
   - Build a `RepoMapGenerator` using NetworkX PageRank over the cross-file symbol call/import graph to emit compact, token-budgeted codebase maps for every agent prompt.
2. **Mandatory Pre-Merge Conflict Gate in `coordinator.py`:**
   - Before merging any completed task branch in `_finalize_task_sandbox()`, run `check_conflicts()` against all other active worktrees and recent commits on `base_branch` since the task branched.
   - Feed live `conflict_risk_score` back into `ProjectGraphBuilder` edges and `RiskActor` observations.
3. **Syntax-Aware 3-Way Auto-Merge & Conflict Resolution Agent:**
   - Integrate **Mergiraf** (as a configured Git merge driver in worktrees) or implement an AST 3-way subtree merger in `conflict_resolver.py` for non-overlapping symbol additions/edits (e.g., two agents adding different functions or imports to the same module).
   - When a true semantic collision (`BLOCKING_MERGE_DISPUTE`) occurs, automatically spawn a dedicated **Merge Resolver Sub-Agent** (supplied with base, ours, theirs diffs + `WikiGraph` API contracts) or pause for operator review instead of silently failing/forcing a merge.

### Acceptance Criteria
- `CodeASTAnalyzer` extracts symbols, calls, imports, and complexity from both `src/` (Python) and `web/src/` (TypeScript/TSX).
- Two parallel agents modifying distinct functions in the same `.py` or `.ts` file auto-merge cleanly with zero Git conflict markers and passing tests.
- True same-symbol collisions trigger `BLOCKING_MERGE_DISPUTE` and route to the Merge Resolver / HITL gate before touching `main`.

---

## Upgrade 4: Bidirectional GitHub / Linear Integration, Google `A2A` Protocol & Real-Repo Benchmark Suite ✅ COMPLETED

### Why & Landscape Context
In 2025–2026 production AI engineering stacks, orchestrators do not invent their own isolated task lists:
- They ingest live issues, dependency blockers, and milestones from **Linear** and **GitHub Issues/PRs** (via MCP servers/webhooks), open real Pull Requests with CI status checks, and feed merged PR outcomes back into a temporal **GraphRAG** knowledge graph (e.g., **Graphiti/Zep** patterns).
- They expose **Agent2Agent (A2A)** Agent Cards (`/.well-known/agent.json`) so external agent swarms can discover and delegate work horizontally across frameworks.
- They benchmark on **real multi-issue Git repositories** (inspired by **SWE-bench** / **SWE-smith** multi-task clusters) rather than purely synthetic LogNormal durations.

### Current Gap in STAG-MARL
- Tasks come from [`SyntheticProjectGenerator`](src/project_marl/sim/generator.py) or static Python test fixtures (`create_sample_task_backlog()` in `scripts/run_graph_miner.py`).
- [`VectorStore`](src/project_marl/memory/vector_store.py) defaults to deterministic MD5/SHA256 character n-gram hashing without cross-session temporal entity/event tracking for PRs and CI outcomes.
- No GitHub PR/CI automation, Linear issue sync, or A2A protocol endpoints exist in [`src/project_marl/orchestrator/api.py`](src/project_marl/orchestrator/api.py).

### Implementation Blueprint
1. **GitHub & Linear Bidirectional Sync (`src/project_marl/integrations/`):**
   - **Intake:** Pull issues, labels, priority, and `blocks`/`blocked_by` relations from GitHub Issues or Linear GraphQL/MCP into `TaskNode` + `AONGraphBuilder` precedence edges, and auto-link impacted files via `WikiGraph` + RAG search.
   - **Delivery:** Replace local-only merges (when configured for team repos) with automated branch push, draft/ready **GitHub Pull Request** creation containing STGAT fragility scores + AST conflict summaries, and CI check-run polling back into telemetry.
2. **Temporal Knowledge Graph & Neural Embeddings Upgrade:**
   - Enable bitemporal event edges in `WikiGraph` (`valid_from`, `invalid_at`, `pr_number`, `ci_status`) so agents know *when* an API contract changed and *why*, and default `EmbeddingEngine` to local ONNX/SentenceTransformer embeddings (e.g. `BAAI/bge-small-en-v1.5`) when available, with hash projection kept as an offline fallback.
3. **Google A2A Protocol Endpoints:**
   - Serve `GET /.well-known/agent.json` (Agent Card) and `POST /a2a/tasks` (streaming SSE task lifecycle) on the FastAPI app so external orchestrators (LangGraph, CrewAI, Claude/Gemini agents) can invoke STAG-MARL as a scheduling & execution subsystem.
4. **Real-Repo Multi-PR Replay Benchmark (`scripts/run_real_repo_benchmark.py`):**
   - Mine multi-PR historical clusters from real Git repos (extracting real commit durations, coupled files, and actual merge conflicts) to benchmark `STGAT-MAPPO` vs `OR-Tools CP-SAT` vs `CPM/LPT` on real software engineering topologies rather than synthetic LogNormal draws alone.

### Acceptance Criteria
- A real GitHub/Linear issue graph imports cleanly into `AONGraphBuilder`, dispatches across parallel worktrees, and opens a GitHub PR with passing CI status telemetry.
- `GET /.well-known/agent.json` returns a valid A2A Agent Card and accepts/streams a delegated scheduling task.
- `run_real_repo_benchmark.py` produces reproducible makespan, conflict-rate, and delay-RMSE metrics on mined real-repo history.

---

## Upgrade 5: Crash-Recoverable Ledger, Pre-Merge Diff Review & Swarm Watchdogs (Production Mission Control)

### Why & Landscape Context
Open-source multi-agent dashboards like **Vibe Kanban** (`BloopAI/vibe-kanban`) and **Gas Town** (`gastownhall/gastown`) proved that **operator trust and reliability** make or break parallel agent swarms:
- **Vibe Kanban** pairs Kanban task states directly with isolated worktrees, live streaming agent terminal logs, and built-in **side-by-side diff review** before merging.
- **Gas Town** uses a persistent Git/DB-backed task ledger (**Beads**) so work survives agent or server crashes, plus **Watchdog roles (Witness / Deacon)** that detect stuck, looping, or silently failing agents and escalate or recover automatically.

### Current Gap in STAG-MARL
- `AutonomousProjectCoordinator` stores `agent_states`, `telemetry_history`, `active_tasks_dispatched`, and `WikiGraph` strictly in memory; restarting `run_orchestrator_server.py` loses all run state and leaves orphaned `.worktrees/`.
- The React dashboard ([`web/src/App.tsx`](web/src/App.tsx)) shows Graph, Gantt, Agent cards, and PromptQL search, **but has no live `git diff` viewer, no streaming PTY/stdout agent logs, and no Human-in-the-Loop approval gate** before high-risk branches merge.
- No watchdog monitors stalled worktrees, repeated test failures, or runaway LLM token/cost usage.

### Implementation Blueprint
1. **SQLite / Postgres Persistent Orchestration Ledger:**
   - Persist `TaskNode` states, `active_tasks_dispatched`, `WorktreeInfo`, `WikiGraph` snapshots, `VectorStore` embeddings, and `telemetry_history` after every `step()` with automatic startup recovery/reconciliation against `git worktree list`.
2. **Pre-Merge Diff Review & Fragility Approval Gates (Backend + `web/`):**
   - Add `GET /api/worktrees/{agent_id}/{task_id}/diff` and `POST /api/orchestrator/merge-decision` (`APPROVE`, `REQUEST_CHANGES`, `ABORT`).
   - When STGAT `fragility_score` or `ASTConflictResolver` risk exceeds a configurable threshold, hold the completed worktree in `AWAITING_REVIEW` status and render a **Diff & Conflict Review Drawer** in [`AgentSwarmMonitor.tsx`](web/src/components/AgentSwarmMonitor.tsx) showing unified diffs, test output, and impacted symbols.
3. **Live Agent Log Streaming & Swarm Watchdog:**
   - Stream per-agent stdout/tool-call logs over `/ws/telemetry` (or dedicated SSE channels) into live terminal panes in the UI.
   - Add a `SwarmWatchdog` background loop that tracks step-over-step progress, repeated test-failure loops, and LLM token/cost budgets—automatically switching thrashing agents to `Conservative` mode, triggering `RiskActor` re-prioritization, or surfacing an alert in the dashboard.

### Acceptance Criteria
- Killing and restarting `run_orchestrator_server.py` mid-run restores all task statuses, active worktrees, port leases, and wiki memory cleanly.
- High-fragility or conflicting task completions pause in `AWAITING_REVIEW` and can be inspected (full diff + AST report) and approved/rejected from the React dashboard.
- A simulated stuck/looping agent triggers `SwarmWatchdog` detection and recovery within the configured step/timeout threshold.

---

## Recommended Implementation Order

| Priority | Upgrade | Primary Value Unlocked | Key Dependencies |
| :---: | :--- | :--- | :--- |
| **P0** | **Upgrade 1: Close Live MARL + Context Loop** *(Completed)* | Makes the trained `MAPPO` & `SemanticContextInjector` actually drive live orchestration decisions. | Existing `checkpoints/mappo_latest.pt`, `policies.py`, `context_injector.py` |
| **P0** | **Upgrade 5: Persistent Ledger + Diff Gates + Watchdogs** | Prevents data loss, orphaned worktrees, and unsafe silent merges in real runs. | `coordinator.py`, `api.py`, `web/src/` |
| **P1** | **Upgrade 2: Multi-Turn Agentic Loop + Docker/MCP** *(Completed)* | Enables real code synthesis, test-fix iteration, and safe sandboxed execution. | Upgrade 1 (context injection), `mcp_server.py`, `llm_client.py` |
| **P1** | **Upgrade 3: Tree-sitter RepoMap + AST Auto-Merge** *(Completed)* | Unlocks polyglot codebases (Python + TypeScript) and eliminates false merge conflicts. | `ast_parser.py`, `conflict_resolver.py`, Upgrade 2 |
| **P2** | **Upgrade 4: GitHub/Linear + A2A + Real-Repo Benchmarks** *(Completed)* | Connects STAG-MARL to real engineering teams, external agent ecosystems, and real-world evals. | Upgrades 1–3 |
