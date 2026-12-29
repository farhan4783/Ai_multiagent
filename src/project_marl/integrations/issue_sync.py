"""
Bidirectional GitHub Issues/PR/CI and Linear Issue Synchronization.

Supports:
    - Parsing & fetching GitHub Issues and Linear GraphQL issues with blocker links.
    - Converting issue graphs into AON TaskNodes with RAG-inferred impacted modules.
    - Opening draft/ready GitHub Pull Requests enriched with STGAT fragility & AST conflict summaries.
    - Polling GitHub CI Check-Runs and syncing status back to Linear & WikiGraph telemetry.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any, Iterable
import json
import os
import re
import urllib.request
import urllib.error

from project_marl.core.schemas import TaskNode
from project_marl.memory.rag_service import RAGService, ContextQuery
from project_marl.memory.wiki_graph import WikiGraph
from project_marl.core.logging import setup_logger

logger = setup_logger("issue_sync")


@dataclass
class IssueRecord:
    """Normalized issue representation from GitHub Issues or Linear."""
    external_id: str
    source: str  # "github" or "linear"
    title: str
    description: str = ""
    priority: int = 3  # 1..5
    labels: List[str] = field(default_factory=list)
    blocked_by: List[str] = field(default_factory=list)
    estimated_duration: float = 4.0
    impacted_modules: List[str] = field(default_factory=list)
    url: str = ""
    state: str = "open"


@dataclass
class PullRequestInfo:
    """Represents a created or tracked GitHub Pull Request."""
    pr_number: int
    url: str
    head_branch: str
    base_branch: str
    title: str
    draft: bool = True
    state: str = "open"


@dataclass
class CICheckStatus:
    """Aggregated CI check-run outcome for a PR or commit ref."""
    ref: str
    status: str  # "success", "failure", "pending"
    total_checks: int
    passed_checks: int
    failed_checks: int
    details: List[Dict[str, Any]] = field(default_factory=list)


class GitHubAdapter:
    """REST client & payload adapter for GitHub Issues, Pull Requests, and Check Runs."""

    def __init__(
        self,
        token: Optional[str] = None,
        api_base: str = "https://api.github.com",
        timeout_seconds: float = 15.0,
    ) -> None:
        self.token = token or os.getenv("GITHUB_TOKEN", "")
        self.api_base = api_base.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def _request(self, method: str, path: str, payload: Optional[Dict[str, Any]] = None) -> Any:
        url = f"{self.api_base}{path}"
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "STGAT-MARL-Orchestrator",
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        data_bytes = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data_bytes = json.dumps(payload).encode("utf-8")

        req = urllib.request.Request(url, data=data_bytes, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw else {}

    def fetch_issues(
        self,
        owner: str,
        repo: str,
        state: str = "open",
        labels: Optional[List[str]] = None,
    ) -> List[IssueRecord]:
        query = f"?state={state}&per_page=50"
        if labels:
            query += f"&labels={','.join(labels)}"
        raw_items = self._request("GET", f"/repos/{owner}/{repo}/issues{query}")
        return self.parse_issues_payload(raw_items)

    def parse_issues_payload(self, raw_items: List[Dict[str, Any]]) -> List[IssueRecord]:
        """Normalizes GitHub issue JSON objects (skipping pull requests) into IssueRecords."""
        records: List[IssueRecord] = []
        for item in raw_items:
            if "pull_request" in item:
                continue
            num = str(item.get("number", item.get("id", "")))
            title = str(item.get("title", f"Issue #{num}"))
            body = str(item.get("body") or "")
            raw_labels = [
                lbl["name"] if isinstance(lbl, dict) else str(lbl)
                for lbl in item.get("labels", [])
            ]
            priority = self._infer_priority(raw_labels)
            blocked_by = self._extract_blockers(body)
            est_hours = self._extract_estimate(body, raw_labels)
            explicit_mods = self._extract_file_hints(body)

            records.append(IssueRecord(
                external_id=f"GH-{num}",
                source="github",
                title=title,
                description=body,
                priority=priority,
                labels=raw_labels,
                blocked_by=[f"GH-{b}" for b in blocked_by],
                estimated_duration=est_hours,
                impacted_modules=explicit_mods,
                url=str(item.get("html_url", "")),
                state=str(item.get("state", "open")),
            ))
        return records

    def create_pull_request(
        self,
        owner: str,
        repo: str,
        title: str,
        head_branch: str,
        base_branch: str = "main",
        body: str = "",
        draft: bool = True,
        fragility_score: Optional[float] = None,
        conflict_summary: Optional[str] = None,
    ) -> PullRequestInfo:
        """Creates a GitHub Pull Request enriched with STGAT risk and AST conflict summaries."""
        sections = [body.strip()] if body.strip() else []
        if fragility_score is not None:
            sections.append(f"### STGAT Risk Telemetry\n- **Structural Fragility Score:** `{fragility_score:.3f}`")
        if conflict_summary:
            sections.append(f"### Pre-Merge AST Conflict Gate\n{conflict_summary}")
        full_body = "\n\n".join(sections)

        resp = self._request(
            "POST",
            f"/repos/{owner}/{repo}/pulls",
            payload={
                "title": title,
                "head": head_branch,
                "base": base_branch,
                "body": full_body,
                "draft": draft,
            },
        )
        return PullRequestInfo(
            pr_number=int(resp.get("number", 0)),
            url=str(resp.get("html_url", "")),
            head_branch=head_branch,
            base_branch=base_branch,
            title=title,
            draft=draft,
            state=str(resp.get("state", "open")),
        )

    def fetch_pr_check_runs(self, owner: str, repo: str, ref: str) -> CICheckStatus:
        """Polls GitHub Check Runs for a branch or commit SHA."""
        resp = self._request("GET", f"/repos/{owner}/{repo}/commits/{ref}/check-runs")
        return self.parse_check_runs_payload(ref, resp)

    @staticmethod
    def parse_check_runs_payload(ref: str, resp: Dict[str, Any]) -> CICheckStatus:
        runs = resp.get("check_runs", [])
        total = len(runs)
        passed = 0
        failed = 0
        pending = 0
        details: List[Dict[str, Any]] = []

        for r in runs:
            status = r.get("status", "queued")
            conclusion = r.get("conclusion")
            if status != "completed":
                pending += 1
            elif conclusion in ("success", "neutral", "skipped"):
                passed += 1
            else:
                failed += 1
            details.append({
                "name": r.get("name", "check"),
                "status": status,
                "conclusion": conclusion,
            })

        if failed > 0:
            agg = "failure"
        elif pending > 0 or total == 0:
            agg = "pending"
        else:
            agg = "success"

        return CICheckStatus(
            ref=ref,
            status=agg,
            total_checks=total,
            passed_checks=passed,
            failed_checks=failed,
            details=details,
        )

    @staticmethod
    def _infer_priority(labels: List[str]) -> int:
        joined = " ".join(labels).lower()
        if any(k in joined for k in ("p0", "urgent", "critical", "blocker")):
            return 5
        if any(k in joined for k in ("p1", "high")):
            return 4
        if any(k in joined for k in ("p3", "low")):
            return 2
        return 3

    @staticmethod
    def _extract_blockers(body: str) -> List[str]:
        matches = re.findall(r"(?:blocked\s+by|depends\s+on|requires)\s+#(\d+)", body, flags=re.IGNORECASE)
        return list(dict.fromkeys(matches))

    @staticmethod
    def _extract_estimate(body: str, labels: List[str]) -> float:
        m = re.search(r"estimate\s*[:=]\s*(\d+(?:\.\d+)?)\s*h", body, flags=re.IGNORECASE)
        if m:
            return max(0.5, float(m.group(1)))
        for lbl in labels:
            m_lbl = re.search(r"(\d+(?:\.\d+)?)h", lbl.lower())
            if m_lbl:
                return max(0.5, float(m_lbl.group(1)))
        return 4.0

    @staticmethod
    def _extract_file_hints(body: str) -> List[str]:
        paths = re.findall(r"`([A-Za-z0-9_./-]+\.(?:py|tsx?|jsx?|go|rs))`", body)
        return list(dict.fromkeys(paths))


class LinearAdapter:
    """GraphQL client & payload adapter for Linear Issues and Relations."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        endpoint: str = "https://api.linear.app/graphql",
        timeout_seconds: float = 15.0,
    ) -> None:
        self.api_key = api_key or os.getenv("LINEAR_API_KEY", "")
        self.endpoint = endpoint
        self.timeout_seconds = timeout_seconds

    def _graphql(self, query: str, variables: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        payload = {"query": query, "variables": variables or {}}
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": self.api_key,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def fetch_issues(self, team_key: Optional[str] = None, limit: int = 50) -> List[IssueRecord]:
        gql = """
        query($first: Int!) {
          issues(first: $first, filter: { state: { type: { nin: ["completed", "canceled"] } } }) {
            nodes {
              identifier
              title
              description
              priority
              estimate
              url
              state { name }
              labels { nodes { name } }
              inverseRelations {
                nodes {
                  type
                  issue { identifier }
                }
              }
            }
          }
        }
        """
        resp = self._graphql(gql, {"first": limit})
        nodes = resp.get("data", {}).get("issues", {}).get("nodes", [])
        if team_key:
            nodes = [n for n in nodes if str(n.get("identifier", "")).startswith(f"{team_key}-")]
        return self.parse_linear_payload(nodes)

    def parse_linear_payload(self, nodes: List[Dict[str, Any]]) -> List[IssueRecord]:
        """Normalizes Linear GraphQL issue nodes into IssueRecords."""
        priority_map = {1: 5, 2: 4, 3: 3, 4: 2, 0: 3}
        records: List[IssueRecord] = []

        for node in nodes:
            ident = str(node.get("identifier", node.get("id", "")))
            title = str(node.get("title", ident))
            desc = str(node.get("description") or "")
            raw_prio = int(node.get("priority") or 0)
            prio = priority_map.get(raw_prio, 3)
            est = float(node.get("estimate") or 4.0)
            raw_labels = [
                l.get("name", "") for l in node.get("labels", {}).get("nodes", [])
                if isinstance(l, dict)
            ]

            blocked_by: List[str] = []
            for rel in node.get("inverseRelations", {}).get("nodes", []):
                if isinstance(rel, dict) and rel.get("type") == "blocks":
                    blocker = rel.get("issue", {}).get("identifier")
                    if blocker:
                        blocked_by.append(str(blocker))

            explicit_mods = GitHubAdapter._extract_file_hints(desc)
            records.append(IssueRecord(
                external_id=ident,
                source="linear",
                title=title,
                description=desc,
                priority=prio,
                labels=raw_labels,
                blocked_by=blocked_by,
                estimated_duration=max(0.5, est),
                impacted_modules=explicit_mods,
                url=str(node.get("url", "")),
                state=str((node.get("state") or {}).get("name", "open")),
            ))
        return records

    def post_comment(self, issue_id: str, body: str) -> Dict[str, Any]:
        mutation = """
        mutation($issueId: String!, $body: String!) {
          commentCreate(input: { issueId: $issueId, body: $body }) {
            success
          }
        }
        """
        return self._graphql(mutation, {"issueId": issue_id, "body": body})


class IssueGraphImporter:
    """
    Converts GitHub / Linear IssueRecords into AON TaskNodes, infers impacted
    codebase modules via WikiGraph/RAG, and registers issue nodes in WikiGraph.
    """

    def __init__(
        self,
        wiki_graph: Optional[WikiGraph] = None,
        rag_service: Optional[RAGService] = None,
        known_modules: Optional[Iterable[str]] = None,
    ) -> None:
        self.wiki_graph = wiki_graph
        self.rag_service = rag_service
        self.known_modules = list(known_modules or [])

    def import_issues(self, issues: List[IssueRecord]) -> List[TaskNode]:
        known_ids = {iss.external_id for iss in issues}
        tasks: List[TaskNode] = []

        for iss in issues:
            preds = [b for b in iss.blocked_by if b in known_ids and b != iss.external_id]
            impacted = list(iss.impacted_modules)
            if not impacted:
                impacted = self._infer_impacted_modules(iss)

            task = TaskNode(
                task_id=iss.external_id,
                title=iss.title,
                description=iss.description,
                estimated_duration=max(0.5, float(iss.estimated_duration)),
                predecessors=preds,
                impacted_modules=impacted,
                priority=max(1, min(5, int(iss.priority))),
            )
            tasks.append(task)

            if self.wiki_graph is not None:
                self.wiki_graph.add_task(
                    task_id=task.task_id,
                    title=task.title,
                    impacted_modules=impacted,
                )

        logger.info("Imported %d external issues into TaskNodes", len(tasks))
        return tasks

    def _infer_impacted_modules(self, issue: IssueRecord) -> List[str]:
        text = f"{issue.title} {issue.description}".lower()
        matched: List[str] = []

        # 1. Filename / stem matching against known codebase modules
        for mod in self.known_modules:
            stem = Path(mod).stem.lower()
            if mod.lower() in text or (len(stem) >= 3 and stem in text):
                matched.append(mod)

        # 2. Semantic RAG lookup fallback
        if not matched and self.rag_service is not None:
            resp = self.rag_service.query(ContextQuery(query_text=f"{issue.title} {issue.description}", top_k=2))
            for chunk in resp.relevant_chunks:
                mod_id = chunk.get("metadata", {}).get("module_id")
                if mod_id and mod_id not in matched:
                    matched.append(mod_id)

        return matched[:3]
