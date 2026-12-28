"""
PageRank-Ranked Polyglot Repository Map Generator (Aider RepoMap Style).

Synthesizes a compact, token-budgeted structural map of codebase modules,
classes, interfaces, and function signatures ranked by NetworkX PageRank
over the cross-file AST call and import dependency graph.
"""

from typing import Dict, List, Optional, Sequence
import networkx as nx

from project_marl.core.schemas import CodebaseModuleNode, DependencyEdge
from project_marl.graph.ast_parser import CodeASTAnalyzer, ParsedSymbol
from project_marl.core.logging import setup_logger

logger = setup_logger("repo_map")


class RepoMapGenerator:
    """
    Ranks codebase modules and symbols using PageRank on the polyglot call/import
    graph and formats a concise structural RepoMap fitting a token budget.
    """

    def __init__(
        self,
        analyzer: Optional[CodeASTAnalyzer] = None,
        modules: Optional[Dict[str, CodebaseModuleNode]] = None,
        edges: Optional[List[DependencyEdge]] = None,
        module_symbols: Optional[Dict[str, List[ParsedSymbol]]] = None,
    ) -> None:
        self.analyzer = analyzer
        self.modules = modules if modules is not None else (analyzer.modules if analyzer else {})
        self.module_symbols = (
            module_symbols
            if module_symbols is not None
            else (analyzer.module_symbols if analyzer else {})
        )
        self.edges = edges if edges is not None else (analyzer.build_code_dependency_edges() if analyzer else [])

    def rank_modules(self, focus_modules: Optional[Sequence[str]] = None) -> List[tuple[str, float]]:
        """Computes personalized PageRank scores for all analyzed codebase modules."""
        if not self.modules:
            return []

        g = nx.DiGraph()
        for mod_id in self.modules:
            g.add_node(mod_id)

        for edge in self.edges:
            if edge.source in self.modules and edge.target in self.modules:
                prev_w = g[edge.source][edge.target]["weight"] if g.has_edge(edge.source, edge.target) else 0.0
                g.add_edge(edge.source, edge.target, weight=prev_w + float(edge.weight))

        personalization: Optional[Dict[str, float]] = None
        if focus_modules:
            focus_set = set(focus_modules)
            matched = [
                m for m in self.modules
                if m in focus_set or any(m.endswith(f) or f.endswith(m) for f in focus_set)
            ]
            if matched:
                personalization = {
                    m: (1.0 if m in matched else 0.05) for m in self.modules
                }

        if g.number_of_edges() == 0:
            ranked = [
                (
                    mid,
                    (1.0 if personalization and personalization.get(mid, 0.0) > 0.5 else 0.1)
                    + len(mod.functions_defined) * 0.01,
                )
                for mid, mod in self.modules.items()
            ]
            ranked.sort(key=lambda item: (-item[1], item[0]))
            return ranked

        try:
            scores = nx.pagerank(g, alpha=0.85, personalization=personalization, weight="weight")
        except Exception:
            scores = {mid: 1.0 / len(self.modules) for mid in self.modules}

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked

    def generate_repo_map(
        self,
        focus_modules: Optional[Sequence[str]] = None,
        max_tokens: int = 800,
    ) -> str:
        """
        Generates a compact, PageRank-ordered RepoMap within ~max_tokens (~4 chars/token).
        """
        ranked = self.rank_modules(focus_modules=focus_modules)
        if not ranked:
            return "(empty repository map)"

        char_budget = max(120, max_tokens * 4)
        lines: List[str] = ["# Repository Structural Map (PageRank-Ranked)"]
        used_chars = len(lines[0]) + 1

        for mod_id, score in ranked:
            mod = self.modules[mod_id]
            symbols = self.module_symbols.get(mod_id, [])
            non_imports = [s for s in symbols if s.symbol_type != "import"]

            header = f"\n## {mod_id} [{mod.language}] (rank={score:.3f}, cc={mod.cyclomatic_complexity:.0f})"
            if used_chars + len(header) + 1 > char_budget:
                break
            lines.append(header)
            used_chars += len(header) + 1

            if non_imports:
                for sym in non_imports[:12]:
                    entry = f"  - {sym.symbol_type}: {sym.signature} (L{sym.start_line}-{sym.end_line})"
                    if used_chars + len(entry) + 1 > char_budget:
                        return "\n".join(lines)
                    lines.append(entry)
                    used_chars += len(entry) + 1
            else:
                for fn in (getattr(mod, "functions_defined", []) or [])[:8]:
                    entry = f"  - symbol: {fn}"
                    if used_chars + len(entry) + 1 > char_budget:
                        return "\n".join(lines)
                    lines.append(entry)
                    used_chars += len(entry) + 1

        return "\n".join(lines)
