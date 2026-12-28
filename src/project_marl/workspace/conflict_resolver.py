"""
Polyglot AST-Aware Pre-Merge Conflict Analysis & Structural 3-Way Auto-Merge Engine.

Supports:
    - Python (stdlib `ast`) and TypeScript/TSX, JavaScript/JSX, Go, Rust (`PolyglotParserRegistry`).
    - Optional `mergiraf` CLI integration when available on PATH.
    - Built-in structural 3-way AST subtree merging for non-overlapping symbol additions/edits.
    - Escalation payloads (and optional LLM resolution) for true semantic symbol collisions.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Any
import ast
import difflib
import os
import shutil
import subprocess
import tempfile

from project_marl.graph.ast_parser import PolyglotParserRegistry, SUPPORTED_EXTENSIONS
from project_marl.core.logging import setup_logger

logger = setup_logger("conflict_resolver")


@dataclass
class SymbolModification:
    """Represents a modified syntactic construct in a file."""
    file_path: str
    symbol_type: str  # 'function', 'class', 'method', 'interface', 'type', 'import'
    symbol_name: str
    change_type: str  # 'added', 'modified', 'deleted'
    line_start: int = 0
    line_end: int = 0


@dataclass
class ConflictReport:
    """Comprehensive conflict analysis report between two workspaces or branches."""
    branch_a: str
    branch_b: str
    has_file_collision: bool
    has_symbol_collision: bool
    overlapping_files: List[str] = field(default_factory=list)
    symbol_collisions: List[Dict[str, Any]] = field(default_factory=list)
    conflict_risk_score: float = 0.0
    recommendation: str = "SAFE_TO_MERGE"

    def is_mergeable(self) -> bool:
        return self.recommendation in ("SAFE_TO_MERGE", "LOW_RISK_DIFF", "AST_AUTO_MERGED")


@dataclass
class FileMergeResult:
    """Result of structural 3-way AST merge for a single file."""
    file_path: str
    success: bool
    merged_content: str = ""
    strategy: str = "ast_3way"  # "mergiraf", "ast_3way", "conflict"
    collisions: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class MergeOutcome:
    """Result of attempting structural 3-way auto-merge across overlapping files."""
    success: bool
    merged_files: Dict[str, str] = field(default_factory=dict)
    unresolved_collisions: List[Dict[str, Any]] = field(default_factory=list)
    recommendation: str = "AST_AUTO_MERGED"
    escalation_payload: Optional[Dict[str, Any]] = None


class ASTConflictResolver:
    """
    Performs polyglot pre-merge static analysis and structural 3-way AST merging
    on parallel agent worktrees.
    """

    def __init__(self, repo_dir: Optional[str] = None) -> None:
        self.repo_dir = Path(repo_dir).resolve() if repo_dir else Path.cwd().resolve()
        self.parser_registry = PolyglotParserRegistry()

    def analyze_worktrees(
        self,
        worktree_a_path: str,
        worktree_b_path: str,
        base_path: Optional[str] = None,
        branch_a_name: str = "worktree_a",
        branch_b_name: str = "worktree_b",
    ) -> ConflictReport:
        """Analyzes file differences and polyglot AST symbol overlap between two worktrees."""
        wt_a = Path(worktree_a_path)
        wt_b = Path(worktree_b_path)
        base = Path(base_path) if base_path else self.repo_dir

        mods_a = self._get_modified_files_in_worktree(wt_a, base)
        mods_b = self._get_modified_files_in_worktree(wt_b, base)

        overlapping_files = sorted(list(mods_a.intersection(mods_b)))
        has_file_collision = len(overlapping_files) > 0

        symbol_collisions: List[Dict[str, Any]] = []

        for rel_file in overlapping_files:
            file_a = wt_a / rel_file
            file_b = wt_b / rel_file
            base_file = base / rel_file

            code_a = file_a.read_text(encoding="utf-8", errors="replace") if file_a.exists() else ""
            code_b = file_b.read_text(encoding="utf-8", errors="replace") if file_b.exists() else ""
            code_base = base_file.read_text(encoding="utf-8", errors="replace") if base_file.exists() else ""

            ext = Path(rel_file).suffix.lower()
            if ext == ".py":
                symbol_collisions.extend(
                    self._analyze_python_ast_collisions_text(code_a, code_b, code_base, rel_file)
                )
            elif ext in SUPPORTED_EXTENSIONS:
                symbol_collisions.extend(
                    self._analyze_polyglot_ast_collisions_text(code_a, code_b, code_base, rel_file)
                )
            else:
                if self._has_textual_conflict(file_a, file_b, base_file):
                    symbol_collisions.append({
                        "file": rel_file,
                        "symbol_type": "text_block",
                        "symbol_name": rel_file,
                        "conflict_detail": "Overlapping text diff lines",
                    })

        return self._build_report(branch_a_name, branch_b_name, overlapping_files, symbol_collisions)

    def analyze_contents(
        self,
        base_files: Dict[str, str],
        ours_files: Dict[str, str],
        theirs_files: Dict[str, str],
        branch_a_name: str = "ours",
        branch_b_name: str = "theirs",
    ) -> ConflictReport:
        """Analyzes symbol collisions directly from in-memory file maps."""
        mods_a = {f for f, txt in ours_files.items() if txt != base_files.get(f, "")}
        mods_b = {f for f, txt in theirs_files.items() if txt != base_files.get(f, "")}
        overlapping_files = sorted(mods_a.intersection(mods_b))

        symbol_collisions: List[Dict[str, Any]] = []
        for rel_file in overlapping_files:
            code_a = ours_files.get(rel_file, "")
            code_b = theirs_files.get(rel_file, "")
            code_base = base_files.get(rel_file, "")
            ext = Path(rel_file).suffix.lower()
            if ext == ".py":
                symbol_collisions.extend(
                    self._analyze_python_ast_collisions_text(code_a, code_b, code_base, rel_file)
                )
            elif ext in SUPPORTED_EXTENSIONS:
                symbol_collisions.extend(
                    self._analyze_polyglot_ast_collisions_text(code_a, code_b, code_base, rel_file)
                )
            elif code_a != code_b:
                symbol_collisions.append({
                    "file": rel_file,
                    "symbol_type": "text_block",
                    "symbol_name": rel_file,
                    "conflict_detail": "Overlapping text content",
                })

        return self._build_report(branch_a_name, branch_b_name, overlapping_files, symbol_collisions)

    @staticmethod
    def _build_report(
        branch_a_name: str,
        branch_b_name: str,
        overlapping_files: List[str],
        symbol_collisions: List[Dict[str, Any]],
    ) -> ConflictReport:
        has_file_collision = len(overlapping_files) > 0
        has_symbol_collision = len(symbol_collisions) > 0

        if not has_file_collision:
            risk_score = 0.0
            recommendation = "SAFE_TO_MERGE"
        elif not has_symbol_collision:
            risk_score = min(0.35, 0.10 * len(overlapping_files))
            recommendation = "LOW_RISK_DIFF"
        else:
            risk_score = min(1.0, 0.40 + 0.35 * len(symbol_collisions))
            recommendation = "BLOCKING_MERGE_DISPUTE" if risk_score >= 0.70 else "AST_COLLISION_WARNING"

        return ConflictReport(
            branch_a=branch_a_name,
            branch_b=branch_b_name,
            has_file_collision=has_file_collision,
            has_symbol_collision=has_symbol_collision,
            overlapping_files=overlapping_files,
            symbol_collisions=symbol_collisions,
            conflict_risk_score=round(risk_score, 2),
            recommendation=recommendation,
        )

    def merge_file_three_way(
        self,
        base_code: str,
        ours_code: str,
        theirs_code: str,
        rel_path: str,
    ) -> FileMergeResult:
        """
        Performs syntax-aware 3-way AST merge for Python and polyglot files.
        Uses `mergiraf` CLI if installed, else built-in structural AST subtree merging.
        """
        if ours_code == theirs_code:
            return FileMergeResult(file_path=rel_path, success=True, merged_content=ours_code, strategy="identical")
        if ours_code == base_code:
            return FileMergeResult(file_path=rel_path, success=True, merged_content=theirs_code, strategy="fast_forward")
        if theirs_code == base_code:
            return FileMergeResult(file_path=rel_path, success=True, merged_content=ours_code, strategy="fast_forward")

        # 1. Optional external Mergiraf driver
        mergiraf_bin = shutil.which("mergiraf")
        if mergiraf_bin:
            mg_res = self._try_mergiraf_merge(mergiraf_bin, base_code, ours_code, theirs_code, rel_path)
            if mg_res is not None:
                return mg_res

        # 2. Built-in structural 3-way AST merge
        ext = Path(rel_path).suffix.lower()
        if ext == ".py":
            return self._merge_python_ast_three_way(base_code, ours_code, theirs_code, rel_path)
        if ext in SUPPORTED_EXTENSIONS:
            return self._merge_polyglot_ast_three_way(base_code, ours_code, theirs_code, rel_path)

        return FileMergeResult(
            file_path=rel_path,
            success=False,
            strategy="conflict",
            collisions=[{
                "file": rel_path,
                "symbol_type": "text_block",
                "symbol_name": rel_path,
                "conflict_detail": "Non-AST file modified differently on both branches.",
            }],
        )

    def auto_merge_contents(
        self,
        base_files: Dict[str, str],
        ours_files: Dict[str, str],
        theirs_files: Dict[str, str],
        wiki_graph: Optional[Any] = None,
    ) -> MergeOutcome:
        """
        Attempts structural 3-way AST auto-merge across all overlapping modified files.
        Builds an escalation payload if true semantic symbol collisions remain.
        """
        all_paths = sorted(set(base_files.keys()) | set(ours_files.keys()) | set(theirs_files.keys()))
        merged_files: Dict[str, str] = {}
        unresolved: List[Dict[str, Any]] = []

        for rel_path in all_paths:
            b = base_files.get(rel_path, "")
            o = ours_files.get(rel_path, b)
            t = theirs_files.get(rel_path, b)
            if o == b and t == b:
                merged_files[rel_path] = b
                continue
            res = self.merge_file_three_way(b, o, t, rel_path)
            if res.success:
                merged_files[rel_path] = res.merged_content
            else:
                unresolved.extend(res.collisions)

        if unresolved:
            escalation = self.build_escalation_payload(
                unresolved=unresolved,
                base_files=base_files,
                ours_files=ours_files,
                theirs_files=theirs_files,
                wiki_graph=wiki_graph,
            )
            return MergeOutcome(
                success=False,
                merged_files=merged_files,
                unresolved_collisions=unresolved,
                recommendation="BLOCKING_MERGE_DISPUTE",
                escalation_payload=escalation,
            )

        return MergeOutcome(
            success=True,
            merged_files=merged_files,
            unresolved_collisions=[],
            recommendation="AST_AUTO_MERGED",
        )

    def build_escalation_payload(
        self,
        unresolved: List[Dict[str, Any]],
        base_files: Dict[str, str],
        ours_files: Dict[str, str],
        theirs_files: Dict[str, str],
        wiki_graph: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Builds a structured escalation payload for a Merge Resolver Sub-Agent or HITL gate."""
        files = sorted({c["file"] for c in unresolved if "file" in c})
        diffs: Dict[str, Dict[str, str]] = {}
        contracts: List[str] = []

        for f in files:
            diffs[f] = {
                "base": base_files.get(f, ""),
                "ours": ours_files.get(f, ""),
                "theirs": theirs_files.get(f, ""),
            }
            if wiki_graph is not None:
                try:
                    sub = wiki_graph.query_subgraph_context([f])
                    for adr in sub.get("adrs", []):
                        contracts.append(f"{adr.get('title')}: {adr.get('decision', '')}")
                except Exception:
                    pass

        return {
            "status": "BLOCKING_MERGE_DISPUTE",
            "collisions": unresolved,
            "file_diffs": diffs,
            "wiki_contracts": contracts,
        }

    def _try_mergiraf_merge(
        self,
        mergiraf_bin: str,
        base_code: str,
        ours_code: str,
        theirs_code: str,
        rel_path: str,
    ) -> Optional[FileMergeResult]:
        try:
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp)
                suffix = Path(rel_path).suffix or ".txt"
                f_base = p / f"base{suffix}"
                f_ours = p / f"ours{suffix}"
                f_theirs = p / f"theirs{suffix}"
                f_base.write_text(base_code, encoding="utf-8")
                f_ours.write_text(ours_code, encoding="utf-8")
                f_theirs.write_text(theirs_code, encoding="utf-8")

                proc = subprocess.run(
                    [mergiraf_bin, "merge", str(f_base), str(f_ours), str(f_theirs)],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    stdin=subprocess.DEVNULL,
                )
                if proc.returncode == 0:
                    merged_txt = f_ours.read_text(encoding="utf-8", errors="replace")
                    if "<<<<<<<" not in merged_txt:
                        return FileMergeResult(
                            file_path=rel_path,
                            success=True,
                            merged_content=merged_txt,
                            strategy="mergiraf",
                        )
        except Exception as e:
            logger.debug("Mergiraf fallback triggered: %s", e)
        return None

    def _merge_python_ast_three_way(
        self,
        base_code: str,
        ours_code: str,
        theirs_code: str,
        rel_path: str,
    ) -> FileMergeResult:
        try:
            ast_base = ast.parse(base_code)
            ast_ours = ast.parse(ours_code)
            ast_theirs = ast.parse(theirs_code)
        except SyntaxError:
            return FileMergeResult(
                file_path=rel_path,
                success=False,
                strategy="conflict",
                collisions=[{
                    "file": rel_path,
                    "symbol_type": "syntax_error",
                    "symbol_name": rel_path,
                    "conflict_detail": "Python syntax error in one of the branches",
                }],
            )

        base_imports, base_syms = self._extract_python_top_level_chunks(ast_base, base_code)
        ours_imports, ours_syms = self._extract_python_top_level_chunks(ast_ours, ours_code)
        theirs_imports, theirs_syms = self._extract_python_top_level_chunks(ast_theirs, theirs_code)

        merged_imports = self._merge_import_lists(base_imports, ours_imports, theirs_imports)
        merged_chunks, collisions = self._merge_symbol_chunks(
            base_syms, ours_syms, theirs_syms, rel_path
        )

        # Also catch method-level collisions inside modified classes
        if not collisions:
            method_collisions = self._analyze_python_ast_collisions_text(
                ours_code, theirs_code, base_code, rel_path
            )
            # Only block on true symbol collisions
            if method_collisions:
                collisions.extend(method_collisions)

        if collisions:
            return FileMergeResult(
                file_path=rel_path,
                success=False,
                strategy="conflict",
                collisions=collisions,
            )

        sections: List[str] = []
        if merged_imports:
            sections.append("\n".join(merged_imports))
        sections.extend(merged_chunks)
        merged_text = "\n\n".join(s.strip("\n") for s in sections if s.strip()) + "\n"

        try:
            ast.parse(merged_text)
        except SyntaxError as e:
            return FileMergeResult(
                file_path=rel_path,
                success=False,
                strategy="conflict",
                collisions=[{
                    "file": rel_path,
                    "symbol_type": "syntax_error",
                    "symbol_name": rel_path,
                    "conflict_detail": f"Merged Python AST failed syntax check: {e}",
                }],
            )

        return FileMergeResult(
            file_path=rel_path,
            success=True,
            merged_content=merged_text,
            strategy="ast_3way",
        )

    def _merge_polyglot_ast_three_way(
        self,
        base_code: str,
        ours_code: str,
        theirs_code: str,
        rel_path: str,
    ) -> FileMergeResult:
        p_base = self.parser_registry.parse_source(base_code, rel_path)
        p_ours = self.parser_registry.parse_source(ours_code, rel_path)
        p_theirs = self.parser_registry.parse_source(theirs_code, rel_path)

        base_imports = [s.raw_text.strip() for s in p_base.symbols if s.symbol_type == "import"]
        ours_imports = [s.raw_text.strip() for s in p_ours.symbols if s.symbol_type == "import"]
        theirs_imports = [s.raw_text.strip() for s in p_theirs.symbols if s.symbol_type == "import"]

        base_syms = [(f"{s.symbol_type}:{s.name}", s.symbol_type, s.name, s.raw_text, s.body_hash)
                     for s in p_base.symbols if s.symbol_type != "import"]
        ours_syms = [(f"{s.symbol_type}:{s.name}", s.symbol_type, s.name, s.raw_text, s.body_hash)
                     for s in p_ours.symbols if s.symbol_type != "import"]
        theirs_syms = [(f"{s.symbol_type}:{s.name}", s.symbol_type, s.name, s.raw_text, s.body_hash)
                       for s in p_theirs.symbols if s.symbol_type != "import"]

        if not base_syms and not ours_syms and not theirs_syms:
            return FileMergeResult(
                file_path=rel_path,
                success=False,
                strategy="conflict",
                collisions=[{
                    "file": rel_path,
                    "symbol_type": "text_block",
                    "symbol_name": rel_path,
                    "conflict_detail": "No top-level symbols detected for AST 3-way merge.",
                }],
            )

        merged_imports = self._merge_import_lists(base_imports, ours_imports, theirs_imports)
        merged_chunks, collisions = self._merge_symbol_chunks(
            base_syms, ours_syms, theirs_syms, rel_path
        )
        if collisions:
            return FileMergeResult(
                file_path=rel_path,
                success=False,
                strategy="conflict",
                collisions=collisions,
            )

        sections: List[str] = []
        if merged_imports:
            sections.append("\n".join(merged_imports))
        sections.extend(merged_chunks)
        merged_text = "\n\n".join(s.strip("\n") for s in sections if s.strip()) + "\n"

        return FileMergeResult(
            file_path=rel_path,
            success=True,
            merged_content=merged_text,
            strategy="ast_3way",
        )

    @staticmethod
    def _extract_python_top_level_chunks(
        tree: ast.Module,
        source: str,
    ) -> Tuple[List[str], List[Tuple[str, str, str, str, str]]]:
        lines = source.splitlines()
        imports: List[str] = []
        chunks: List[Tuple[str, str, str, str, str]] = []

        for idx, node in enumerate(ast.iter_child_nodes(tree)):
            start = getattr(node, "lineno", 1)
            end = getattr(node, "end_lineno", start)
            raw = "\n".join(lines[start - 1: end])
            dumped = ast.dump(node)
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imports.append(raw.strip())
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                chunks.append((f"function:{node.name}", "function", node.name, raw, dumped))
            elif isinstance(node, ast.ClassDef):
                chunks.append((f"class:{node.name}", "class", node.name, raw, dumped))
            else:
                # Top-level assignment or expression (e.g. module docstring, constant)
                if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    key_name = "__docstring__"
                elif isinstance(node, ast.Assign) and node.targets and isinstance(node.targets[0], ast.Name):
                    key_name = node.targets[0].id
                else:
                    key_name = f"stmt_{idx}"
                chunks.append((f"stmt:{key_name}", "statement", key_name, raw, dumped))

        return imports, chunks

    @staticmethod
    def _merge_import_lists(
        base_imports: List[str],
        ours_imports: List[str],
        theirs_imports: List[str],
    ) -> List[str]:
        base_set = set(base_imports)
        ours_set = set(ours_imports)
        theirs_set = set(theirs_imports)

        kept: List[str] = []
        seen: Set[str] = set()
        for imp in base_imports:
            # Keep unless deleted by one side and untouched by other
            in_o = imp in ours_set
            in_t = imp in theirs_set
            if in_o and in_t:
                if imp not in seen:
                    kept.append(imp)
                    seen.add(imp)
        for imp in ours_imports + theirs_imports:
            if imp not in base_set and imp not in seen:
                kept.append(imp)
                seen.add(imp)
        return kept

    @staticmethod
    def _merge_symbol_chunks(
        base_syms: List[Tuple[str, str, str, str, str]],
        ours_syms: List[Tuple[str, str, str, str, str]],
        theirs_syms: List[Tuple[str, str, str, str, str]],
        rel_path: str,
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        base_map = {k: (stype, name, raw, digest) for k, stype, name, raw, digest in base_syms}
        ours_map = {k: (stype, name, raw, digest) for k, stype, name, raw, digest in ours_syms}
        theirs_map = {k: (stype, name, raw, digest) for k, stype, name, raw, digest in theirs_syms}

        ordered_keys: List[str] = []
        for k, *_ in base_syms + ours_syms + theirs_syms:
            if k not in ordered_keys:
                ordered_keys.append(k)

        merged: List[str] = []
        collisions: List[Dict[str, Any]] = []

        for key in ordered_keys:
            b = base_map.get(key)
            o = ours_map.get(key)
            t = theirs_map.get(key)

            b_dig = b[3] if b else None
            o_dig = o[3] if o else None
            t_dig = t[3] if t else None

            if o_dig == t_dig:
                if o is not None:
                    merged.append(o[2])
            elif o_dig == b_dig:
                if t is not None:
                    merged.append(t[2])
            elif t_dig == b_dig:
                if o is not None:
                    merged.append(o[2])
            else:
                meta = o or t or b
                stype = meta[0] if meta else "symbol"
                name = meta[1] if meta else key
                collisions.append({
                    "file": rel_path,
                    "symbol_type": stype,
                    "symbol_name": name,
                    "conflict_detail": f"Both branches modified {stype} '{name}' with differing implementations.",
                })

        return merged, collisions

    def _get_modified_files_in_worktree(self, worktree_path: Path, base_path: Path) -> Set[str]:
        """Returns set of relative paths modified in the worktree compared to base."""
        modified: List[str] = []
        try:
            res = subprocess.run(
                ["git", "-C", str(worktree_path), "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=False,
                encoding="utf-8",
                errors="replace",
                stdin=subprocess.DEVNULL,
            )
            if res.returncode == 0:
                for line in res.stdout.splitlines():
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        modified.append(parts[-1])
        except Exception:
            pass

        for root, _, files in os.walk(worktree_path):
            if any(part.startswith(".") for part in Path(root).parts if part not in (".", "..")):
                continue
            for f in files:
                wt_file = Path(root) / f
                rel_path = wt_file.relative_to(worktree_path).as_posix()
                base_file = base_path / rel_path
                if not base_file.exists() or wt_file.stat().st_mtime != base_file.stat().st_mtime:
                    try:
                        if not base_file.exists() or wt_file.read_bytes() != base_file.read_bytes():
                            modified.append(rel_path)
                    except Exception:
                        pass

        return set(modified)

    def _analyze_python_ast_collisions(
        self,
        file_a: Path,
        file_b: Path,
        base_file: Path,
        rel_path: str,
    ) -> List[Dict[str, Any]]:
        code_a = file_a.read_text(encoding="utf-8", errors="replace") if file_a.exists() else ""
        code_b = file_b.read_text(encoding="utf-8", errors="replace") if file_b.exists() else ""
        code_base = base_file.read_text(encoding="utf-8", errors="replace") if base_file.exists() else ""
        return self._analyze_python_ast_collisions_text(code_a, code_b, code_base, rel_path)

    def _analyze_python_ast_collisions_text(
        self,
        code_a: str,
        code_b: str,
        code_base: str,
        rel_path: str,
    ) -> List[Dict[str, Any]]:
        collisions: List[Dict[str, Any]] = []
        try:
            ast_a = ast.parse(code_a)
            ast_b = ast.parse(code_b)
            ast_base = ast.parse(code_base)
        except SyntaxError:
            return [{
                "file": rel_path,
                "symbol_type": "syntax_error",
                "symbol_name": rel_path,
                "conflict_detail": "Python syntax error in one of the branches",
            }]

        symbols_a = self._extract_symbols(ast_a)
        symbols_b = self._extract_symbols(ast_b)
        symbols_base = self._extract_symbols(ast_base)

        all_symbol_keys = set(symbols_a.keys()).union(symbols_b.keys())
        for key in all_symbol_keys:
            name, sym_type = key
            # Ignore outer class dump when we already compare individual methods unless class header/bases changed
            code_piece_a = symbols_a.get(key)
            code_piece_b = symbols_b.get(key)
            code_piece_base = symbols_base.get(key)

            changed_in_a = code_piece_a != code_piece_base
            changed_in_b = code_piece_b != code_piece_base

            if changed_in_a and changed_in_b and code_piece_a != code_piece_b:
                if sym_type == "class":
                    # Check if methods collided; if a method inside the class collided it will be reported,
                    # otherwise check if non-method class body collided
                    has_method_collision = any(
                        m_type == "method" and m_name.startswith(f"{name}.")
                        and symbols_a.get((m_name, m_type)) != symbols_base.get((m_name, m_type))
                        and symbols_b.get((m_name, m_type)) != symbols_base.get((m_name, m_type))
                        and symbols_a.get((m_name, m_type)) != symbols_b.get((m_name, m_type))
                        for (m_name, m_type) in all_symbol_keys
                    )
                    if has_method_collision:
                        continue
                collisions.append({
                    "file": rel_path,
                    "symbol_type": sym_type,
                    "symbol_name": name,
                    "conflict_detail": f"Both branches modified {sym_type} '{name}' with differing implementations.",
                })

        return collisions

    def _analyze_polyglot_ast_collisions_text(
        self,
        code_a: str,
        code_b: str,
        code_base: str,
        rel_path: str,
    ) -> List[Dict[str, Any]]:
        """Compares polyglot parsed symbols (TS, TSX, JS, Go, Rust) across branches A, B, and base."""
        p_a = self.parser_registry.parse_source(code_a, rel_path)
        p_b = self.parser_registry.parse_source(code_b, rel_path)
        p_base = self.parser_registry.parse_source(code_base, rel_path)

        sym_a = {(s.name, s.symbol_type): s.body_hash for s in p_a.symbols if s.symbol_type != "import"}
        sym_b = {(s.name, s.symbol_type): s.body_hash for s in p_b.symbols if s.symbol_type != "import"}
        sym_base = {(s.name, s.symbol_type): s.body_hash for s in p_base.symbols if s.symbol_type != "import"}

        collisions: List[Dict[str, Any]] = []
        for key in sorted(set(sym_a.keys()) | set(sym_b.keys())):
            name, stype = key
            h_a = sym_a.get(key)
            h_b = sym_b.get(key)
            h_base = sym_base.get(key)
            if h_a != h_base and h_b != h_base and h_a != h_b:
                collisions.append({
                    "file": rel_path,
                    "symbol_type": stype,
                    "symbol_name": name,
                    "conflict_detail": f"Both branches modified {stype} '{name}' with differing implementations.",
                })
        return collisions

    def _extract_symbols(self, tree: ast.AST) -> Dict[Tuple[str, str], str]:
        """Extracts { (symbol_name, symbol_type): ast_dump } for Python AST."""
        symbols: Dict[Tuple[str, str], str] = {}
        for node in ast.iter_child_nodes(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                symbols[(node.name, "function")] = ast.dump(node)
            elif isinstance(node, ast.ClassDef):
                symbols[(node.name, "class")] = ast.dump(node)
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        symbols[(f"{node.name}.{item.name}", "method")] = ast.dump(item)
        return symbols

    def _has_textual_conflict(self, file_a: Path, file_b: Path, base_file: Path) -> bool:
        if not file_a.exists() or not file_b.exists():
            return True
        lines_a = file_a.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        lines_b = file_b.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
        matcher = difflib.SequenceMatcher(None, lines_a, lines_b)
        return matcher.ratio() < 0.95
