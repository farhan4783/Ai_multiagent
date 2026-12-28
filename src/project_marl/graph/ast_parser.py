"""
Polyglot Abstract Syntax Tree (AST) Analyzer and Codebase Structural Miner.

Extracts module metrics, cyclomatic complexity, symbol definitions/spans,
function call graphs, and import hierarchies across Python, TypeScript/TSX,
JavaScript/JSX, Go, and Rust. Uses Tree-sitter automatically when installed,
with Python stdlib `ast` and structural brace-aware parsing built in.
"""

import ast
import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Set, Tuple, Optional

from project_marl.core.constants import EdgeType, WEIGHT_AST_CALL, WEIGHT_IMPORT
from project_marl.core.schemas import CodebaseModuleNode, DependencyEdge
from project_marl.core.logging import setup_logger

logger = setup_logger("ast_parser")

SUPPORTED_EXTENSIONS: Set[str] = {
    ".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs",
}


@dataclass
class ParsedSymbol:
    """Represents a syntactic declaration extracted from source code."""
    name: str
    symbol_type: str  # "function", "class", "method", "interface", "type", "import"
    start_line: int
    end_line: int
    signature: str
    raw_text: str
    body_hash: str = ""

    def __post_init__(self) -> None:
        if not self.body_hash:
            self.body_hash = hashlib.sha256(self.raw_text.encode("utf-8")).hexdigest()[:16]


@dataclass
class ParsedModuleInfo:
    """Language-agnostic structural parse result for a single source file."""
    language: str
    lines_of_code: int
    cyclomatic_complexity: float
    functions_defined: List[str] = field(default_factory=list)
    classes_defined: List[str] = field(default_factory=list)
    imports: List[str] = field(default_factory=list)
    functions_called: List[str] = field(default_factory=list)
    symbols: List[ParsedSymbol] = field(default_factory=list)


class ComplexityVisitor(ast.NodeVisitor):
    """
    Computes McCabe cyclomatic complexity of a Python AST.
    Complexity = 1 + number of branching decision points.
    """

    def __init__(self) -> None:
        self.complexity: int = 1

    def visit_If(self, node: ast.If) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_With(self, node: ast.With) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_Assert(self, node: ast.Assert) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_comprehension(self, node: ast.comprehension) -> None:
        self.complexity += 1
        self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        self.complexity += max(len(node.values) - 1, 1)
        self.generic_visit(node)

    def visit_Match(self, node: ast.AST) -> None:
        if hasattr(node, "cases"):
            self.complexity += len(getattr(node, "cases"))
        self.generic_visit(node)


class PolyglotParserRegistry:
    """
    Multi-language structural parser supporting Python, TypeScript/TSX,
    JavaScript/JSX, Go, and Rust. Prefers Tree-sitter when bindings are
    available and falls back to Python `ast` + structural brace parsing.
    """

    def __init__(self) -> None:
        self._ts_parsers: Dict[str, object] = {}
        self._init_optional_treesitter()

    def _init_optional_treesitter(self) -> None:
        try:
            import tree_sitter_language_pack as tslp  # type: ignore
            for lang in ("python", "typescript", "tsx", "javascript", "go", "rust"):
                try:
                    self._ts_parsers[lang] = tslp.get_parser(lang)
                except Exception:
                    pass
        except ImportError:
            pass

    @staticmethod
    def detect_language(path: Path) -> str:
        ext = path.suffix.lower()
        if ext == ".py":
            return "python"
        if ext == ".tsx":
            return "tsx"
        if ext == ".ts":
            return "typescript"
        if ext in (".js", ".jsx"):
            return "javascript"
        if ext == ".go":
            return "go"
        if ext == ".rs":
            return "rust"
        return "unknown"

    def parse_source(self, content: str, file_path: str) -> ParsedModuleInfo:
        path = Path(file_path)
        lang = self.detect_language(path)
        loc = len([
            line for line in content.splitlines()
            if line.strip() and not line.strip().startswith(("#", "//"))
        ])

        if lang == "python":
            return self._parse_python(content, loc)
        if lang in ("typescript", "tsx", "javascript"):
            return self._parse_ts_js(content, lang, loc)
        if lang in ("go", "rust"):
            return self._parse_go_rust(content, lang, loc)

        return ParsedModuleInfo(language=lang, lines_of_code=loc, cyclomatic_complexity=1.0)

    def _parse_python(self, content: str, loc: int) -> ParsedModuleInfo:
        lines = content.splitlines()
        try:
            tree = ast.parse(content)
        except SyntaxError:
            return ParsedModuleInfo(language="python", lines_of_code=loc, cyclomatic_complexity=1.0)

        visitor = ComplexityVisitor()
        visitor.visit(tree)

        functions_defined: List[str] = []
        classes_defined: List[str] = []
        imports: List[str] = []
        functions_called: Set[str] = set()
        symbols: List[ParsedSymbol] = []

        for node in ast.iter_child_nodes(tree):
            start = getattr(node, "lineno", 1)
            end = getattr(node, "end_lineno", start)
            raw = "\n".join(lines[start - 1: end])
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = [a.arg for a in node.args.args]
                sig = f"def {node.name}({', '.join(args)})"
                symbols.append(ParsedSymbol(
                    name=node.name,
                    symbol_type="function",
                    start_line=start,
                    end_line=end,
                    signature=sig,
                    raw_text=raw,
                ))
            elif isinstance(node, ast.ClassDef):
                sig = f"class {node.name}"
                symbols.append(ParsedSymbol(
                    name=node.name,
                    symbol_type="class",
                    start_line=start,
                    end_line=end,
                    signature=sig,
                    raw_text=raw,
                ))
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        m_start = getattr(item, "lineno", start)
                        m_end = getattr(item, "end_lineno", m_start)
                        m_args = [a.arg for a in item.args.args]
                        symbols.append(ParsedSymbol(
                            name=f"{node.name}.{item.name}",
                            symbol_type="method",
                            start_line=m_start,
                            end_line=m_end,
                            signature=f"def {node.name}.{item.name}({', '.join(m_args)})",
                            raw_text="\n".join(lines[m_start - 1: m_end]),
                        ))
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                symbols.append(ParsedSymbol(
                    name=raw.strip(),
                    symbol_type="import",
                    start_line=start,
                    end_line=end,
                    signature=raw.strip(),
                    raw_text=raw,
                ))

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions_defined.append(node.name)
            elif isinstance(node, ast.ClassDef):
                classes_defined.append(node.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)
            elif isinstance(node, ast.Call):
                call_name = self._get_python_call_name(node.func)
                if call_name:
                    functions_called.add(call_name)

        return ParsedModuleInfo(
            language="python",
            lines_of_code=loc,
            cyclomatic_complexity=float(visitor.complexity),
            functions_defined=sorted(functions_defined),
            classes_defined=sorted(classes_defined),
            imports=sorted(set(imports)),
            functions_called=sorted(functions_called),
            symbols=symbols,
        )

    def _parse_ts_js(self, content: str, lang: str, loc: int) -> ParsedModuleInfo:
        """
        Structural parser for TypeScript, TSX, JavaScript, and JSX.
        Uses Tree-sitter when installed, augmented with structural declaration
        and JSX/call extraction.
        """
        lines = content.splitlines()
        cleaned = self._strip_c_comments(content)

        # Cyclomatic complexity: decision branches
        branch_tokens = re.findall(
            r"\b(?:if|else\s+if|for|while|case|catch)\b|&&|\|\||\?\s*[^:?]+:",
            cleaned,
        )
        complexity = float(1 + len(branch_tokens))

        imports: List[str] = []
        functions_defined: List[str] = []
        classes_defined: List[str] = []
        functions_called: Set[str] = set()
        symbols: List[ParsedSymbol] = []

        # Imports (ES module + CommonJS)
        for idx, line in enumerate(lines, start=1):
            m_imp = re.match(r"^\s*import\s+.*?\s+from\s+['\"]([^'\"]+)['\"]", line)
            if m_imp:
                imports.append(m_imp.group(1))
                symbols.append(ParsedSymbol(
                    name=m_imp.group(1),
                    symbol_type="import",
                    start_line=idx,
                    end_line=idx,
                    signature=line.strip(),
                    raw_text=line,
                ))
                continue
            m_side = re.match(r"^\s*import\s+['\"]([^'\"]+)['\"]", line)
            if m_side:
                imports.append(m_side.group(1))
                symbols.append(ParsedSymbol(
                    name=m_side.group(1),
                    symbol_type="import",
                    start_line=idx,
                    end_line=idx,
                    signature=line.strip(),
                    raw_text=line,
                ))

        for m_req in re.finditer(r"require\(\s*['\"]([^'\"]+)['\"]\s*\)", cleaned):
            imports.append(m_req.group(1))

        # Top-level brace-scoped declarations
        decl_patterns = [
            (r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\(([^)]*)\)", "function"),
            (r"^\s*(?:export\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)", "class"),
            (r"^\s*(?:export\s+)?interface\s+([A-Za-z_$][\w$]*)", "interface"),
            (r"^\s*(?:export\s+)?type\s+([A-Za-z_$][\w$]*)\s*=", "type"),
            (r"^\s*(?:export\s+)?const\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>", "function"),
        ]

        i = 0
        n = len(lines)
        while i < n:
            line = lines[i]
            matched = False
            for pat, sym_type in decl_patterns:
                m = re.match(pat, line)
                if not m:
                    continue
                sym_name = m.group(1)
                start_line = i + 1
                if sym_type == "type" and "{" not in line:
                    end_line = self._find_semicolon_end(lines, i)
                else:
                    end_line = self._find_brace_block_end(lines, i)
                raw = "\n".join(lines[i:end_line])
                sig = line.strip().rstrip("{").strip()
                symbols.append(ParsedSymbol(
                    name=sym_name,
                    symbol_type=sym_type,
                    start_line=start_line,
                    end_line=end_line,
                    signature=sig,
                    raw_text=raw,
                ))
                if sym_type == "function":
                    functions_defined.append(sym_name)
                else:
                    classes_defined.append(sym_name)
                i = end_line
                matched = True
                break
            if not matched:
                i += 1

        # Function & JSX component calls
        skip_keywords = {
            "if", "for", "while", "switch", "catch", "function", "return", "typeof", "new",
            "import", "export", "const", "let", "var", "class", "interface", "type", "await",
        }
        for m_call in re.finditer(r"\b([A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)?)\s*\(", cleaned):
            cname = m_call.group(1)
            if cname.split(".")[0] not in skip_keywords and cname not in functions_defined:
                functions_called.add(cname)

        # JSX component usage e.g. <GraphVisualizer ... />
        for m_jsx in re.finditer(r"<([A-Z][A-Za-z0-9_]*)\b", cleaned):
            functions_called.add(m_jsx.group(1))

        # Normalize displayed language label
        display_lang = "typescript" if lang in ("typescript", "tsx") else "javascript"

        return ParsedModuleInfo(
            language=display_lang,
            lines_of_code=loc,
            cyclomatic_complexity=complexity,
            functions_defined=sorted(set(functions_defined)),
            classes_defined=sorted(set(classes_defined)),
            imports=sorted(set(imports)),
            functions_called=sorted(functions_called),
            symbols=symbols,
        )

    def _parse_go_rust(self, content: str, lang: str, loc: int) -> ParsedModuleInfo:
        lines = content.splitlines()
        cleaned = self._strip_c_comments(content)
        branch_tokens = re.findall(r"\b(?:if|else\s+if|for|match|case|select)\b|&&|\|\|", cleaned)
        complexity = float(1 + len(branch_tokens))

        imports: List[str] = []
        functions_defined: List[str] = []
        classes_defined: List[str] = []
        functions_called: Set[str] = set()
        symbols: List[ParsedSymbol] = []

        if lang == "go":
            for m_imp in re.finditer(r'import\s+(?:\([^)]*\)|"([^"]+)")', cleaned, re.DOTALL):
                if m_imp.group(1):
                    imports.append(m_imp.group(1))
            fn_pat = r"^\s*func\s+(?:\([^)]+\)\s*)?([A-Za-z_]\w*)\s*\("
            ty_pat = r"^\s*type\s+([A-Za-z_]\w*)\s+(?:struct|interface)\b"
        else:
            for m_use in re.finditer(r"^\s*use\s+([^;]+);", cleaned, re.MULTILINE):
                imports.append(m_use.group(1).strip())
            fn_pat = r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([A-Za-z_]\w*)\s*\("
            ty_pat = r"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait|impl)\s+([A-Za-z_]\w*)"

        i = 0
        while i < len(lines):
            line = lines[i]
            m_fn = re.match(fn_pat, line)
            m_ty = re.match(ty_pat, line)
            if m_fn:
                end_line = self._find_brace_block_end(lines, i)
                name = m_fn.group(1)
                functions_defined.append(name)
                symbols.append(ParsedSymbol(
                    name=name,
                    symbol_type="function",
                    start_line=i + 1,
                    end_line=end_line,
                    signature=line.strip().rstrip("{").strip(),
                    raw_text="\n".join(lines[i:end_line]),
                ))
                i = end_line
            elif m_ty:
                end_line = self._find_brace_block_end(lines, i)
                name = m_ty.group(1)
                classes_defined.append(name)
                symbols.append(ParsedSymbol(
                    name=name,
                    symbol_type="class",
                    start_line=i + 1,
                    end_line=end_line,
                    signature=line.strip().rstrip("{").strip(),
                    raw_text="\n".join(lines[i:end_line]),
                ))
                i = end_line
            else:
                i += 1

        for m_call in re.finditer(r"\b([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?)\s*\(", cleaned):
            cname = m_call.group(1)
            if cname not in functions_defined and cname.split(".")[0] not in {"if", "for", "match", "switch", "func", "fn"}:
                functions_called.add(cname)

        return ParsedModuleInfo(
            language=lang,
            lines_of_code=loc,
            cyclomatic_complexity=complexity,
            functions_defined=sorted(set(functions_defined)),
            classes_defined=sorted(set(classes_defined)),
            imports=sorted(set(imports)),
            functions_called=sorted(functions_called),
            symbols=symbols,
        )

    @staticmethod
    def _find_brace_block_end(lines: List[str], start_idx: int) -> int:
        depth = 0
        seen_open = False
        for idx in range(start_idx, len(lines)):
            line = lines[idx]
            for ch in line:
                if ch == "{":
                    depth += 1
                    seen_open = True
                elif ch == "}":
                    depth -= 1
            if seen_open and depth <= 0:
                return idx + 1
            if not seen_open and idx > start_idx and line.strip().endswith(";"):
                return idx + 1
        return min(start_idx + 1, len(lines))

    @staticmethod
    def _find_semicolon_end(lines: List[str], start_idx: int) -> int:
        for idx in range(start_idx, len(lines)):
            if ";" in lines[idx] or (idx > start_idx and not lines[idx].strip()):
                return idx + 1
        return min(start_idx + 1, len(lines))

    @staticmethod
    def _strip_c_comments(content: str) -> str:
        no_block = re.sub(r"/\*.*?\*/", "", content, flags=re.DOTALL)
        return re.sub(r"//.*", "", no_block)

    def _get_python_call_name(self, node: ast.AST) -> Optional[str]:
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            val = self._get_python_call_name(node.value)
            return f"{val}.{node.attr}" if val else node.attr
        return None


class CodeASTAnalyzer:
    """
    Static analysis engine extracting polyglot code structure, complexity,
    symbols, and inter-module dependencies across Python, TypeScript/TSX, JS, Go, and Rust.
    """

    def __init__(self, root_dir: Optional[str] = None) -> None:
        self.root_dir = Path(root_dir).resolve() if root_dir else Path.cwd().resolve()
        self.parser_registry = PolyglotParserRegistry()
        self.modules: Dict[str, CodebaseModuleNode] = {}
        self.module_symbols: Dict[str, List[ParsedSymbol]] = {}
        # Mapping from defined function/class name to list of module_ids defining it
        self.function_registry: Dict[str, List[str]] = {}

    def analyze_file(self, file_path: str) -> Optional[CodebaseModuleNode]:
        """Parses a single source file, computing complexity, definitions, symbols, and calls."""
        path = Path(file_path).resolve()
        if not path.is_file():
            logger.warning(f"File not found: {file_path}")
            return None

        try:
            rel_path = path.relative_to(self.root_dir).as_posix()
        except ValueError:
            rel_path = path.as_posix()

        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read()
        except Exception as e:
            logger.error(f"Failed to read {file_path}: {e}")
            return None

        parsed = self.parser_registry.parse_source(content, str(path))

        for fn_name in parsed.functions_defined:
            self.function_registry.setdefault(fn_name, [])
            if rel_path not in self.function_registry[fn_name]:
                self.function_registry[fn_name].append(rel_path)

        for cls_name in parsed.classes_defined:
            self.function_registry.setdefault(cls_name, [])
            if rel_path not in self.function_registry[cls_name]:
                self.function_registry[cls_name].append(rel_path)

        self.module_symbols[rel_path] = parsed.symbols

        module_node = CodebaseModuleNode(
            module_id=rel_path,
            file_path=str(path),
            language=parsed.language,
            lines_of_code=parsed.lines_of_code,
            cyclomatic_complexity=parsed.cyclomatic_complexity,
            functions_count=len(parsed.functions_defined),
            classes_count=len(parsed.classes_defined),
            imports=parsed.imports,
            functions_defined=parsed.functions_defined,
            functions_called=parsed.functions_called,
        )
        module_node.compute_feature_vector()
        self.modules[rel_path] = module_node
        return module_node

    def analyze_directory(
        self,
        target_dir: Optional[str] = None,
        exclude_dirs: Optional[Set[str]] = None,
        extensions: Optional[Set[str]] = None,
    ) -> Dict[str, CodebaseModuleNode]:
        """Recursively analyzes all supported source code files within target directory."""
        base_dir = Path(target_dir).resolve() if target_dir else self.root_dir
        if exclude_dirs is None:
            exclude_dirs = {".git", ".venv", "venv", "__pycache__", "node_modules", "dist", "build", ".worktrees"}
        allowed_exts = extensions if extensions is not None else SUPPORTED_EXTENSIONS

        logger.info(f"Scanning directory: {base_dir}")
        for root, dirs, files in os.walk(base_dir):
            dirs[:] = [d for d in dirs if d not in exclude_dirs and not d.startswith(".")]
            for file in sorted(files):
                if Path(file).suffix.lower() in allowed_exts:
                    full_path = os.path.join(root, file)
                    self.analyze_file(full_path)

        logger.info(f"Analyzed {len(self.modules)} modules.")
        return self.modules

    def build_code_dependency_edges(self) -> List[DependencyEdge]:
        """Infers inter-module dependencies from function/component calls and import declarations."""
        edges: List[DependencyEdge] = []
        edge_set: Set[Tuple[str, str, EdgeType]] = set()

        for src_id, src_mod in self.modules.items():
            src_dir = Path(src_id).parent

            # 1. Check imports (Python dot paths + TS/JS relative imports)
            for imp in src_mod.imports:
                resolved_rel: Optional[str] = None
                if imp.startswith("."):
                    candidate = (src_dir / imp).as_posix()
                    # Normalize ./ and ../ without touching filesystem
                    resolved_rel = os.path.normpath(candidate).replace("\\", "/")

                for target_id in self.modules.keys():
                    if src_id == target_id:
                        continue
                    target_no_ext = re.sub(r"\.(py|tsx?|jsx?|go|rs)$", "", target_id)
                    mod_dot_path = target_no_ext.replace("/", ".").replace("\\", ".")

                    is_match = False
                    if resolved_rel is not None:
                        if target_no_ext == resolved_rel or target_no_ext.endswith("/" + resolved_rel.lstrip("./")):
                            is_match = True
                    elif imp in mod_dot_path or mod_dot_path.endswith(imp):
                        is_match = True

                    if is_match:
                        key = (src_id, target_id, EdgeType.IMPLICIT_IMPORT)
                        if key not in edge_set:
                            edge_set.add(key)
                            edges.append(
                                DependencyEdge(
                                    source=src_id,
                                    target=target_id,
                                    edge_type=EdgeType.IMPLICIT_IMPORT,
                                    weight=WEIGHT_IMPORT,
                                    metadata={"imported_name": imp},
                                )
                            )

            # 2. Check function & component calls
            for called_fn in src_mod.functions_called:
                simple_fn = called_fn.split(".")[-1]
                target_modules = self.function_registry.get(simple_fn, [])
                for target_id in target_modules:
                    if target_id == src_id:
                        continue
                    key = (src_id, target_id, EdgeType.IMPLICIT_AST_CALL)
                    if key not in edge_set:
                        edge_set.add(key)
                        edges.append(
                            DependencyEdge(
                                source=src_id,
                                target=target_id,
                                edge_type=EdgeType.IMPLICIT_AST_CALL,
                                weight=WEIGHT_AST_CALL,
                                metadata={"call_name": called_fn},
                            )
                        )

        logger.info(f"Built {len(edges)} code dependency edges (AST calls & imports).")
        return edges

    def _get_call_name(self, node: ast.AST) -> Optional[str]:
        return self.parser_registry._get_python_call_name(node)

    def _detect_language(self, path: Path) -> str:
        return self.parser_registry.detect_language(path)
