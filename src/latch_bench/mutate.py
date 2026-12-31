import ast
import difflib
import re
from dataclasses import dataclass

BOUNDARY_OPS = {
    ast.Lt: ("<", "<="),
    ast.LtE: ("<=", "<"),
    ast.Gt: (">", ">="),
    ast.GtE: (">=", ">"),
}
COMPARISON_OPS = {
    ast.Eq: ("==", "!="),
    ast.NotEq: ("!=", "=="),
}
ARITHMETIC_OPS = {
    ast.Add: ("+", "-"),
    ast.Sub: ("-", "+"),
    ast.Mult: ("*", "//"),
    ast.FloorDiv: ("//", "*"),
    ast.Div: ("/", "*"),
    ast.Mod: ("%", "*"),
}


@dataclass(frozen=True)
class Mutant:
    operator: str
    function: str
    line: int
    source: str


def _byte_offset(line_starts: list[int], lineno: int, column: int) -> int:
    return line_starts[lineno - 1] + column


def _node_span(lines: list[int], node: ast.AST) -> tuple[int, int] | None:
    lineno = getattr(node, "lineno", None)
    col = getattr(node, "col_offset", None)
    end_lineno = getattr(node, "end_lineno", None)
    end_col = getattr(node, "end_col_offset", None)
    if (
        lineno is None
        or col is None
        or end_lineno is None
        or end_col is None
    ):
        return None
    return (
        _byte_offset(lines, lineno, col),
        _byte_offset(lines, end_lineno, end_col),
    )


def _docstring_nodes(tree: ast.Module) -> set[int]:
    skipped: set[int] = set()

    def add(node: ast.AST | None) -> None:
        if node is None:
            return
        for item in ast.walk(node):
            skipped.add(id(item))

    def add_body_docstring(body: list[ast.stmt]) -> None:
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            add(body[0])

    add_body_docstring(tree.body)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add(node.returns)
            for decorator in node.decorator_list:
                add(decorator)
            args = node.args
            all_args = [
                *args.posonlyargs,
                *args.args,
                *args.kwonlyargs,
            ]
            if args.vararg is not None:
                all_args.append(args.vararg)
            if args.kwarg is not None:
                all_args.append(args.kwarg)
            for arg in all_args:
                add(arg.annotation)
            for type_param in getattr(node, "type_params", []):
                add(type_param)
            add_body_docstring(node.body)
        elif isinstance(node, ast.ClassDef):
            for decorator in node.decorator_list:
                add(decorator)
            for type_param in getattr(node, "type_params", []):
                add(type_param)
            add_body_docstring(node.body)
        elif isinstance(node, ast.AnnAssign):
            add(node.annotation)
        elif hasattr(ast, "TypeAlias") and isinstance(node, ast.TypeAlias):
            add(node)
    return skipped


class _CandidateVisitor(ast.NodeVisitor):
    def __init__(self, source: str) -> None:
        self.source = source
        self.source_bytes = source.encode("utf-8")
        self.lines = self.source_bytes.splitlines(keepends=True)
        self.line_starts: list[int] = [0]
        for line in self.lines:
            self.line_starts.append(self.line_starts[-1] + len(line))
        self.tree = ast.parse(source)
        self.skipped = _docstring_nodes(self.tree)
        self.scope: list[str] = []
        self.candidates: list[Mutant] = []
        self._seen_sources: set[str] = set()
        self._handled_constants: set[int] = set()

    def current_function(self) -> str:
        return ".".join(self.scope) if self.scope else "<module>"

    def visit(self, node: ast.AST) -> None:
        if id(node) in self.skipped:
            return
        super().visit(node)

    def _add(
        self,
        operator: str,
        start: int,
        end: int,
        replacement: str,
    ) -> None:
        if start < 0 or end < start or end > len(self.source_bytes):
            return
        raw = (
            self.source_bytes[:start]
            + replacement.encode("utf-8")
            + self.source_bytes[end:]
        )
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return
        if text == self.source or text in self._seen_sources:
            return
        try:
            ast.parse(text)
        except SyntaxError:
            return
        self._seen_sources.add(text)
        line = self.source_bytes[:start].count(b"\n") + 1
        self.candidates.append(
            Mutant(
                operator=operator,
                function=self.current_function(),
                line=line,
                source=text,
            )
        )

    def _add_operator_between(
        self,
        operator: str,
        left: ast.AST,
        right: ast.AST,
        old: str,
        new: str,
    ) -> None:
        left_span = _node_span(self.line_starts, left)
        right_span = _node_span(self.line_starts, right)
        if left_span is None or right_span is None:
            return
        start, end = left_span[1], right_span[0]
        if end <= start:
            return
        segment = self.source_bytes[start:end].decode("utf-8", errors="replace")
        if old.isalpha():
            if len(old.split()) > 1:
                pattern = r"\b" + r"\s+".join(map(re.escape, old.split())) + r"\b"
            else:
                pattern = r"\b" + re.escape(old) + r"\b"
            match = re.search(pattern, segment)
        else:
            match = re.search(re.escape(old), segment)
        if match is None:
            return
        offset = len(segment[: match.start()].encode("utf-8"))
        token_length = len(match.group(0).encode("utf-8"))
        self._add(operator, start + offset, start + offset + token_length, new)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    def visit_Compare(self, node: ast.Compare) -> None:
        operands = [node.left, *node.comparators]
        for index, op in enumerate(node.ops):
            left = operands[index]
            right = operands[index + 1]
            if type(op) in BOUNDARY_OPS:
                old, new = BOUNDARY_OPS[type(op)]
                self._add_operator_between("boundary", left, right, old, new)
            elif type(op) in COMPARISON_OPS:
                old, new = COMPARISON_OPS[type(op)]
                self._add_operator_between("comparison", left, right, old, new)
            elif isinstance(op, ast.Is):
                self._add_operator_between("comparison", left, right, "is", "is not")
            elif isinstance(op, ast.IsNot):
                self._add_operator_between("comparison", left, right, "is not", "is")
            elif isinstance(op, ast.In):
                self._add_operator_between("comparison", left, right, "in", "not in")
            elif isinstance(op, ast.NotIn):
                self._add_operator_between("comparison", left, right, "not in", "in")
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        op_type = type(node.op)
        if op_type in ARITHMETIC_OPS:
            old, new = ARITHMETIC_OPS[op_type]
            self._add_operator_between("arithmetic", node.left, node.right, old, new)
        self.generic_visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        old = "and" if isinstance(node.op, ast.And) else "or"
        new = "or" if isinstance(node.op, ast.And) else "and"
        for left, right in zip(node.values, node.values[1:], strict=False):
            self._add_operator_between("logic", left, right, old, new)
        self.generic_visit(node)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        if (
            isinstance(node.op, (ast.USub, ast.UAdd))
            and isinstance(node.operand, ast.Constant)
            and isinstance(node.operand.value, int)
            and not isinstance(node.operand.value, bool)
        ):
            value = -node.operand.value if isinstance(node.op, ast.USub) else node.operand.value
            span = _node_span(self.line_starts, node)
            if span is not None:
                self._handled_constants.add(id(node.operand))
                self._add("constant", span[0], span[1], str(value + 1))
            return
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if id(node) in self._handled_constants:
            return
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            span = _node_span(self.line_starts, node)
            if span is not None:
                self._add("constant", span[0], span[1], str(node.value + 1))

    def visit_If(self, node: ast.If) -> None:
        self._negate_condition(node.test)
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> None:
        self._negate_condition(node.test)
        self.generic_visit(node)

    def _negate_condition(self, test: ast.expr) -> None:
        span = _node_span(self.line_starts, test)
        if span is None:
            return
        original = self.source_bytes[span[0] : span[1]].decode("utf-8")
        self._add("negate_condition", span[0], span[1], f"not ({original})")

    def visit_Return(self, node: ast.Return) -> None:
        if node.value is not None and not (
            isinstance(node.value, ast.Constant) and node.value.value is None
        ):
            span = _node_span(self.line_starts, node.value)
            if span is not None:
                self._add("return_none", span[0], span[1], "None")
        self.generic_visit(node)

    def visit_Raise(self, node: ast.Raise) -> None:
        span = _node_span(self.line_starts, node)
        if span is not None:
            self._add("remove_raise", span[0], span[1], "pass")
        self.generic_visit(node)


def _interleave_by_operator(candidates: list[Mutant]) -> list[Mutant]:
    buckets: dict[str, list[Mutant]] = {}
    for candidate in candidates:
        buckets.setdefault(candidate.operator, []).append(candidate)
    queues = list(buckets.values())
    result: list[Mutant] = []
    index = 0
    while True:
        added = False
        for queue in queues:
            if index < len(queue):
                result.append(queue[index])
                added = True
        index += 1
        if not added:
            return result


def generate_candidates(source: str) -> list[Mutant]:
    visitor = _CandidateVisitor(source)
    visitor.visit(visitor.tree)
    by_function: dict[str, list[Mutant]] = {}
    for candidate in visitor.candidates:
        by_function.setdefault(candidate.function, []).append(candidate)
    function_queues = [
        _interleave_by_operator(items) for items in by_function.values()
    ]
    result: list[Mutant] = []
    index = 0
    while True:
        added = False
        for queue in function_queues:
            if index < len(queue):
                result.append(queue[index])
                added = True
        index += 1
        if not added:
            return result


def generate_mutants(source: str, *, limit: int = 40) -> list[Mutant]:
    return generate_candidates(source)[:limit]


def make_patch(original: str, modified: str, relative_path: str) -> str:
    diff = difflib.unified_diff(
        original.splitlines(keepends=True),
        modified.splitlines(keepends=True),
        fromfile=f"a/{relative_path}",
        tofile=f"b/{relative_path}",
        n=3,
    )
    lines: list[str] = []
    for line in diff:
        if line.endswith("\n"):
            lines.append(line)
        else:
            lines.append(line + "\n")
            lines.append("\\ No newline at end of file\n")
    return "".join(lines)
