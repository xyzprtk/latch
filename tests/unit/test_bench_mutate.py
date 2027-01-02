import ast
import subprocess
from pathlib import Path

from latch_bench.mutate import generate_candidates, generate_mutants, make_patch


def _sources(source: str) -> set[str]:
    return {candidate.source for candidate in generate_candidates(source)}


def test_boundary_and_comparison_operators() -> None:
    source = (
        "def f(a, b):\n"
        "    return a > b, a >= b, a < b, a <= b, "
        "a == b, a != b, a is b, a is not b, a in b, a not in b\n"
    )
    mutants = _sources(source)
    expected = [
        "a >= b",
        "a > b",
        "a <= b",
        "a < b",
        "a != b",
        "a == b",
        "a is not b",
        "a is b",
        "a not in b",
        "a in b",
    ]
    for snippet in expected:
        assert any(snippet in mutant for mutant in mutants), snippet


def test_arithmetic_logic_constant_and_statement_operators() -> None:
    arithmetic_cases = [
        ("return a + b\n", "return a - b"),
        ("return a - b\n", "return a + b"),
        ("return a * b\n", "return a // b"),
        ("return a // b\n", "return a * b"),
        ("return a / b\n", "return a * b"),
        ("return a % b\n", "return a * b"),
    ]
    for body, expected in arithmetic_cases:
        source = f"def f(a, b):\n    {body}"
        assert any(expected in mutant for mutant in _sources(source))

    source = (
        "def f(a, b):\n"
        "    if a and b:\n"
        "        return a + 5\n"
        "    raise ValueError('bad')\n"
    )
    candidates = generate_candidates(source)
    sources = {candidate.source for candidate in candidates}
    assert any("a or b" in mutant for mutant in sources)
    assert any("if not (a and b):" in mutant for mutant in sources)
    assert any("return a + 6" in mutant for mutant in sources)
    assert any("return None" in mutant for mutant in sources)
    assert any("    pass\n" in mutant for mutant in sources)
    operators = {candidate.operator for candidate in candidates}
    assert {
        "arithmetic",
        "logic",
        "constant",
        "negate_condition",
        "return_none",
        "remove_raise",
    } <= operators


def test_reverse_logic_while_and_negative_constant() -> None:
    source = (
        "def f(a, b):\n"
        "    while a or b:\n"
        "        a = -5\n"
        "    return None\n"
    )
    sources = _sources(source)
    assert any("a and b" in mutant for mutant in sources)
    assert any("while not (a or b):" in mutant for mutant in sources)
    assert any("a = -4" in mutant for mutant in sources)
    assert not any(
        candidate.operator == "return_none"
        for candidate in generate_candidates(source)
    )


def test_boolean_constant_and_existing_none_return_are_skipped() -> None:
    source = "def f():\n    return True\n"
    candidates = generate_candidates(source)
    assert any(candidate.operator == "return_none" for candidate in candidates)
    assert not any(candidate.operator == "constant" for candidate in candidates)


def test_docstrings_annotations_and_decorators_are_untouched() -> None:
    source = (
        "from typing import Literal\n\n"
        "def dec(value):\n"
        "    return value\n\n"
        "@dec(3 + 4)\n"
        "def f(x: Literal[1 + 2] = 5) -> Literal[7 + 8]:\n"
        '    """Docstring with 9 + 10 and 11 * 12."""\n'
        "    if x > 0:\n"
        "        return x\n"
        "    return 0\n"
    )
    candidates = generate_candidates(source)
    assert candidates
    for candidate in candidates:
        assert "@dec(3 + 4)" in candidate.source
        assert "Literal[1 + 2]" in candidate.source
        assert "Literal[7 + 8]" in candidate.source
        assert '"""Docstring with 9 + 10 and 11 * 12."""' in candidate.source


def test_non_ascii_source_offsets_are_handled() -> None:
    source = (
        'def greet(name="café"):\n'
        '    """Dire bonjour à tous."""\n'
        '    if name == "café":\n'
        '        return "résumé" + name\n'
        "    return name\n"
    )
    candidates = generate_candidates(source)
    assert candidates
    assert any('!= "café"' in candidate.source for candidate in candidates)
    for candidate in candidates:
        ast.parse(candidate.source)
        assert candidate.source != source
        assert "café" in candidate.source or "à" in candidate.source


def test_generation_is_repeatable_and_mutants_parse() -> None:
    source = (
        "def f(a):\n"
        "    if a > 2:\n"
        "        return a + 1\n"
        "    raise ValueError('x')\n"
    )
    first = generate_candidates(source)
    second = generate_candidates(source)
    assert first == second
    assert len(first) == len({candidate.source for candidate in first})
    for candidate in first:
        ast.parse(candidate.source)
        assert candidate.source != source
    assert len(generate_mutants(source, limit=3)) == 3


def test_selection_spreads_across_functions_and_operators() -> None:
    source = (
        "def first(a):\n"
        "    if a > 1:\n"
        "        return a + 2\n"
        "    raise ValueError('a')\n\n"
        "def second(a):\n"
        "    if a > 3:\n"
        "        return a + 4\n"
        "    raise ValueError('b')\n"
    )
    selected = generate_candidates(source)
    first_two = selected[:2]
    assert {candidate.function for candidate in first_two} == {"first", "second"}
    per_function = {candidate.function: candidate for candidate in first_two}
    for function in ("first", "second"):
        same_function = [
            candidate
            for candidate in selected
            if candidate.function == function
        ]
        assert same_function[0].operator != same_function[1].operator
    assert per_function["first"].function == "first"


def test_every_mutant_patch_applies_with_git(tmp_path: Path) -> None:
    source = (
        "def f(a):\n"
        "    if a > 2:\n"
        "        return a + 1\n"
        "    raise ValueError('x')\n"
    )
    relative = "pkg/mod.py"
    target = tmp_path / relative
    target.parent.mkdir(parents=True)
    target.write_text(source, encoding="utf-8")
    for index, candidate in enumerate(generate_candidates(source)):
        target.write_text(source, encoding="utf-8")
        patch_path = tmp_path / f"mutant_{index}.patch"
        patch_path.write_text(
            make_patch(source, candidate.source, relative), encoding="utf-8"
        )
        result = subprocess.run(
            ["git", "apply", "--whitespace=nowarn", str(patch_path)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stderr
        assert target.read_text(encoding="utf-8") == candidate.source


def test_patch_without_final_newline_applies_with_git(tmp_path: Path) -> None:
    source = "def f():\n    return 1"
    candidate = next(
        item
        for item in generate_candidates(source)
        if item.operator == "constant"
    )
    target = tmp_path / "mod.py"
    target.write_text(source, encoding="utf-8")
    patch_path = tmp_path / "mutant.patch"
    patch_path.write_text(
        make_patch(source, candidate.source, "mod.py"), encoding="utf-8"
    )
    result = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", str(patch_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert target.read_text(encoding="utf-8") == candidate.source
