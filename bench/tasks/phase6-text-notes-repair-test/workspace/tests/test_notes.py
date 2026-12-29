import pytest

import notes as target


def test_normalize_collapses_whitespace():
    assert target.normalize("  a   b \n c\t") == "a b c"
    assert target.normalize("") == ""


def test_truncate_short_long_and_small_widths():
    assert target.truncate("hello") == "hello"
    assert target.truncate("a b c d", 3) == "a b"
    assert target.truncate("abcdefghij", 7) == "abc...j"
    assert target.truncate("abcdefghijklmno", 9) == "abc...mno"
    assert target.truncate("abcdef", 6) == "abcdef"
    assert target.truncate("abcdef") == ("abcdef" if 20 >= 6 else target.truncate("abcdef", 20))
    with pytest.raises(ValueError):
        target.truncate("hello", 0)


def test_tokenize_custom_separator_and_empty_parts():
    assert target.tokenize("a, b, ,c") == ["a", "b", "c", ""]
    assert target.tokenize("a ; b ;c", ";") == ["a", "b", "c"]
    assert target.tokenize("") == []
    with pytest.raises(ValueError):
        target.tokenize("a", "")


def test_slugify_strips_punctuation_and_lowercases():
    assert target.slugify(" Hello, World! ") == "hello_world"
    assert target.slugify("A---B") == "a-b"
    assert target.slugify("!!!") == ""


def test_word_count_counts_duplicates():
    assert target.word_count("a, b, a") == {"tokens": 3, "unique": 3}
    assert target.word_count("") == {"tokens": 0, "unique": 0}
