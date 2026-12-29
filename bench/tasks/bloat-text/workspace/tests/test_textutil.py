import pytest

from textutil import count_words, normalize_space, truncate


def test_normalize_space():
    assert normalize_space("  a   b\tc ") == "a b c"
    assert normalize_space("") == ""


def test_truncate_limits():
    assert truncate("abcdef", 6) == "abcdef"
    assert truncate("abcdef", 10) == "abcdef"
    assert truncate("abcd", 3) == "abc"
    assert truncate("abcdef", 5) == "ab..."
    assert truncate("abc", 0) == ""
    with pytest.raises(ValueError):
        truncate("abc", -1)


def test_count_words():
    assert count_words("a b c") == 3
    assert count_words("a,b c") == 2
    assert count_words("") == 0

def test_redundant_space_one():
    assert normalize_space("a b") == "a b"


def test_redundant_space_two():
    assert normalize_space(" a ") == "a"


def test_redundant_truncate_one():
    assert truncate("hello", 5) == "hello"


def test_redundant_truncate_two():
    assert truncate("hello world", 8) == "hello..."


def test_redundant_truncate_three():
    assert truncate("hello", 2) == "he"


def test_redundant_count_one():
    assert count_words("one two") == 2


def test_redundant_count_two():
    assert count_words("one two three") == 3


def test_redundant_count_three():
    assert count_words("   ") == 0
