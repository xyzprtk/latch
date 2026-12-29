import pytest

import tags as target


def test_parse_pair_valid_and_errors():
    assert target.parse_pair("a=b") == ("a", "b")
    assert target.parse_pair(" k = v=w ") == ("k", "v=w")
    for text in ["noequals", "=value", "key=", "   =   "]:
        with pytest.raises(ValueError):
            target.parse_pair(text)


def test_parse_tags_normalizes_and_skips_empty():
    assert target.parse_tags(" A, b, ,C ") == {"a", "b", "c"}
    assert target.parse_tags("") == set()


def test_merge_tags_sorts_union():
    assert target.merge_tags({"b"}, {"a", "b", "c"}) == ["a", "b", "c"]
    assert target.merge_tags(set(), set()) == []


def test_format_tags_sorts_and_uppercases():
    assert target.format_tags({"B", "a", "c"}) == "a,B,c"
    assert target.format_tags({"b", "a"}, upper=True) == "A,B"
    assert target.format_tags(set()) == ""


def test_filter_tags_prefix_and_empty_prefix():
    tags = {"tag_a", "tag_b", "other", "changed"}
    assert target.filter_tags(tags) == {"tag_a", "tag_b"}
    assert target.filter_tags(tags, "tag_a") == {"tag_a"}
    assert target.filter_tags(tags, "") == tags


def test_redundant_case_1():
    assert target.parse_tags("a,b") == {"a", "b"}

def test_redundant_case_2():
    assert target.parse_tags("a,b") == {"a", "b"}

def test_redundant_case_3():
    assert target.parse_tags("a,b") == {"a", "b"}

def test_redundant_case_4():
    assert target.parse_tags("a,b") == {"a", "b"}

def test_redundant_case_5():
    assert target.parse_tags("a,b") == {"a", "b"}

def test_redundant_case_6():
    assert target.parse_tags("a,b") == {"a", "b"}

def test_redundant_case_7():
    assert target.parse_tags("a,b") == {"a", "b"}

def test_redundant_case_8():
    assert target.parse_tags("a,b") == {"a", "b"}
