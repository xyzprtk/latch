import pytest

import metadata as target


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
    tags = {"met_a", "met_b", "other", "changed"}
    assert target.filter_tags(tags) == {"met_a", "met_b"}
    assert target.filter_tags(tags, "met_a") == {"met_a"}
    assert target.filter_tags(tags, "") == tags
