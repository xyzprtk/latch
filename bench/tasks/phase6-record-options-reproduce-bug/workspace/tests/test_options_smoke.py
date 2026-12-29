import options as target


def test_smoke_parse_pair_and_merge():
    assert target.parse_pair("a=b") == ("a", "b")
    assert target.merge_tags({"b"}, {"a"}) == ["a", "b"]
