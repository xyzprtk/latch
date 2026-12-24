from parser import join_flags, parse_flags, parse_pair


def test_weak_parser():
    assert parse_pair("a=b") == ("a", "b")
    assert parse_flags("a, b") == {"a", "b"}
    assert join_flags({"b", "a"}) == "A,B"
