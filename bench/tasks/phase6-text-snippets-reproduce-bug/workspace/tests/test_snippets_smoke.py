import snippets as target


def test_smoke_normalize_and_tokenize():
    assert target.normalize("a  b") == "a b"
    assert target.tokenize("a, b") == ["a", "b"]
