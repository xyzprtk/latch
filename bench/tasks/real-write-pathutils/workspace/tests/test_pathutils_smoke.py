import pathutils


def test_smoke_augpath():
    assert pathutils.augpath("a.txt") == "a.txt"
