import pytest

import formatutils


def test_construct_format_field_str():
    assert formatutils.construct_format_field_str("name", ".2f", "r") == "{name:r.2f}"
    assert formatutils.construct_format_field_str("x", "", None) == "{x}"
    assert formatutils.construct_format_field_str(None, "x", "y") == ""


def test_split_format_str():
    assert formatutils.split_format_str("hello {name} {0:d}") == [
        ("hello ", "{name}"),
        (" ", "{0}"),
    ]
    assert formatutils.split_format_str("plain") == [("plain", None)]


def test_infer_positional_format_args():
    assert (
        formatutils.infer_positional_format_args("{} and {:d} and {{x}} and {name}")
        == "{0} and {0:d} and {{x}} and {name}"
    )
    assert formatutils.infer_positional_format_args("{!r} {:.2f}") == "{0!r} {1:.2f}"


def test_get_format_args():
    assert formatutils.get_format_args("{noun} is {1:d} years old{punct}") == (
        [(1, int)],
        [("noun", str), ("punct", str)],
    )
    assert formatutils.get_format_args("{a:0.2f} {b}") == ([], [("a", str), ("b", str)])
    assert formatutils.get_format_args("{x} {x}") == ([], [("x", str)])
    with pytest.raises(ValueError):
        formatutils.get_format_args("{}")
    with pytest.raises(ValueError):
        formatutils.get_format_args("{0.real}")
