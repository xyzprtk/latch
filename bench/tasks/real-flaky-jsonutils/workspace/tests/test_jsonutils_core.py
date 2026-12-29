import io
import json

import pytest

import jsonutils


def test_reverse_iter_lines_text_and_bytes():
    assert list(jsonutils.reverse_iter_lines(io.StringIO("a\nb\nc\n"), blocksize=2)) == [
        "", "c", "b", "a"
    ]
    assert list(jsonutils.reverse_iter_lines(io.BytesIO(b"a\nb\nc\n"), blocksize=2)) == [
        b"", b"c", b"b", b"a"
    ]
    assert list(jsonutils.reverse_iter_lines(io.StringIO("a\nb\nc"), blocksize=2)) == [
        "c", "b", "a"
    ]


def test_jsonl_iterator_forward_reverse_and_ignore_errors():
    text = '{"a": 1}\n\nbad\n{"b": 2}\n'
    assert list(jsonutils.JSONLIterator(io.StringIO(text), ignore_errors=True)) == [
        {"a": 1}, {"b": 2}
    ]
    with pytest.raises(json.JSONDecodeError):
        list(jsonutils.JSONLIterator(io.StringIO(text)))
    assert list(jsonutils.JSONLIterator(io.StringIO(text), ignore_errors=True, reverse=True)) == [
        {"b": 2}, {"a": 1}
    ]
    assert list(jsonutils.JSONLIterator(io.StringIO(text), ignore_errors=True, rel_seek=0.5)) == [
        {"b": 2}
    ]
    assert list(jsonutils.JSONLIterator(io.StringIO(text), ignore_errors=True, rel_seek=-0.5)) == [
        {"b": 2}
    ]
    with pytest.raises(ValueError):
        jsonutils.JSONLIterator(io.StringIO(text), rel_seek=2.0)
