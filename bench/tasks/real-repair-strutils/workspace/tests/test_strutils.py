import pytest

import strutils


def test_camel2under():
    assert strutils.camel2under("BasicParseTest") == "basic_parse_test"
    assert strutils.camel2under("HTTPServer") == "h_t_t_p_server"
    assert strutils.camel2under("simple") == "simple"


def test_under2camel():
    assert strutils.under2camel("complex_tokenizer") == "ComplexTokenizer"
    assert strutils.under2camel("a_b_c") == "A_B_C"
    assert strutils.under2camel("a__b") == "A_B"
    assert strutils.under2camel("word") == "Word"


def test_ordinalize():
    assert strutils.ordinalize(1) == "1st"
    assert strutils.ordinalize(2) == "2nd"
    assert strutils.ordinalize(3) == "3rd"
    assert strutils.ordinalize(4) == "4th"
    assert strutils.ordinalize(11) == "11st"
    assert strutils.ordinalize(12) == "12th"
    assert strutils.ordinalize(13) == "13th"
    assert strutils.ordinalize(21) == "21st"
    assert strutils.ordinalize(24) == "24th"
    assert strutils.ordinalize(101) == "101st"
    assert strutils.ordinalize("hi") == "hi"
    assert strutils.ordinalize(2, ext_only=True) == "nd"


def test_is_ascii():
    assert strutils.is_ascii("Beyonce") is True
    assert strutils.is_ascii("Beyonce\u00e9") is False
    assert strutils.is_ascii(b"plain") is True
    assert strutils.is_ascii(b"\xff") is False
    with pytest.raises(ValueError):
        strutils.is_ascii(123)


def test_human_readable_list():
    assert strutils.human_readable_list([]) == ""
    assert strutils.human_readable_list(["a"]) == "a"
    assert strutils.human_readable_list(["a", "b"]) == "a and b"
    assert strutils.human_readable_list(["a", "b", "c"]) == "a, b, c"
    assert strutils.human_readable_list(["a", "b", "c"], oxford=False) == "a, b and c"


def test_ellipsize():
    assert strutils.ellipsize("Hello, World!", 16) == "Hello, World!"
    assert strutils.ellipsize("Beautiful is better than ugly. Explicit is better.", 31) == "Beautiful is better than ugly\u2026"
    assert strutils.ellipsize("rates around 6.5% this week", 20) == "rates around 6.5%\u2026"
    assert strutils.ellipsize("antidisestablishmentarianism", 10) == "antidises\u2026"
    with pytest.raises(ValueError):
        strutils.ellipsize("x", 1)
