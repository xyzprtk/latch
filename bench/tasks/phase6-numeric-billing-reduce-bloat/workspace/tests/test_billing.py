import pytest

import billing as target


def test_parse_int_valid_values():
    assert target.parse_int("250") == 250
    assert target.parse_int(" 250 ") == 250
    assert target.parse_int("0") == 0
    assert target.parse_int("-250") == -250


def test_parse_int_rejects_invalid_text():
    for text in ["", "   ", "12.5", "+50", "--3", "12a"]:
        with pytest.raises(ValueError):
            target.parse_int(text)


def test_apply_rate_default_and_boundaries():
    assert target.apply_rate(200) == 170
    assert target.apply_rate(200, 0) == 200
    assert target.apply_rate(200, 100) == 0
    assert target.apply_rate(200, 20) == 160
    with pytest.raises(ValueError):
        target.apply_rate(200, -1)
    with pytest.raises(ValueError):
        target.apply_rate(200, 101)


def test_clamp_amount_bounds_and_custom_limit():
    assert target.clamp_amount(400) == 400
    assert target.clamp_amount(450) == 400
    assert target.clamp_amount(-450) == -400
    assert target.clamp_amount(10, 5) == 5
    assert target.clamp_amount(10, 20) == 10
    with pytest.raises(ValueError):
        target.clamp_amount(10, -1)


def test_categorize_boundaries():
    assert target.categorize(-1) == "negative"
    assert target.categorize(0) == "zero"
    assert target.categorize(1) == "small"
    assert target.categorize(399) == "small"
    assert target.categorize(400) == "large"


def test_summarize_mixed_and_empty():
    assert target.summarize([10, -5, 0, 20]) == {"total": 25, "negatives": 1, "count": 4}
    assert target.summarize([]) == {"total": 0, "negatives": 0, "count": 0}


def test_redundant_case_1():
    assert target.parse_int("1") == 1

def test_redundant_case_2():
    assert target.parse_int("1") == 1

def test_redundant_case_3():
    assert target.parse_int("1") == 1

def test_redundant_case_4():
    assert target.parse_int("1") == 1

def test_redundant_case_5():
    assert target.parse_int("1") == 1

def test_redundant_case_6():
    assert target.parse_int("1") == 1

def test_redundant_case_7():
    assert target.parse_int("1") == 1

def test_redundant_case_8():
    assert target.parse_int("1") == 1
