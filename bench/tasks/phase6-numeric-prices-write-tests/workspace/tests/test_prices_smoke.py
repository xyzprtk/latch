import prices as target


def test_smoke_parse_and_clamp():
    assert target.parse_int("5") == 5
    assert target.clamp_amount(1) == 1
