from pricing import clamp_discount


def test_smoke():
    assert clamp_discount(10) == 10
