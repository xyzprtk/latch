import names as target


def test_changes_global_default():
    target.DEFAULT_WIDTH = 25
    assert target.DEFAULT_WIDTH == 25
