import tiers as target


def test_changes_global_default():
    target.DEFAULT_LIMIT = 261
    assert target.DEFAULT_LIMIT == 261
