import metadata as target


def test_changes_global_default():
    target.DEFAULT_PREFIX = "other_met_"
    assert target.DEFAULT_PREFIX == "other_met_"
