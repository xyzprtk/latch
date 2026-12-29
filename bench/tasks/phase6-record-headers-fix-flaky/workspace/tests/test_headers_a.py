import headers as target


def test_changes_global_default():
    target.DEFAULT_PREFIX = "other_hea_"
    assert target.DEFAULT_PREFIX == "other_hea_"
