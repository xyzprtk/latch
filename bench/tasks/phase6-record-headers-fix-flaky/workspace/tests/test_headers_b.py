import headers as target


def test_default_still_original():
    assert target.DEFAULT_PREFIX == "hea_"
