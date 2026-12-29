import timeutils


def test_mutates_parse_unit_map():
    timeutils._PARSE_TD_KW_MAP["d"] = "hours"
    assert timeutils._PARSE_TD_KW_MAP["d"] == "hours"
