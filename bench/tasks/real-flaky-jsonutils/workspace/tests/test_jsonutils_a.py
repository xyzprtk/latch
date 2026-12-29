import jsonutils


def test_mutates_json_loads():
    jsonutils.json.loads = lambda text: {"mutated": True}
    assert jsonutils.json.loads("x") == {"mutated": True}
