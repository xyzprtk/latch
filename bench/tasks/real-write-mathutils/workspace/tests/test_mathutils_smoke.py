import mathutils


def test_smoke_clamp():
    assert mathutils.clamp(2, 0, 5) == 2
