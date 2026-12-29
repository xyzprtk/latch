from grade import average, is_passing, letter_grade


def test_weak_grade():
    assert letter_grade(95) == "A"
    assert average([80, 90]) == 85
    assert is_passing(75) is True
