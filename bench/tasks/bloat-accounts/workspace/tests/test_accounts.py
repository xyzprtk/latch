import pytest

from accounts import InsufficientFunds, apply_interest, deposit, withdraw


def test_deposit():
    assert deposit(10, 5) == 15
    assert deposit(0, 1) == 1
    with pytest.raises(ValueError):
        deposit(10, 0)
    with pytest.raises(ValueError):
        deposit(10, -1)


def test_withdraw():
    assert withdraw(10, 4) == 6
    assert withdraw(10, 10) == 0
    with pytest.raises(ValueError):
        withdraw(10, 0)
    with pytest.raises(InsufficientFunds):
        withdraw(10, 11)


def test_apply_interest():
    assert apply_interest(1000, 0) == 1010
    assert apply_interest(1000.05, 0.015) == 1025.05
    assert apply_interest(1500, 0.05) == 1590
    assert apply_interest(100, 0.1) == 110
    assert apply_interest(99.99, 0.05) == 104.99
    with pytest.raises(ValueError):
        apply_interest(100, -0.1)

def test_redundant_deposit_one():
    assert deposit(20, 5) == 25


def test_redundant_deposit_two():
    assert deposit(1, 2) == 3


def test_redundant_withdraw_one():
    assert withdraw(20, 5) == 15


def test_redundant_withdraw_two():
    assert withdraw(100, 50) == 50


def test_redundant_interest_one():
    assert apply_interest(500, 0.1) == 550


def test_redundant_interest_two():
    assert apply_interest(2000, 0.02) == 2060


def test_redundant_interest_three():
    assert apply_interest(100, 0) == 100


def test_redundant_withdraw_three():
    assert withdraw(5, 1) == 4
