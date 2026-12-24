import pytest

from cart import discount, shipping, subtotal


def test_subtotal_handles_values_zero_and_negative():
    assert subtotal([10, 5.5]) == 15.5
    assert subtotal([0]) == 0
    assert subtotal([]) == 0
    with pytest.raises(ValueError):
        subtotal([-1])


def test_discount_values_boundaries_and_rounding():
    assert discount(100, 10) == 90
    assert discount(19.99, 10) == 17.99
    assert discount(50, 0) == 50
    assert discount(50, 100) == 0
    with pytest.raises(ValueError):
        discount(10, -1)
    with pytest.raises(ValueError):
        discount(10, 101)


def test_shipping_thresholds():
    assert shipping(49.99) == 10
    assert shipping(50) == 5
    assert shipping(99.99) == 5
    assert shipping(100) == 0

def test_redundant_subtotal_one():
    assert subtotal([2, 3]) == 5


def test_redundant_subtotal_two():
    assert subtotal([1, 2, 3]) == 6


def test_redundant_discount_one():
    assert discount(100, 20) == 80


def test_redundant_discount_two():
    assert discount(200, 50) == 100


def test_redundant_discount_three():
    assert discount(75, 25) == 56.25


def test_redundant_shipping_one():
    assert shipping(10) == 10


def test_redundant_shipping_two():
    assert shipping(60) == 5


def test_redundant_shipping_three():
    assert shipping(120) == 0
