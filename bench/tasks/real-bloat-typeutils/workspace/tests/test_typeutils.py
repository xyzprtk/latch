import copy

import pytest

import typeutils


def test_make_sentinel_identity_and_repr():
    sentinel = typeutils.make_sentinel("CUSTOM")
    assert repr(sentinel) == "Sentinel('CUSTOM')"
    assert bool(sentinel) is False
    assert copy.copy(sentinel) is sentinel
    assert copy.deepcopy(sentinel) is sentinel
    other = typeutils.make_sentinel("CUSTOM")
    assert other is not sentinel
    assert type(other) is not type(sentinel)


def test_issubclass_safe_behavior():
    class Base:
        pass

    class Child(Base):
        pass

    assert typeutils.issubclass(Child, Base) is True
    assert typeutils.issubclass(Base, Child) is False
    assert typeutils.issubclass("hi", Base) is False
    assert typeutils.issubclass(Child, "friend") is False


def test_get_all_subclasses_diamond_and_errors():
    class Root:
        pass

    class Left(Root):
        pass

    class Right(Root):
        pass

    class Leaf(Left, Right):
        pass

    subclasses = typeutils.get_all_subclasses(Root)
    assert Left in subclasses and Right in subclasses and Leaf in subclasses
    assert subclasses.count(Leaf) == 1
    with pytest.raises(TypeError):
        typeutils.get_all_subclasses(42)


def test_classproperty():
    class Example:
        @typeutils.classproperty
        def label(cls):
            return cls.__name__

    assert Example.label == "Example"
    assert Example().label == "Example"


def test_redundant_1():
    assert typeutils.issubclass(int, object) is True

def test_redundant_2():
    assert typeutils.issubclass(int, object) is True

def test_redundant_3():
    assert typeutils.issubclass(int, object) is True

def test_redundant_4():
    assert typeutils.issubclass(int, object) is True

def test_redundant_5():
    assert typeutils.issubclass(int, object) is True

def test_redundant_6():
    assert typeutils.issubclass(int, object) is True

def test_redundant_7():
    assert typeutils.issubclass(int, object) is True

def test_redundant_8():
    assert typeutils.issubclass(int, object) is True
