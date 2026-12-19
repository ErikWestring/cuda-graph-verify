import pytest

from cgeval.core import errors
from cgeval.core.arithmetic import ArithmeticKey, Device, Impl, MatmulPrecision


@pytest.mark.parametrize("name", errors.__all__)
def test_every_error_descends_from_the_root(name: str) -> None:
    assert issubclass(getattr(errors, name), errors.CgevalError)


def test_usage_errors_are_usage_errors() -> None:
    assert issubclass(errors.ConfigError, errors.UsageError)
    assert issubclass(errors.UnknownBackendError, errors.UsageError)


def test_spec_errors_are_value_errors() -> None:
    assert issubclass(errors.SpecError, ValueError)


def test_keys_compare_by_value_and_hash() -> None:
    a = ArithmeticKey(Impl.ORACLE, Device.CPU, MatmulPrecision.FP32)
    b = ArithmeticKey(Impl.ORACLE, Device.CPU, MatmulPrecision.FP32)
    c = ArithmeticKey(Impl.ORACLE, Device.CPU, MatmulPrecision.TF32)
    assert a == b and hash(a) == hash(b)
    assert a != c
    assert len({a, b, c}) == 2


def test_impl_has_six_members() -> None:
    assert len(Impl) == 6
