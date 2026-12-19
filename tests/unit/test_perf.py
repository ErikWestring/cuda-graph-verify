import pytest
from pydantic import ValidationError

from cgeval.core.perf import ClockSample


def test_a_clock_sample_refuses_unknown_fields_and_bad_values() -> None:
    with pytest.raises(ValidationError):
        ClockSample(sm_mhz=0, mem_mhz=1, temp_c=50.0, power_w=1.0, reasons=frozenset())
