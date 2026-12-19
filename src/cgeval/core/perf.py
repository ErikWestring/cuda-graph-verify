"""GPU clock readings taken around timed runs, and the port that takes them."""

from enum import Enum
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

__all__ = ["ClockProbe", "ClockSample", "ThrottleReason"]


class ThrottleReason(Enum):
    """Why the GPU ran below its clocks, in NVML's vocabulary."""

    SW_POWER_CAP = "sw_power_cap"
    HW_SLOWDOWN = "hw_slowdown"
    SW_THERMAL = "sw_thermal_slowdown"
    HW_THERMAL = "hw_thermal_slowdown"
    HW_POWER_BRAKE = "hw_power_brake"


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ClockSample(_Frozen):
    """GPU clocks, temperature, power and throttle reasons sampled around one repeat."""

    sm_mhz: int = Field(gt=0)
    mem_mhz: int = Field(gt=0)
    temp_c: float = Field(gt=0, lt=150)
    power_w: float = Field(ge=0)
    reasons: frozenset[ThrottleReason]


class ClockProbe(Protocol):
    """Reads the GPU's clocks, temperature, power and throttle reasons right now."""

    def sample(self) -> ClockSample:
        """One reading."""
        ...
