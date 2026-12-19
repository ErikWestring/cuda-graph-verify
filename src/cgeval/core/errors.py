"""The error tree. A red stage is a verdict; an exception means grading could not happen."""

__all__ = [
    "AsyncWriterError",
    "BackendError",
    "CaptureError",
    "CgevalError",
    "ClockLockError",
    "ConfigError",
    "CrossArithmeticError",
    "DataContractError",
    "DegenerateSeriesError",
    "DuplicateBackendError",
    "EnvProbeError",
    "ExcerptError",
    "HostSyncError",
    "MarginInputError",
    "ModelContractError",
    "NonFiniteSeriesError",
    "NsysError",
    "PairingError",
    "RepeatError",
    "ResultsSchemaError",
    "SeedPlanError",
    "SpecError",
    "TrainingContractError",
    "UnknownBackendError",
    "UsageError",
]


class CgevalError(Exception):
    """Root of every error this package raises."""


class UsageError(CgevalError):
    """The input is wrong; the CLI exits with code 2 and writes no results."""


class DuplicateBackendError(UsageError):
    """A backend name is registered twice."""


class UnknownBackendError(UsageError):
    """A backend name is not in the registry."""


class ConfigError(UsageError):
    """A config file is missing, malformed or contradicts itself."""


class SpecError(CgevalError, ValueError):
    """A run spec violates one of its invariants."""


class SeedPlanError(CgevalError, ValueError):
    """A seed plan is empty, duplicated or out of range."""


class DataContractError(CgevalError, ValueError):
    """A generated dataset failed the source's shape, dtype or label checks."""


class CrossArithmeticError(CgevalError):
    """A bitwise comparison was requested across different arithmetic keys."""


class PairingError(CgevalError):
    """Two runs cannot be paired (different seeds, steps or spec digests)."""


class DegenerateSeriesError(CgevalError):
    """A paired series has no variance or too few points to test."""


class NonFiniteSeriesError(CgevalError):
    """A metric is NaN or inf: that lane diverged and never grades equivalent."""


class MarginInputError(CgevalError):
    """A margin was asked for on non-finite operands."""


class BackendError(CgevalError):
    """A backend failed; the eval train records a FAIL for that lane."""


class TrainingContractError(BackendError):
    """A training step broke its contract (non-finite loss); raised by the verbatim eager step."""


class CaptureError(BackendError):
    """CUDA graph capture or replay failed."""


class AsyncWriterError(BackendError):
    """The asynchronous offload writer failed."""


class HostSyncError(BackendError):
    """A host synchronisation happened inside a window that must have none."""


class EnvProbeError(CgevalError):
    """The environment could not be probed."""


class ClockLockError(CgevalError):
    """GPU clocks could not be locked; timing on unknown clocks is not allowed."""


class RepeatError(CgevalError):
    """A benchmark repeat subprocess failed."""


class NsysError(CgevalError):
    """An nsys profile failed or its output was invalid."""


class ResultsSchemaError(CgevalError):
    """A results file does not match the versioned schema."""


class ModelContractError(CgevalError):
    """A freshly built model has non-finite weights or an out-of-range parameter count."""


class ExcerptError(CgevalError):
    """A verbatim source excerpt is missing, malformed or differs from the pinned source."""
