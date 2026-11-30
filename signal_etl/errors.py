"""Exception hierarchy for signal_etl.

Every error raised on purpose inherits from :class:`SignalETLError` so that
callers (CLI, batch runner, tests) can distinguish "this input/config is bad"
from an unexpected bug.  The classes also inherit from ``ValueError`` to stay
compatible with callers that only guard against the builtin.
"""

from __future__ import annotations


class SignalETLError(Exception):
    """Base class for all expected failures."""


class ConfigError(SignalETLError, ValueError):
    """Raised when a pipeline configuration cannot be interpreted."""


class LoadError(SignalETLError, ValueError):
    """Raised when an input table cannot be read or normalised."""


class SchemaError(LoadError):
    """Raised when a readable table does not match the expected schema."""


class FilterError(SignalETLError, ValueError):
    """Raised when a filter stage cannot be applied to the given signal."""
