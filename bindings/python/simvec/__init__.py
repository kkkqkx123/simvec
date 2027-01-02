"""Python binding for the simvec local vector engine."""

from .engine import Engine
from .errors import (
    AlreadyExistsError,
    CapacityExceededError,
    CorruptDataError,
    FilterError,
    GenericError,
    InternalError,
    InvalidConfigError,
    InvalidDimensionError,
    IoError,
    MisuseError,
    NoMemoryError,
    NonFiniteError,
    NotFoundError,
    SimvecError,
)

__all__ = [
    "Engine",
    "SimvecError",
    "GenericError",
    "InternalError",
    "NoMemoryError",
    "IoError",
    "CorruptDataError",
    "NotFoundError",
    "AlreadyExistsError",
    "InvalidConfigError",
    "InvalidDimensionError",
    "MisuseError",
    "NonFiniteError",
    "CapacityExceededError",
    "FilterError",
]
