"""Custom exceptions for AksharaScan."""


class AksharaScanError(Exception):
    """Base exception for all AksharaScan errors."""


class GPUNotAvailableError(AksharaScanError):
    """Raised when a GPU backend is explicitly requested but CUDA is unavailable."""


class UnsupportedModeError(AksharaScanError):
    """Raised when an unknown segmentation mode or script profile is requested."""


class InvalidUTF8Error(AksharaScanError):
    """Raised when strict UTF-8 decoding encounters malformed byte sequences."""

