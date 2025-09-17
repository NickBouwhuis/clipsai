"""Utility helpers for importing optional third-party dependencies."""

from __future__ import annotations

from importlib import import_module
from types import ModuleType

_TORCH_INSTALL_MESSAGE = (
    "PyTorch is required for this functionality. "
    "Install it by following the instructions in the project's README or by "
    "running `pip install torch` inside your virtual environment."
)

_SENTENCE_TRANSFORMERS_MESSAGE = (
    "The `sentence-transformers` package is required for computing text embeddings. "
    "Install it by running `pip install sentence-transformers`."
)

_WHISPERX_INSTALL_MESSAGE = (
    "The `whisperx` package is required to transcribe audio. "
    "Install it by following the setup instructions in the README."
)

_PYANNOTE_AUDIO_INSTALL_MESSAGE = (
    "The `pyannote.audio` package is required for speaker diarization. "
    "Install it by following the setup instructions in the README."
)

_MAGIC_INSTALL_MESSAGE = (
    "The `python-magic` package is required to detect MIME types. "
    "Install it by following the README instructions."
)

_NUMPY_INSTALL_MESSAGE = (
    "NumPy is required for this functionality. Install it by running `pip install numpy`."
)


class MissingDependencyError(ImportError):
    """Raised when an optional dependency required for a feature is missing."""


def require_module(module_name: str, error_message: str) -> ModuleType:
    """Import ``module_name`` or raise a descriptive :class:`ImportError`."""
    try:
        return import_module(module_name)
    except ModuleNotFoundError as exc:  # pragma: no cover - import error path
        raise MissingDependencyError(error_message) from exc


def require_torch() -> ModuleType:
    """Return the :mod:`torch` module, raising a helpful error if it is missing."""
    return require_module("torch", _TORCH_INSTALL_MESSAGE)


def require_torch_functional() -> ModuleType:
    """Return :mod:`torch.nn.functional`, raising if :mod:`torch` is unavailable."""
    return require_module("torch.nn.functional", _TORCH_INSTALL_MESSAGE)


def require_sentence_transformers() -> ModuleType:
    """Return the :mod:`sentence_transformers` package."""
    return require_module("sentence_transformers", _SENTENCE_TRANSFORMERS_MESSAGE)


def require_whisperx() -> ModuleType:
    """Return the :mod:`whisperx` package."""
    return require_module("whisperx", _WHISPERX_INSTALL_MESSAGE)


def require_pyannote_audio() -> ModuleType:
    """Return the :mod:`pyannote.audio` package."""
    return require_module("pyannote.audio", _PYANNOTE_AUDIO_INSTALL_MESSAGE)


def require_magic() -> ModuleType:
    """Return the :mod:`magic` package used for MIME type detection."""
    return require_module("magic", _MAGIC_INSTALL_MESSAGE)


def require_numpy() -> ModuleType:
    """Return the :mod:`numpy` package."""
    return require_module("numpy", _NUMPY_INSTALL_MESSAGE)
