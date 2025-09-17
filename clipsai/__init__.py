"""Lazy exports for the :mod:`clipsai` package."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "AudioFile",
    "AudioVideoFile",
    "Character",
    "ClipFinder",
    "Clip",
    "Crops",
    "MediaEditor",
    "Segment",
    "Sentence",
    "Transcriber",
    "Transcription",
    "VideoFile",
    "Word",
    "resize",
]

_LAZY_IMPORTS = {
    "AudioFile": ("clipsai.media.audio_file", "AudioFile"),
    "AudioVideoFile": ("clipsai.media.audiovideo_file", "AudioVideoFile"),
    "Character": (
        "clipsai.transcribe.transcription_element",
        "Character",
    ),
    "ClipFinder": ("clipsai.clip.clipfinder", "ClipFinder"),
    "Clip": ("clipsai.clip.clip", "Clip"),
    "Crops": ("clipsai.resize.crops", "Crops"),
    "MediaEditor": ("clipsai.media.editor", "MediaEditor"),
    "Segment": ("clipsai.resize.segment", "Segment"),
    "Sentence": (
        "clipsai.transcribe.transcription_element",
        "Sentence",
    ),
    "Transcriber": ("clipsai.transcribe.transcriber", "Transcriber"),
    "Transcription": ("clipsai.transcribe.transcription", "Transcription"),
    "VideoFile": ("clipsai.media.video_file", "VideoFile"),
    "Word": ("clipsai.transcribe.transcription_element", "Word"),
    "resize": ("clipsai.resize.resize", "resize"),
}


def __getattr__(name: str) -> Any:
    try:
        module_path, attribute = _LAZY_IMPORTS[name]
    except KeyError as exc:  # pragma: no cover - runtime attribute error path
        raise AttributeError(f"module 'clipsai' has no attribute {name!r}") from exc

    module = import_module(module_path)
    value = getattr(module, attribute)
    globals()[name] = value
    return value
