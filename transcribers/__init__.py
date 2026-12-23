"""Stem-specific MIDI transcription plugins (Vocals GAME, Drums ADTOF, Bass FCPE)."""

from __future__ import annotations

from core.router import PipelineRouter
from transcribers.bass import BassTranscriber
from transcribers.drums_adtof import DrumsAdtofTranscriber
from transcribers.vocals_game import VocalsGameTranscriber


def register_default_transcribers(router: PipelineRouter) -> PipelineRouter:
    """Register the three default Milestone 3 stem transcriber plugins."""
    router.register(VocalsGameTranscriber(), overwrite=True)
    router.register(DrumsAdtofTranscriber(), overwrite=True)
    router.register(BassTranscriber(), overwrite=True)
    return router


__all__ = [
    "BassTranscriber",
    "DrumsAdtofTranscriber",
    "VocalsGameTranscriber",
    "register_default_transcribers",
]
