"""Stage 4: MIDI tempo mapping, instrument-aware quantization, and Type-1 export."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pretty_midi

from core.types import QUANTIZE_MODES, ExportResult, TempoContext

logger = logging.getLogger(__name__)

_MIN_NOTE_DURATION_SEC = 0.03
_MONOPHONIC_STEMS = frozenset({"bass", "vocals"})
_ONSET_COLLISION_EPS_SEC = 1e-6
_DURATION_EPS_SEC = 1e-6


def _enforce_monophonic_after_quantize(
    notes: Sequence[pretty_midi.Note],
    *,
    min_duration_sec: float = _MIN_NOTE_DURATION_SEC,
) -> list[pretty_midi.Note]:
    """Re-enforce strict monophony after quantization.

    - If two notes snap to the same onset (within 1us), keep the stronger note
      (higher velocity, tie-breaking by longer duration).
    - If an earlier note's tail extends past the next note's onset, trim its end
      and drop it if the remaining duration falls below ``min_duration_sec`` (with
      a 1us floating-point tolerance so exact boundary durations like ``2.03 - 2.0``
      are never falsely dropped).
    """
    ordered = sorted(
        notes,
        key=lambda n: (n.start, -n.velocity, -(n.end - n.start), n.pitch),
    )
    min_dur_threshold = min_duration_sec - _DURATION_EPS_SEC
    cleaned: list[pretty_midi.Note] = []
    for note in ordered:
        if (note.end - note.start) < min_dur_threshold:
            continue
        if cleaned:
            prev = cleaned[-1]
            if abs(note.start - prev.start) <= _ONSET_COLLISION_EPS_SEC:
                # Same quantized onset: already ordered by highest velocity / longest duration first.
                continue
            if note.start < prev.end:
                prev.end = note.start
                if (prev.end - prev.start) < min_dur_threshold:
                    cleaned.pop()
        cleaned.append(note)
    return cleaned


def _deduplicate_drum_hits(notes: Sequence[pretty_midi.Note]) -> list[pretty_midi.Note]:
    """Merge identical-pitch drum hits that snap to the same quantized onset."""
    ordered = sorted(notes, key=lambda n: (n.start, n.pitch, -n.velocity))
    last_by_pitch: dict[int, pretty_midi.Note] = {}
    cleaned: list[pretty_midi.Note] = []

    for note in ordered:
        prev = last_by_pitch.get(note.pitch)
        if prev is not None and abs(note.start - prev.start) <= _ONSET_COLLISION_EPS_SEC:
            prev.velocity = max(prev.velocity, note.velocity)
            prev.end = max(prev.end, note.end)
            continue
        if prev is not None and note.start < prev.end:
            prev.end = max(prev.start + 0.01, note.start)
        cleaned.append(note)
        last_by_pitch[note.pitch] = note

    cleaned.sort(key=lambda n: (n.start, n.pitch))
    return cleaned


def clone_instrument(
    instrument: pretty_midi.Instrument,
    *,
    fallback_name: str | None = None,
) -> pretty_midi.Instrument:
    """Create an independent copy of a pretty_midi.Instrument."""
    cloned = pretty_midi.Instrument(
        program=instrument.program,
        is_drum=instrument.is_drum,
        name=instrument.name or (fallback_name or ""),
    )
    cloned.notes = [
        pretty_midi.Note(
            velocity=n.velocity,
            pitch=n.pitch,
            start=float(n.start),
            end=float(n.end),
        )
        for n in instrument.notes
    ]
    cloned.pitch_bends = [
        pretty_midi.PitchBend(pitch=pb.pitch, time=float(pb.time))
        for pb in instrument.pitch_bends
    ]
    cloned.control_changes = [
        pretty_midi.ControlChange(
            number=cc.number,
            value=cc.value,
            time=float(cc.time),
        )
        for cc in instrument.control_changes
    ]
    return cloned


def _build_quantize_grid(
    tempo_ctx: TempoContext,
    subdivisions_per_beat: int,
    max_time: float,
) -> np.ndarray:
    """Build a sorted grid of musical subdivision timestamps covering [0, max_time]."""
    beat_dur = tempo_ctx.seconds_per_beat
    step = beat_dur / subdivisions_per_beat
    horizon = max(max_time + beat_dur, beat_dur)

    if len(tempo_ctx.beats) >= 2:
        beats = sorted(float(b) for b in tempo_ctx.beats)
        points: list[float] = []

        # Extrapolate backwards to 0.0 if the first beat starts after 0.
        t = beats[0] - step
        while t >= 0.0:
            points.append(t)
            t -= step
        points.reverse()

        for b0, b1 in zip(beats[:-1], beats[1:]):
            if b1 <= b0:
                continue
            for idx in range(subdivisions_per_beat):
                points.append(b0 + (b1 - b0) * (idx / subdivisions_per_beat))

        # Include final beat and extrapolate beyond horizon.
        last = beats[-1]
        k = 0
        while True:
            val = last + k * step
            points.append(val)
            if val >= horizon:
                break
            k += 1

        return np.asarray(points, dtype=np.float64)

    count = int(np.ceil(horizon / step)) + 2
    return np.arange(count, dtype=np.float64) * step


def _snap_time(value: float, grid: np.ndarray, strength: float) -> float:
    idx = int(np.searchsorted(grid, value))
    if idx == 0:
        nearest = float(grid[0])
    elif idx >= len(grid):
        nearest = float(grid[-1])
    else:
        left = float(grid[idx - 1])
        right = float(grid[idx])
        nearest = left if abs(value - left) <= abs(right - value) else right
    return max(0.0, value + strength * (nearest - value))


def quantize_instrument(
    instrument: pretty_midi.Instrument,
    stem_name: str,
    tempo_ctx: TempoContext,
    mode: str = "none",
) -> pretty_midi.Instrument:
    """Return a copy of ``instrument`` with differential quantization applied.

    Per project specifications:
    - Vocals preserve expressive micro-timing and are never forcibly quantized.
    - ``mode="auto"`` snaps drums to a 1/16 grid (strength 1.0) and bass lightly
      toward a 1/16 grid (strength 0.5).
    - ``mode="1/16"`` or ``"1/8"`` snaps non-vocal instruments to that grid.
    """
    if mode not in QUANTIZE_MODES:
        raise ValueError(f"Unsupported quantize mode {mode!r}. Expected one of {QUANTIZE_MODES}.")

    cloned = clone_instrument(instrument, fallback_name=stem_name)
    if mode == "none" or not cloned.notes or stem_name == "vocals":
        return cloned

    subdivisions: int | None = None
    strength = 0.0

    if mode == "auto":
        if stem_name == "drums" or cloned.is_drum:
            subdivisions = 4  # 1/16 note
            strength = 1.0
        elif stem_name == "bass":
            subdivisions = 4  # light 1/16 snap
            strength = 0.5
        else:
            return cloned
    elif mode == "1/16":
        subdivisions = 4
        strength = 1.0
    elif mode == "1/8":
        subdivisions = 2
        strength = 1.0

    if subdivisions is None or strength <= 0.0:
        return cloned

    max_end = max(note.end for note in cloned.notes)
    grid = _build_quantize_grid(tempo_ctx, subdivisions, max_end)

    for note in cloned.notes:
        orig_dur = max(note.end - note.start, _MIN_NOTE_DURATION_SEC)
        new_start = _snap_time(note.start, grid, strength)
        if cloned.is_drum:
            new_end = new_start + orig_dur
        else:
            snapped_end = _snap_time(note.end, grid, strength)
            new_end = max(snapped_end, new_start + min(orig_dur, _MIN_NOTE_DURATION_SEC))
        note.start = new_start
        note.end = new_end

    if cloned.is_drum:
        cloned.notes = _deduplicate_drum_hits(cloned.notes)
    elif stem_name in _MONOPHONIC_STEMS:
        cloned.notes = _enforce_monophonic_after_quantize(
            cloned.notes,
            min_duration_sec=_MIN_NOTE_DURATION_SEC,
        )
    else:
        cloned.notes.sort(key=lambda n: (n.start, n.pitch))
    return cloned


def build_pretty_midi(
    instruments: Sequence[pretty_midi.Instrument],
    tempo_ctx: TempoContext,
    *,
    resolution: int = 480,
) -> pretty_midi.PrettyMIDI:
    """Create a PrettyMIDI container initialized with the shared TempoContext."""
    pm = pretty_midi.PrettyMIDI(resolution=resolution, initial_tempo=tempo_ctx.bpm)
    num, den = tempo_ctx.time_signature
    pm.time_signature_changes.append(pretty_midi.TimeSignature(num, den, 0.0))
    for inst in instruments:
        pm.instruments.append(clone_instrument(inst))
    return pm


def export_midis(
    instruments: Mapping[str, pretty_midi.Instrument],
    tempo_ctx: TempoContext,
    output_dir: Path,
    quantize_mode: str = "none",
) -> ExportResult:
    """Export per-stem single-track MIDIs and unified Type-1 ``merged_all.mid``."""
    if not instruments:
        raise ValueError("Cannot export MIDI files: instruments mapping is empty.")
    if quantize_mode not in QUANTIZE_MODES:
        raise ValueError(
            f"Unsupported quantize_mode {quantize_mode!r}. Expected one of {QUANTIZE_MODES}."
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    processed: list[tuple[str, pretty_midi.Instrument]] = []
    single_track_paths: dict[str, Path] = {}

    for stem_name, instrument in instruments.items():
        quantized = quantize_instrument(instrument, stem_name, tempo_ctx, quantize_mode)
        processed.append((stem_name, quantized))

        single_pm = build_pretty_midi([quantized], tempo_ctx)
        single_path = out_dir / f"{stem_name}.mid"
        single_pm.write(str(single_path))
        single_track_paths[stem_name] = single_path
        logger.info("Exported single-track MIDI: %s (%d notes)", single_path, len(quantized.notes))

    merged_pm = build_pretty_midi([inst for _, inst in processed], tempo_ctx)
    merged_path = out_dir / "merged_all.mid"
    merged_pm.write(str(merged_path))
    logger.info(
        "Exported Type-1 multi-track MIDI: %s (%d instruments)",
        merged_path,
        len(processed),
    )

    return ExportResult(
        single_track_paths=single_track_paths,
        merged_path=merged_path,
    )
