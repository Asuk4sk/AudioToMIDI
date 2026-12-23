"""Unit tests for Stage 4 MIDI assembly, Tempo Map writing, quantization, and Type-1 export."""

from __future__ import annotations

from pathlib import Path

import mido
import pretty_midi
import pytest

from core.types import TempoContext
from stages.assembler import export_midis, quantize_instrument


def _make_sample_instruments() -> dict[str, pretty_midi.Instrument]:
    # At 120 BPM: beat = 0.5s, 1/8 = 0.25s, 1/16 = 0.125s.
    # 0.137s is 12ms late from the 0.125s 1/16 grid line.
    vocals = pretty_midi.Instrument(program=52, is_drum=False, name="vocals")
    vocals.notes.append(pretty_midi.Note(velocity=95, pitch=67, start=0.137, end=0.637))
    vocals.notes.append(pretty_midi.Note(velocity=90, pitch=69, start=1.015, end=1.490))

    bass = pretty_midi.Instrument(program=33, is_drum=False, name="bass")
    bass.notes.append(pretty_midi.Note(velocity=100, pitch=40, start=0.137, end=0.512))

    drums = pretty_midi.Instrument(program=0, is_drum=True, name="drums")
    drums.notes.append(pretty_midi.Note(velocity=110, pitch=36, start=0.137, end=0.237))
    drums.notes.append(pretty_midi.Note(velocity=105, pitch=38, start=0.511, end=0.611))
    drums.notes.append(pretty_midi.Note(velocity=85, pitch=42, start=0.260, end=0.340))

    return {"vocals": vocals, "bass": bass, "drums": drums}


def test_export_single_track_and_type1_merged_midi(tmp_path: Path) -> None:
    tempo_ctx = TempoContext(
        bpm=128.0,
        beats=[0.0, 0.46875, 0.9375, 1.40625],
        downbeats=[0.0],
        time_signature=(4, 4),
    )
    instruments = _make_sample_instruments()
    out_dir = tmp_path / "output" / "demo_song"

    result = export_midis(instruments, tempo_ctx, out_dir, quantize_mode="none")

    assert set(result.single_track_paths.keys()) == {"vocals", "bass", "drums"}
    assert result.merged_path == out_dir / "merged_all.mid"
    assert result.merged_path.is_file() and result.merged_path.stat().st_size > 0

    # Verify Type-1 Standard MIDI File structure via mido
    merged_mido = mido.MidiFile(str(result.merged_path))
    assert merged_mido.type == 1
    # Track 0 = conductor/meta track, Tracks 1..3 = vocals, bass, drums
    assert len(merged_mido.tracks) == 4

    # Verify GM Channel 10 (0-indexed channel 9) is used for drums
    drum_channels = {
        msg.channel
        for msg in merged_mido.tracks[3]
        if msg.type in ("note_on", "note_off")
    }
    assert drum_channels == {9}

    # Verify PrettyMIDI round-trip content & shared Tempo Map
    merged_pm = pretty_midi.PrettyMIDI(str(result.merged_path))
    assert len(merged_pm.instruments) == 3
    assert [inst.name for inst in merged_pm.instruments] == ["vocals", "bass", "drums"]
    assert merged_pm.instruments[2].is_drum is True
    assert sorted(n.pitch for n in merged_pm.instruments[2].notes) == [36, 38, 42]

    _, tempi = merged_pm.get_tempo_changes()
    assert tempi[0] == pytest.approx(128.0, abs=0.05)
    assert len(merged_pm.time_signature_changes) >= 1
    assert merged_pm.time_signature_changes[0].numerator == 4
    assert merged_pm.time_signature_changes[0].denominator == 4

    # Verify each single-track MIDI matches the shared Tempo Map
    for stem_name, path in result.single_track_paths.items():
        assert path == out_dir / f"{stem_name}.mid"
        assert path.is_file() and path.stat().st_size > 0
        single_pm = pretty_midi.PrettyMIDI(str(path))
        assert len(single_pm.instruments) == 1
        assert single_pm.instruments[0].name == stem_name
        _, single_tempi = single_pm.get_tempo_changes()
        assert single_tempi[0] == pytest.approx(128.0, abs=0.05)


def test_quantize_auto_applies_differential_rules_without_mutating_inputs() -> None:
    tempo_ctx = TempoContext(bpm=120.0, beats=[0.0, 0.5, 1.0, 1.5])
    instruments = _make_sample_instruments()

    orig_vocals_start = instruments["vocals"].notes[0].start
    orig_bass_start = instruments["bass"].notes[0].start
    orig_drums_start = instruments["drums"].notes[0].start

    q_vocals = quantize_instrument(instruments["vocals"], "vocals", tempo_ctx, "auto")
    q_bass = quantize_instrument(instruments["bass"], "bass", tempo_ctx, "auto")
    q_drums = quantize_instrument(instruments["drums"], "drums", tempo_ctx, "auto")

    # Vocals preserve original micro-timing
    assert q_vocals.notes[0].start == pytest.approx(0.137, abs=1e-6)
    # Drums snap strictly to 1/16 grid (0.125s)
    assert q_drums.notes[0].start == pytest.approx(0.125, abs=1e-6)
    # Bass snaps lightly (strength 0.5) halfway from 0.137 toward 0.125 => 0.131
    assert q_bass.notes[0].start == pytest.approx(0.131, abs=1e-6)

    # Original Instrument objects remain untouched
    assert instruments["vocals"].notes[0].start == orig_vocals_start
    assert instruments["bass"].notes[0].start == orig_bass_start
    assert instruments["drums"].notes[0].start == orig_drums_start


def test_quantize_explicit_grids_keep_vocals_untouched() -> None:
    tempo_ctx = TempoContext(bpm=120.0)  # 1/8 = 0.25s, 1/16 = 0.125s
    instruments = _make_sample_instruments()

    q_vocals_16 = quantize_instrument(instruments["vocals"], "vocals", tempo_ctx, "1/16")
    q_bass_16 = quantize_instrument(instruments["bass"], "bass", tempo_ctx, "1/16")
    q_drums_8 = quantize_instrument(instruments["drums"], "drums", tempo_ctx, "1/8")

    assert q_vocals_16.notes[0].start == pytest.approx(0.137, abs=1e-6)
    assert q_bass_16.notes[0].start == pytest.approx(0.125, abs=1e-6)
    # 0.260s snaps to 0.250s on 1/8 grid
    hihat_note = next(n for n in q_drums_8.notes if n.pitch == 42)
    assert hihat_note.start == pytest.approx(0.250, abs=1e-6)
