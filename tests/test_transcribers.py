"""Milestone 3 local Mock unit tests for Vocals (GAME), Drums (ADTOF), and Bass (FCPE)."""

from __future__ import annotations

import json
import sys
import types
import zipfile
from pathlib import Path
from typing import Any

import mido
import numpy as np
import pretty_midi
import pytest

from core.router import PipelineRouter
from core.types import PipelineConfig, StemPaths, TempoContext
from main import create_default_router, run_pipeline
from transcribers._compat import torch_load_weights_only_false
from transcribers.bass import (
    BASS_F0_MAX_HZ,
    BASS_F0_MIN_HZ,
    BASS_MAX_MIDI_PITCH,
    BASS_MIN_MIDI_PITCH,
    BassTranscriber,
    midi_to_hz,
    segment_bass_f0_to_notes,
)
from transcribers.drums_adtof import (
    VALID_GM_DRUM_PITCHES,
    DrumsAdtofTranscriber,
    activations_to_gm_drum_instrument,
)
from transcribers.vocals_game import (
    MIN_VOCAL_NOTE_DURATION_SEC,
    REQUIRED_GAME_FILES,
    RawVocalNote,
    VocalsGameTranscriber,
    clean_vocal_notes,
    ensure_game_onnx_model,
    resolve_language_id,
    slice_waveform_for_game,
)


# ---------------------------------------------------------------------------
# 1. Vocals (openvpi/GAME ONNX) tests
# ---------------------------------------------------------------------------


def test_vocals_game_ensure_model_downloads_and_caches_in_drive(tmp_path: Path) -> None:
    game_dir = tmp_path / "AudioToMidi" / "models" / "game"
    download_calls: list[str] = []

    def fake_download(url: str, dst_zip: Path) -> None:
        download_calls.append(url)
        with zipfile.ZipFile(dst_zip, "w") as zf:
            zf.writestr(
                "GAME-1.0.3-large-onnx/config.json",
                json.dumps({"samplerate": 44100, "timestep": 0.01, "languages": {"ja": 2, "zh": 3}, "loop": True}),
            )
            for fname in REQUIRED_GAME_FILES:
                if fname != "config.json":
                    zf.writestr(f"GAME-1.0.3-large-onnx/{fname}", b"fake-onnx")

    # First call downloads & extracts into Drive models/game/
    model_path_1 = ensure_game_onnx_model(game_dir, variant="large", download_fn=fake_download)
    assert len(download_calls) == 1
    assert all((model_path_1 / name).is_file() for name in REQUIRED_GAME_FILES)

    # Second call reuses Drive cache with zero network downloads
    model_path_2 = ensure_game_onnx_model(game_dir, variant="large", download_fn=fake_download)
    assert model_path_2 == model_path_1
    assert len(download_calls) == 1


def test_vocals_clean_notes_prunes_short_fragments_and_enforces_monophony() -> None:
    raw = [
        RawVocalNote(start=0.10, end=0.13, pitch_semitone=64.0),  # 30ms -> dropped (<50ms)
        RawVocalNote(start=0.20, end=0.249, pitch_semitone=65.0),  # 49ms -> dropped (<50ms)
        RawVocalNote(start=0.50, end=1.00, pitch_semitone=67.2),  # overlaps next at 0.80 -> trimmed to 0.50..0.80
        RawVocalNote(start=0.80, end=1.10, pitch_semitone=69.4),  # valid 300ms
        RawVocalNote(start=1.50, end=1.60, pitch_semitone=71.0),  # overlapped at 1.53 -> trimmed to 30ms -> dropped!
        RawVocalNote(start=1.53, end=1.93, pitch_semitone=72.0),  # valid 400ms
        RawVocalNote(start=2.10, end=2.50, pitch_semitone=12.0),  # out-of-range low pitch -> dropped
    ]

    cleaned = clean_vocal_notes(raw)
    assert len(cleaned) == 3

    # Verify zero <50ms fragments, strict monophony, and preserved micro-timing
    for note in cleaned:
        assert note.end - note.start >= MIN_VOCAL_NOTE_DURATION_SEC
    for prev, cur in zip(cleaned[:-1], cleaned[1:]):
        assert prev.end <= cur.start

    assert [(n.pitch, round(n.start, 3), round(n.end, 3)) for n in cleaned] == [
        (67, 0.50, 0.80),
        (69, 0.80, 1.10),
        (72, 1.53, 1.93),
    ]


def test_vocals_language_resolution_and_waveform_slicing() -> None:
    lang_map = {"en": 1, "ja": 2, "zh": 3}
    assert resolve_language_id("ja", lang_map) == 2
    assert resolve_language_id("zh", lang_map) == 3
    assert resolve_language_id("yue", lang_map) == 3  # fallback to zh
    assert resolve_language_id("fr", lang_map) == 0

    sr = 16000
    t_sig = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    phrase = 0.5 * np.sin(2.0 * np.pi * 440.0 * t_sig).astype(np.float32)
    silence = np.zeros(int(0.8 * sr), dtype=np.float32)
    wave = np.concatenate([silence, phrase, silence, phrase])
    chunks = slice_waveform_for_game(wave, sr, max_chunk_sec=10.0)
    assert len(chunks) == 2
    assert chunks[0][0] > 0.5
    assert chunks[1][0] > 2.0


def test_vocals_game_transcriber_onnx_workflow_and_unload(tmp_path: Path) -> None:
    model_dir = tmp_path / "models" / "game" / "GAME-1.0.3-large-onnx"
    model_dir.mkdir(parents=True)
    (model_dir / "config.json").write_text(
        json.dumps({"samplerate": 16000, "timestep": 0.01, "languages": {"en": 1, "ja": 2, "zh": 3}, "loop": True}),
        encoding="utf-8",
    )
    for fname in REQUIRED_GAME_FILES:
        if fname != "config.json":
            (model_dir / fname).write_bytes(b"onnx")

    seg_calls: list[dict[str, Any]] = []

    class FakeInput:
        def __init__(self, name: str) -> None:
            self.name = name

    class FakeSession:
        def __init__(self, kind: str) -> None:
            self.kind = kind

        def get_inputs(self) -> list[FakeInput]:
            if self.kind == "segmenter":
                return [
                    FakeInput(n)
                    for n in ("x_seg", "language", "known_boundaries", "prev_boundaries", "t", "maskT", "threshold", "radius")
                ]
            return []

        def run(self, _out_names: Any, feeds: dict[str, Any]) -> list[np.ndarray]:
            if self.kind == "encoder":
                t_frames = 100
                return [
                    np.zeros((1, t_frames, 8), dtype=np.float32),
                    np.zeros((1, t_frames, 8), dtype=np.float32),
                    np.ones((1, t_frames), dtype=np.bool_),
                ]
            if self.kind == "dur2bd":
                mask_t = feeds["maskT"]
                bd = np.zeros_like(mask_t, dtype=np.bool_)
                bd[0, 0] = True
                return [bd]
            if self.kind == "segmenter":
                seg_calls.append({"lang": int(feeds["language"][0]), "t": float(feeds["t"][0])})
                return [feeds["prev_boundaries"]]
            if self.kind == "bd2dur":
                # 4 regions: rest (0.10s), short glitch (0.03s -> filtered!), note1 (0.40s), note2 (0.35s)
                durs = np.array([[0.10, 0.03, 0.40, 0.35]], dtype=np.float32)
                mask_n = np.array([[True, True, True, True]], dtype=np.bool_)
                return [durs, mask_n]
            if self.kind == "estimator":
                presence = np.array([[False, True, True, True]], dtype=np.bool_)
                scores = np.array([[0.0, 64.0, 64.1, 67.8]], dtype=np.float32)
                return [presence, scores]
            raise AssertionError(f"Unknown session kind {self.kind}")

    sr = 16000
    t_sig = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    fake_wave = 0.5 * np.sin(2.0 * np.pi * 330.0 * t_sig).astype(np.float32)

    transcriber = VocalsGameTranscriber(
        d3pm_nsteps=8,
        audio_loader=lambda path, target_sr: fake_wave,
        session_factory=lambda path, providers: FakeSession(path.stem),
        model_ensurer=lambda game_root, variant: model_dir,
    )

    cfg = PipelineConfig(
        input_path=tmp_path / "song.flac",
        drive_root=tmp_path / "AudioToMidi",
        lang="ja",
    )
    tempo_ctx = TempoContext(bpm=150.0)
    vocal_wav = tmp_path / "vocals.wav"
    vocal_wav.write_bytes(b"RIFF")

    prepared = transcriber.preprocess(vocal_wav, tempo_ctx, cfg)
    raw = transcriber.transcribe_gpu(prepared, tempo_ctx, cfg)
    transcriber.unload()
    inst = transcriber.postprocess(raw, tempo_ctx, cfg)

    # Verify D3PM loop ran 8 steps with Japanese lang ID = 2
    assert len(seg_calls) == 8
    assert all(c["lang"] == 2 for c in seg_calls)
    assert transcriber._sessions == {}

    # 30ms voiced glitch dropped, 2 clean notes survive (>=50ms)
    assert isinstance(inst, pretty_midi.Instrument)
    assert inst.is_drum is False
    assert inst.name == "vocals"
    assert len(inst.notes) == 2
    assert [n.pitch for n in inst.notes] == [64, 68]
    assert all(n.end - n.start >= MIN_VOCAL_NOTE_DURATION_SEC for n in inst.notes)


# ---------------------------------------------------------------------------
# 2. Drums (xavriley/ADTOF-pytorch) tests
# ---------------------------------------------------------------------------


def test_drums_adtof_gm_mapping_and_double_trigger_suppression() -> None:
    # 200 frames at 100 fps = 2.0 seconds; 5 ADTOF classes [35, 38, 47, 42, 49]
    acts = np.zeros((1, 200, 5), dtype=np.float32)
    acts[0, 10, 0] = 0.90  # Kick (raw 35 -> GM 36) strong hit at 0.10s
    acts[0, 50, 1] = 0.85  # Snare (38) at 0.50s
    acts[0, 51, 1] = 0.60  # 10ms double-trigger on snare -> must be merged/suppressed
    acts[0, 90, 1] = 0.35  # Softer ghost snare hit at 0.90s
    acts[0, 110, 2] = 0.80  # Tom (47) at 1.10s
    acts[0, 130, 3] = 0.75  # Closed Hi-Hat (42) at 1.30s
    acts[0, 160, 4] = 0.95  # Crash Cymbal (49) at 1.60s

    inst = activations_to_gm_drum_instrument(acts)

    assert isinstance(inst, pretty_midi.Instrument)
    assert inst.is_drum is True
    assert inst.name == "drums"

    pitches = {n.pitch for n in inst.notes}
    assert 35 not in pitches  # Kick remapped from 35 to standard GM 36
    assert pitches == {36, 38, 47, 42, 49}
    assert pitches.issubset(VALID_GM_DRUM_PITCHES)

    snare_notes = [n for n in inst.notes if n.pitch == 38]
    assert len(snare_notes) == 2
    # Strong snare hit at 0.50s has higher velocity than softer hit at 0.90s
    assert snare_notes[0].velocity > snare_notes[1].velocity


def test_drums_adtof_transcriber_lifecycle(tmp_path: Path) -> None:
    acts = np.zeros((1, 100, 5), dtype=np.float32)
    acts[0, 20, 0] = 0.85
    acts[0, 60, 1] = 0.80

    transcriber = DrumsAdtofTranscriber(
        feature_loader=lambda p: np.zeros((1, 100, 84), dtype=np.float32),
        activation_infer_fn=lambda feats, device, weights: acts,
    )
    cfg = PipelineConfig(input_path=tmp_path / "song.wav", drive_root=tmp_path / "AudioToMidi")
    tempo_ctx = TempoContext(bpm=150.0)
    drums_wav = tmp_path / "drums.wav"
    drums_wav.write_bytes(b"RIFF")

    prepared = transcriber.preprocess(drums_wav, tempo_ctx, cfg)
    raw = transcriber.transcribe_gpu(prepared, tempo_ctx, cfg)
    inst = transcriber.postprocess(raw, tempo_ctx, cfg)

    assert inst.is_drum is True
    assert [n.pitch for n in inst.notes] == [36, 38]


# ---------------------------------------------------------------------------
# 3. Bass (pure-PyTorch FCPE + onset slicing) tests
# ---------------------------------------------------------------------------


def test_bass_strict_30_to_400_hz_lock_glitch_rejection_and_onset_slicing() -> None:
    # 300 frames at 10ms = 3.0s
    n_frames = 300
    f0 = np.zeros(n_frames, dtype=np.float64)
    rms = np.full(n_frames, 0.3, dtype=np.float64)

    # 0.00–0.30s: sub-bass artifact 20 Hz (<30 Hz -> MUST be dropped)
    f0[0:30] = 20.0
    # 0.40–0.80s: E1 (41.20 Hz, MIDI 28) with a 1-frame octave jump glitch at frame 55
    f0[40:80] = 41.203
    f0[55] = 82.407
    # 0.90–1.50s: repeated A1 (55.0 Hz, MIDI 33) split by an onset at frame 120 (1.20s)
    f0[90:150] = 55.0
    # 1.60–1.90s: G4 (392.0 Hz, MIDI 67, <= 400 Hz -> valid!)
    f0[160:190] = 392.0
    # 2.00–2.30s: G#4 (415.30 Hz, MIDI 68, > 400 Hz -> MUST be dropped!)
    f0[200:230] = 415.305
    # 2.40–2.70s: vocal bleed 660 Hz (> 400 Hz -> MUST be dropped!)
    f0[240:270] = 660.0
    # 2.80–2.82s: 20ms fragment (< 50ms -> MUST be dropped!)
    f0[280:282] = 55.0

    notes = segment_bass_f0_to_notes(f0, rms, onset_frames={120})

    # Expect exactly 4 notes: E1 (28), A1 (33) #1, A1 (33) #2, G4 (67)
    assert [n.pitch for n in notes] == [28, 33, 33, 67]

    # Strict 30–400 Hz & monophonic checks
    for note in notes:
        assert BASS_MIN_MIDI_PITCH <= note.pitch <= BASS_MAX_MIDI_PITCH
        freq = midi_to_hz(note.pitch)
        assert BASS_F0_MIN_HZ <= freq <= BASS_F0_MAX_HZ
        assert note.end - note.start >= 0.05
    for prev, cur in zip(notes[:-1], notes[1:]):
        assert prev.end <= cur.start


def test_bass_transcriber_passes_30_400_hz_bounds_to_fcpe(tmp_path: Path) -> None:
    sr = 16000
    audio = 0.4 * np.sin(2.0 * np.pi * 55.0 * np.linspace(0, 1.0, sr, endpoint=False)).astype(np.float32)
    seen_bounds: list[tuple[float, float]] = []

    def fake_fcpe(
        wave: np.ndarray,
        sample_rate: int,
        hop: int,
        f0_min: float,
        f0_max: float,
        device: str,
    ) -> np.ndarray:
        seen_bounds.append((f0_min, f0_max))
        n_frames = (wave.shape[0] // hop) + 1
        return np.full(n_frames, 55.0, dtype=np.float64)

    transcriber = BassTranscriber(
        audio_loader=lambda p, target_sr: audio,
        f0_infer_fn=fake_fcpe,
    )
    cfg = PipelineConfig(input_path=tmp_path / "song.wav", drive_root=tmp_path / "AudioToMidi")
    tempo_ctx = TempoContext(bpm=150.0)
    bass_wav = tmp_path / "bass.wav"
    bass_wav.write_bytes(b"RIFF")

    prepared = transcriber.preprocess(bass_wav, tempo_ctx, cfg)
    raw = transcriber.transcribe_gpu(prepared, tempo_ctx, cfg)
    inst = transcriber.postprocess(raw, tempo_ctx, cfg)

    assert seen_bounds == [(BASS_F0_MIN_HZ, BASS_F0_MAX_HZ)]
    assert isinstance(inst, pretty_midi.Instrument)
    assert inst.is_drum is False
    assert inst.name == "bass"
    assert len(inst.notes) >= 1
    assert all(n.pitch == 33 for n in inst.notes)


# ---------------------------------------------------------------------------
# 4. Router registration, PyTorch 2.6 compat guard & full E2E pipeline
# ---------------------------------------------------------------------------


def test_default_router_registers_all_three_milestone3_plugins(tmp_path: Path) -> None:
    cfg = PipelineConfig(input_path=tmp_path / "song.flac", drive_root=tmp_path / "AudioToMidi")
    router = create_default_router(cfg)
    assert set(router.registered_targets) == {"vocals", "drums", "bass"}
    assert isinstance(router.get("vocals"), VocalsGameTranscriber)
    assert isinstance(router.get("drums"), DrumsAdtofTranscriber)
    assert isinstance(router.get("bass"), BassTranscriber)


def test_torch_load_weights_only_false_compat_restores_original(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_kwargs: list[dict[str, Any]] = []

    def original_load(path: str, **kwargs: Any) -> dict[str, Any]:
        seen_kwargs.append(kwargs)
        return {"ok": True}

    fake_torch = types.ModuleType("torch")
    fake_torch.load = original_load  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    with torch_load_weights_only_false():
        fake_torch.load("a.pth", map_location="cpu")  # type: ignore[attr-defined]
        fake_torch.load("b.pth", weights_only=True)  # type: ignore[attr-defined]

    assert fake_torch.load is original_load  # type: ignore[attr-defined]
    assert seen_kwargs == [
        {"map_location": "cpu", "weights_only": False},
        {"weights_only": True},
    ]


def test_full_pipeline_with_milestone3_plugins_exports_valid_type1_midi(tmp_path: Path) -> None:
    drive_root = tmp_path / "AudioToMidi"
    cache_dir = drive_root / "cache_stems" / "140 God knows．．．"
    cache_dir.mkdir(parents=True)
    stems = StemPaths.from_cache_dir(cache_dir)
    for path in stems.as_dict().values():
        path.write_bytes(b"RIFFwav")

    # Build real Milestone 3 plugin instances backed by deterministic mock inference hooks
    game_dir = drive_root / "models" / "game" / "GAME-1.0.3-large-onnx"
    game_dir.mkdir(parents=True)
    (game_dir / "config.json").write_text(
        json.dumps({"samplerate": 16000, "timestep": 0.01, "languages": {"ja": 2}, "loop": False}),
        encoding="utf-8",
    )
    for fname in REQUIRED_GAME_FILES:
        if fname != "config.json":
            (game_dir / fname).write_bytes(b"onnx")

    class MinimalGameSession:
        def __init__(self, kind: str) -> None:
            self.kind = kind

        def get_inputs(self) -> list[Any]:
            return []

        def run(self, _out: Any, feeds: dict[str, Any]) -> list[np.ndarray]:
            if self.kind == "encoder":
                return [
                    np.zeros((1, 50, 4), dtype=np.float32),
                    np.zeros((1, 50, 4), dtype=np.float32),
                    np.ones((1, 50), dtype=np.bool_),
                ]
            if self.kind == "dur2bd":
                return [np.ones((1, 50), dtype=np.bool_)]
            if self.kind == "segmenter":
                return [feeds["known_boundaries"]]
            if self.kind == "bd2dur":
                return [np.array([[0.40]], dtype=np.float32), np.array([[True]], dtype=np.bool_)]
            return [np.array([[True]], dtype=np.bool_), np.array([[69.0]], dtype=np.float32)]

    wave = 0.5 * np.sin(2.0 * np.pi * 220.0 * np.linspace(0, 1.0, 16000, endpoint=False)).astype(np.float32)
    drum_acts = np.zeros((1, 100, 5), dtype=np.float32)
    drum_acts[0, 20, 0] = 0.9
    drum_acts[0, 60, 1] = 0.85

    router = PipelineRouter(gpu_concurrency=1)
    router.register(
        VocalsGameTranscriber(
            audio_loader=lambda p, sr: wave,
            session_factory=lambda p, prov: MinimalGameSession(p.stem),
            model_ensurer=lambda root, var: game_dir,
        )
    )
    router.register(
        DrumsAdtofTranscriber(
            feature_loader=lambda p: np.zeros((1, 100, 84), dtype=np.float32),
            activation_infer_fn=lambda f, d, w: drum_acts,
        )
    )
    router.register(
        BassTranscriber(
            audio_loader=lambda p, sr: wave,
            f0_infer_fn=lambda w, sr, hop, fmin, fmax, dev: np.full((w.shape[0] // hop) + 1, 55.0),
        )
    )

    cfg = PipelineConfig(
        input_path=drive_root / "input" / "140 God knows．．．.flac",
        drive_root=drive_root,
        targets=("vocals", "bass", "drums"),
        lang="ja",
        skip_sep=True,
        quantize="auto",
    )

    res = run_pipeline(
        cfg,
        router=router,
        tempo_fn=lambda p, c: TempoContext(bpm=150.0, beats=[0.0, 0.4, 0.8, 1.2], downbeats=[0.0]),
    )

    assert res.export_result is not None
    assert set(res.export_result.single_track_paths.keys()) == {"vocals", "bass", "drums"}
    assert res.export_result.merged_path.is_file()

    # Validate merged Type-1 MIDI invariants across all 3 tracks
    merged_mido = mido.MidiFile(str(res.export_result.merged_path))
    assert merged_mido.type == 1
    assert len(merged_mido.tracks) == 4  # 1 meta + 3 instruments

    merged_pm = pretty_midi.PrettyMIDI(str(res.export_result.merged_path))
    by_name = {inst.name: inst for inst in merged_pm.instruments}
    assert all(n.end - n.start >= 0.05 for n in by_name["vocals"].notes)
    assert all(BASS_MIN_MIDI_PITCH <= n.pitch <= BASS_MAX_MIDI_PITCH for n in by_name["bass"].notes)
    assert by_name["drums"].is_drum is True
    assert {n.pitch for n in by_name["drums"].notes}.issubset(VALID_GM_DRUM_PITCHES)


def test_vocals_game_cache_never_returns_wrong_variant(tmp_path: Path) -> None:
    """Regression test for P2 #11: requesting 'large' must not return cached 'small'."""
    game_dir = tmp_path / "AudioToMidi" / "models" / "game"
    small_dir = game_dir / "GAME-1.0.3-small-onnx" / "GAME-1.0.3-small-onnx"
    small_dir.mkdir(parents=True)
    (small_dir / "config.json").write_text(json.dumps({"samplerate": 44100}), encoding="utf-8")
    for fname in REQUIRED_GAME_FILES:
        if fname != "config.json":
            (small_dir / fname).write_bytes(b"small-onnx")

    downloaded_urls: list[str] = []

    def fake_download(url: str, dst_zip: Path) -> None:
        downloaded_urls.append(url)
        with zipfile.ZipFile(dst_zip, "w") as zf:
            zf.writestr("GAME-1.0.3-large-onnx/config.json", json.dumps({"samplerate": 44100}))
            for fname in REQUIRED_GAME_FILES:
                if fname != "config.json":
                    zf.writestr(f"GAME-1.0.3-large-onnx/{fname}", b"large-onnx")

    resolved = ensure_game_onnx_model(game_dir, variant="large", download_fn=fake_download)
    assert len(downloaded_urls) == 1
    assert "GAME-1.0.3-large-onnx.zip" in downloaded_urls[0]
    assert "large" in str(resolved)
    assert resolved != small_dir


def test_vocals_game_cache_never_reuses_flat_root_without_explicit_dir(tmp_path: Path) -> None:
    """Regression test for P2 #11 follow-up: flat model files in models/game/ are not silently reused."""
    game_dir = tmp_path / "AudioToMidi" / "models" / "game"
    game_dir.mkdir(parents=True)
    # Simulate user placing 'small' model files directly flat in models/game/
    (game_dir / "config.json").write_text(json.dumps({"samplerate": 44100}), encoding="utf-8")
    for fname in REQUIRED_GAME_FILES:
        if fname != "config.json":
            (game_dir / fname).write_bytes(b"flat-small-onnx")

    downloaded_urls: list[str] = []

    def fake_download(url: str, dst_zip: Path) -> None:
        downloaded_urls.append(url)
        with zipfile.ZipFile(dst_zip, "w") as zf:
            zf.writestr("GAME-1.0.3-large-onnx/config.json", json.dumps({"samplerate": 44100}))
            for fname in REQUIRED_GAME_FILES:
                if fname != "config.json":
                    zf.writestr(f"GAME-1.0.3-large-onnx/{fname}", b"large-onnx")

    # Default variant lookup must ignore unverified flat files and download 'large'
    resolved = ensure_game_onnx_model(game_dir, variant="large", download_fn=fake_download)
    assert len(downloaded_urls) == 1
    assert resolved != game_dir
    assert "GAME-1.0.3-large-onnx" in str(resolved)

    # Explicit model_dir opt-in uses the flat directory without downloading
    explicit = ensure_game_onnx_model(
        game_dir,
        variant="large",
        explicit_model_dir=game_dir,
        download_fn=fake_download,
    )
    assert explicit == game_dir
    assert len(downloaded_urls) == 1

    # Explicit model_dir missing required files raises FileNotFoundError
    with pytest.raises(FileNotFoundError, match="missing required files"):
        ensure_game_onnx_model(
            game_dir,
            variant="large",
            explicit_model_dir=tmp_path / "nonexistent_game_dir",
        )


def test_drums_adtof_raises_when_weights_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test for P2 #7: missing ADTOF weights must fail fast instead of running."""
    from transcribers.drums_adtof import _default_infer_activations

    model_called = False

    class FakeModel:
        def eval(self) -> None:
            return None

        def to(self, device: str) -> None:
            return None

        def __call__(self, x: Any) -> Any:
            nonlocal model_called
            model_called = True
            return x

    fake_torch = types.ModuleType("torch")
    fake_adtof = types.ModuleType("adtof_pytorch")
    fake_adtof.calculate_n_bins = lambda: 84  # type: ignore[attr-defined]
    fake_adtof.create_frame_rnn_model = lambda n: FakeModel()  # type: ignore[attr-defined]
    fake_adtof.get_default_weights_path = lambda: str(tmp_path / "missing_default.pth")  # type: ignore[attr-defined]
    fake_adtof.load_pytorch_weights = lambda m, p, strict=False: m  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "adtof_pytorch", fake_adtof)

    # 1. Missing default weights
    with pytest.raises(FileNotFoundError, match="missing_default.pth"):
        _default_infer_activations(np.zeros((1, 10, 84)), "cpu", None)

    # 2. Missing explicit custom weights path
    explicit_missing = tmp_path / "custom_missing.pth"
    with pytest.raises(FileNotFoundError, match="custom_missing.pth"):
        _default_infer_activations(np.zeros((1, 10, 84)), "cpu", explicit_missing)

    assert model_called is False


def test_torch_load_compat_is_thread_safe_under_interleaving(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression test for P2 #12: concurrent threads cannot leak patched torch.load."""
    import threading
    import time

    def original_load(path: str, **kwargs: Any) -> dict[str, Any]:
        return {"path": path, "weights_only": kwargs.get("weights_only")}

    fake_torch = types.ModuleType("torch")
    fake_torch.load = original_load  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    results: list[dict[str, Any]] = []
    errors: list[BaseException] = []

    def worker(tag: str) -> None:
        try:
            for i in range(5):
                with torch_load_weights_only_false():
                    time.sleep(0.005)
                    res = fake_torch.load(f"{tag}-{i}.pth")  # type: ignore[attr-defined]
                    results.append(res)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(f"t{k}",)) for k in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)

    assert errors == []
    assert len(results) == 20
    assert all(r["weights_only"] is False for r in results)
    assert fake_torch.load is original_load  # type: ignore[attr-defined]
