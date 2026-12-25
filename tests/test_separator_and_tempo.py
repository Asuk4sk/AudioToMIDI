"""Milestone 2 local Mock unit tests for Stage 1 (separator) and Stage 2 (Beat This!)."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from core.types import PipelineConfig, StemPaths, TempoContext
from main import parse_args, run_pipeline
from stages.separator import (
    classify_stem_filename,
    run_cascade_separation,
)
from stages.tempo import (
    estimate_bpm_from_beats,
    estimate_time_signature,
    run_beat_this,
)


def _make_fake_separator_cls(
    events: list[dict[str, Any]],
    *,
    secondary_first: bool = False,
    fail_on_demucs: bool = False,
) -> type[Any]:
    """Build a fake audio_separator.Separator class mimicking UVR output filenames."""

    class FakeSeparator:
        def __init__(
            self,
            *,
            model_file_dir: str,
            output_dir: str,
            output_format: str = "WAV",
        ) -> None:
            self.model_file_dir = Path(model_file_dir)
            self.output_dir = Path(output_dir)
            self.output_format = output_format
            self.model_filename: str | None = None

        def load_model(self, model_filename: str) -> None:
            self.model_filename = model_filename

        def separate(self, audio_file_path: str) -> list[str]:
            assert self.model_filename is not None
            in_path = Path(audio_file_path)
            events.append(
                {
                    "model_filename": self.model_filename,
                    "model_file_dir": self.model_file_dir,
                    "input_audio": in_path,
                    "output_format": self.output_format,
                }
            )
            stem_base = in_path.stem
            outputs: list[str] = []

            if "karaoke" in self.model_filename.lower():
                specs = [
                    (f"{stem_base}_(Vocals)_karaoke.wav", b"KARAOKE_LEAD_VOCALS"),
                    (f"{stem_base}_(Instrumental)_karaoke.wav", b"KARAOKE_BACKING"),
                ]
                if secondary_first:
                    specs.reverse()
            elif "roformer" in self.model_filename.lower():
                specs = [
                    (f"{stem_base}_(Vocals)_bs_roformer.wav", b"BS_ROFORMER_VOCALS"),
                    (
                        f"{stem_base}_(Instrumental)_bs_roformer.wav",
                        b"BS_ROFORMER_INSTRUMENTAL",
                    ),
                ]
                if secondary_first:
                    specs.reverse()
            elif "htdemucs" in self.model_filename.lower():
                if fail_on_demucs:
                    raise RuntimeError("Simulated htdemucs_ft Stage 1b failure")
                specs = [
                    (f"{stem_base}_(Vocals)_htdemucs_ft.wav", b"DEMUCS_RESIDUAL_VOCALS"),
                    (f"{stem_base}_(Drums)_htdemucs_ft.wav", b"DEMUCS_DRUMS"),
                    (f"{stem_base}_(Bass)_htdemucs_ft.wav", b"DEMUCS_BASS"),
                    (f"{stem_base}_(Other)_htdemucs_ft.wav", b"DEMUCS_OTHER"),
                ]
            else:
                raise AssertionError(f"Unexpected model {self.model_filename}")

            for rel_name, payload in specs:
                out_file = self.output_dir / rel_name
                out_file.write_bytes(payload)
                # Return relative filename just like audio-separator frequently does
                outputs.append(rel_name)
            return outputs

    return FakeSeparator


def test_cascade_separation_two_stage_and_unicode_filename(tmp_path: Path) -> None:
    drive_root = tmp_path / "AudioToMidi"
    input_file = drive_root / "input" / "140 God knows．．．.flac"
    input_file.parent.mkdir(parents=True, exist_ok=True)
    input_file.write_bytes(b"fLaC_mock_audio_payload")

    cfg = PipelineConfig(
        input_path=input_file,
        drive_root=drive_root,
        lang="ja",
        karaoke=False,
    )
    cfg.ensure_workspace_dirs()

    events: list[dict[str, Any]] = []
    cleanup_calls = 0

    def on_cleanup() -> None:
        nonlocal cleanup_calls
        cleanup_calls += 1

    stems = run_cascade_separation(
        cfg,
        separator_cls=_make_fake_separator_cls(events),
        memory_cleanup_hook=on_cleanup,
    )

    assert len(events) == 2
    assert events[0]["model_filename"] == cfg.vocal_model
    assert events[0]["model_file_dir"] == drive_root / "models" / "audio_separator"
    assert events[0]["input_audio"] == input_file

    # Stage 1b must run on vocal-stripped staged instrumental.wav, NOT original input
    assert events[1]["model_filename"] == cfg.demucs_model
    assert events[1]["input_audio"].name == "instrumental.wav"
    assert events[1]["input_audio"] != input_file

    # All 5 stems exist, non-empty, and vocals are from BS-RoFormer (not htdemucs residual)
    assert stems.all_exist_and_non_empty()
    assert stems.vocals.read_bytes() == b"BS_ROFORMER_VOCALS"
    assert stems.instrumental.read_bytes() == b"BS_ROFORMER_INSTRUMENTAL"
    assert stems.drums.read_bytes() == b"DEMUCS_DRUMS"
    assert stems.bass.read_bytes() == b"DEMUCS_BASS"
    assert stems.other.read_bytes() == b"DEMUCS_OTHER"

    # Temporary working folder is cleaned up and VRAM hook ran after each pass
    assert not (cfg.resolved_cache_dir / "_tmp_separation").exists()
    assert cleanup_calls == 2


def test_cascade_separation_with_karaoke_runs_three_passes(tmp_path: Path) -> None:
    drive_root = tmp_path / "AudioToMidi"
    input_file = drive_root / "input" / "chorus_heavy.flac"
    input_file.parent.mkdir(parents=True, exist_ok=True)
    input_file.write_bytes(b"fLaC_mock_audio_payload")

    cfg = PipelineConfig(
        input_path=input_file,
        drive_root=drive_root,
        karaoke=True,
    )
    cfg.ensure_workspace_dirs()

    events: list[dict[str, Any]] = []
    cleanup_calls = 0

    def on_cleanup() -> None:
        nonlocal cleanup_calls
        cleanup_calls += 1

    stems = run_cascade_separation(
        cfg,
        separator_cls=_make_fake_separator_cls(events),
        memory_cleanup_hook=on_cleanup,
    )

    assert len(events) == 3
    assert [e["model_filename"] for e in events] == [
        cfg.vocal_model,
        cfg.karaoke_model,
        cfg.demucs_model,
    ]
    assert events[1]["input_audio"].name == "vocals.wav"
    assert events[2]["input_audio"].name == "instrumental.wav"

    # Lead vocals replaced by karaoke pass, original instrumental preserved
    assert stems.vocals.read_bytes() == b"KARAOKE_LEAD_VOCALS"
    assert stems.instrumental.read_bytes() == b"BS_ROFORMER_INSTRUMENTAL"
    assert stems.drums.read_bytes() == b"DEMUCS_DRUMS"
    assert stems.bass.read_bytes() == b"DEMUCS_BASS"
    assert stems.other.read_bytes() == b"DEMUCS_OTHER"
    assert cleanup_calls == 3


def test_classify_stem_filename_disambiguates_no_vocals() -> None:
    expected = ("instrumental", "vocals")
    assert classify_stem_filename(Path("song_(No Vocals)_bs.wav"), expected) == "instrumental"
    assert classify_stem_filename(Path("song_(Instrumental)_bs.wav"), expected) == "instrumental"
    assert classify_stem_filename(Path("song_(Vocals)_bs.wav"), expected) == "vocals"
    assert (
        classify_stem_filename(Path("instrumental_(Drums)_htdemucs_ft.wav"), ("drums", "bass", "other"))
        == "drums"
    )


def test_cascade_separation_error_handling_and_cleanup(tmp_path: Path) -> None:
    drive_root = tmp_path / "AudioToMidi"
    cfg = PipelineConfig(
        input_path=drive_root / "input" / "missing.flac",
        drive_root=drive_root,
    )
    with pytest.raises(FileNotFoundError, match="missing.flac"):
        run_cascade_separation(cfg, separator_cls=_make_fake_separator_cls([]))

    # Missing expected stem triggers RuntimeError and still cleans up temp dir + VRAM
    present = drive_root / "input" / "broken.wav"
    present.parent.mkdir(parents=True, exist_ok=True)
    present.write_bytes(b"RIFFmock")
    cfg2 = PipelineConfig(input_path=present, drive_root=drive_root)
    cfg2.ensure_workspace_dirs()

    cleanup_calls = 0

    class BrokenSeparator:
        def __init__(self, **kwargs: Any) -> None:
            self.output_dir = Path(kwargs["output_dir"])

        def load_model(self, model_filename: str) -> None:
            return None

        def separate(self, audio_file_path: str) -> list[str]:
            p = self.output_dir / "only_mystery_stem.wav"
            p.write_bytes(b"data")
            return [str(p)]

    with pytest.raises(RuntimeError, match="Could not map expected stems"):
        run_cascade_separation(
            cfg2,
            separator_cls=BrokenSeparator,
            memory_cleanup_hook=lambda: None,
        )
    assert not (cfg2.resolved_cache_dir / "_tmp_separation").exists()


def test_estimate_bpm_and_time_signature_robustness() -> None:
    # 140 BPM in 4/4 (beat = 60/140 = 0.4285714s), plus an intentional pause gap
    step_140 = 60.0 / 140.0
    beats_140 = [i * step_140 for i in range(16)] + [15 * step_140 + 4.0 + i * step_140 for i in range(8)]
    downbeats_140 = [beats_140[i] for i in (0, 4, 8, 12)]
    assert estimate_bpm_from_beats(beats_140) == pytest.approx(140.0, abs=0.05)
    assert estimate_time_signature(beats_140, downbeats_140) == (4, 4)

    # 100 BPM waltz in 3/4
    beats_waltz = [i * 0.6 for i in range(12)]
    downbeats_waltz = [beats_waltz[i] for i in (0, 3, 6, 9)]
    assert estimate_bpm_from_beats(beats_waltz) == pytest.approx(100.0, abs=0.05)
    assert estimate_time_signature(beats_waltz, downbeats_waltz) == (3, 4)

    # Degenerate empty beats fallback
    assert estimate_bpm_from_beats([0.5]) == 120.0
    assert estimate_time_signature([0.5], [0.5]) == (4, 4)


def test_run_beat_this_configures_torch_hub_saves_tempo_json_and_frees_vram(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    drive_root = tmp_path / "AudioToMidi"
    inst_path = drive_root / "cache_stems" / "140 God knows．．．" / "instrumental.wav"
    inst_path.parent.mkdir(parents=True, exist_ok=True)
    inst_path.write_bytes(b"RIFFmockinstrumental")

    cfg = PipelineConfig(
        input_path=drive_root / "input" / "140 God knows．．．.flac",
        drive_root=drive_root,
    )

    hub_dirs: list[str] = []
    cuda_calls: list[str] = []
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        empty_cache=lambda: cuda_calls.append("empty_cache"),
        ipc_collect=lambda: cuda_calls.append("ipc_collect"),
    )
    fake_torch.hub = types.SimpleNamespace(  # type: ignore[attr-defined]
        set_dir=lambda d: hub_dirs.append(d),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    factory_calls: list[tuple[str, str]] = []
    step = 60.0 / 150.0  # 150 BPM rock tempo

    def fake_factory(checkpoint_path: str, device: str) -> Any:
        factory_calls.append((checkpoint_path, device))

        def _predict(path_str: str) -> tuple[np.ndarray, np.ndarray]:
            assert Path(path_str) == inst_path
            beats = np.array([i * step for i in range(16)], dtype=np.float64)
            downbeats = np.array([beats[i] for i in (0, 4, 8, 12)], dtype=np.float64)
            return beats, downbeats

        return _predict

    cleanup_calls = 0

    def on_cleanup() -> None:
        nonlocal cleanup_calls
        cleanup_calls += 1

    tempo_ctx = run_beat_this(
        inst_path,
        cfg,
        predictor_factory=fake_factory,
        memory_cleanup_hook=on_cleanup,
    )

    assert hub_dirs == [str(drive_root / "models" / "torch" / "hub")]
    assert factory_calls == [("final0", "cuda")]
    assert tempo_ctx.bpm == pytest.approx(150.0, abs=0.05)
    assert tempo_ctx.time_signature == (4, 4)
    assert len(tempo_ctx.beats) == 16
    assert len(tempo_ctx.downbeats) == 4
    assert cleanup_calls == 1
    assert "empty_cache" in cuda_calls

    # Verify tempo.json persistence round-trip
    saved_json = cfg.resolved_tempo_cache_path
    assert saved_json.is_file()
    reloaded = TempoContext.load_json(saved_json)
    assert reloaded.bpm == pytest.approx(150.0, abs=0.05)
    assert reloaded.time_signature == (4, 4)
    assert len(reloaded.downbeats) == 4


def test_main_prep_only_mode_completes_stage1_and_stage2_without_transcribers(
    tmp_path: Path,
) -> None:
    drive_root = tmp_path / "AudioToMidi"
    input_file = drive_root / "input" / "140 God knows．．．.flac"
    input_file.parent.mkdir(parents=True, exist_ok=True)
    input_file.write_bytes(b"fLaC_payload")

    cfg = parse_args(
        [
            "--input",
            str(input_file),
            "--drive-root",
            str(drive_root),
            "--lang",
            "ja",
            "--prep-only",
        ]
    )
    assert cfg.prep_only is True

    sep_calls = 0

    def mock_sep(c: PipelineConfig) -> StemPaths:
        nonlocal sep_calls
        sep_calls += 1
        stems = StemPaths.from_cache_dir(c.resolved_cache_dir)
        for p in stems.as_dict().values():
            p.write_bytes(b"RIFFwav")
        return stems

    def mock_tempo(audio_path: Path, c: PipelineConfig) -> TempoContext:
        assert audio_path.name == "instrumental.wav"
        ctx = TempoContext(bpm=150.0, beats=[0.0, 0.4, 0.8, 1.2], downbeats=[0.0])
        ctx.save_json(c.resolved_tempo_cache_path)
        return ctx

    # Run 1: Stage 1 + Stage 2 only (no Milestone 3 transcribers registered)
    res1 = run_pipeline(cfg, separator_fn=mock_sep, tempo_fn=mock_tempo)
    assert sep_calls == 1
    assert res1.export_result is None
    assert res1.instruments == {}
    assert res1.stem_paths.all_exist_and_non_empty()
    assert res1.tempo_context.bpm == 150.0

    # Run 2: --skip-sep --prep-only skips Stage 1 cleanly
    cfg_skip = parse_args(
        [
            "--input",
            str(input_file),
            "--drive-root",
            str(drive_root),
            "--skip-sep",
            "--prep-only",
        ]
    )
    res2 = run_pipeline(cfg_skip, separator_fn=mock_sep, tempo_fn=mock_tempo)
    assert sep_calls == 1
    assert res2.tempo_context.bpm == 150.0


@pytest.mark.parametrize("secondary_first", [False, True])
def test_karaoke_preserves_lead_vocals_regardless_of_stem_order(
    tmp_path: Path,
    secondary_first: bool,
) -> None:
    """Regression test for P1 #1: secondary (Instrumental) listed before (Vocals)."""
    drive_root = tmp_path / "AudioToMidi"
    input_file = drive_root / "input" / "duet.flac"
    input_file.parent.mkdir(parents=True, exist_ok=True)
    input_file.write_bytes(b"fLaC_duet")

    cfg = PipelineConfig(input_path=input_file, drive_root=drive_root, karaoke=True)
    cfg.ensure_workspace_dirs()

    events: list[dict[str, Any]] = []
    stems = run_cascade_separation(
        cfg,
        separator_cls=_make_fake_separator_cls(events, secondary_first=secondary_first),
    )

    assert stems.vocals.read_bytes() == b"KARAOKE_LEAD_VOCALS"
    assert stems.instrumental.read_bytes() == b"BS_ROFORMER_INSTRUMENTAL"
    assert classify_stem_filename(Path("vocals_(Instrumental)_karaoke.wav"), ("vocals",)) is None


def test_stage1b_failure_preserves_previous_cache_atomically(tmp_path: Path) -> None:
    """Regression test for P1 #3: mid-separation failure must not leave mixed old/new stems."""
    drive_root = tmp_path / "AudioToMidi"
    input_file = drive_root / "input" / "atomic_song.flac"
    input_file.parent.mkdir(parents=True, exist_ok=True)
    input_file.write_bytes(b"fLaC_v1")

    cfg = PipelineConfig(input_path=input_file, drive_root=drive_root)
    cfg.ensure_workspace_dirs()

    # Populate a valid previous batch in cache_dir
    prev_stems = StemPaths.from_cache_dir(cfg.resolved_cache_dir)
    for stem_name, path in prev_stems.as_dict().items():
        path.write_bytes(f"OLD_BATCH_{stem_name}".encode())

    # Force re-separation where Stage 1a succeeds but Stage 1b fails
    with pytest.raises(RuntimeError, match="Simulated htdemucs_ft Stage 1b failure"):
        run_cascade_separation(
            cfg,
            separator_cls=_make_fake_separator_cls([], fail_on_demucs=True),
        )

    # Every stem in cache_dir must still belong to the previous batch (zero mixing!)
    for stem_name, path in prev_stems.as_dict().items():
        assert path.read_bytes() == f"OLD_BATCH_{stem_name}".encode()
    assert not (cfg.resolved_cache_dir / "_tmp_separation").exists()


def test_auto_cache_validates_source_fingerprint_and_separation_params(tmp_path: Path) -> None:
    """Regression test for P2 #6: invalidate auto-reuse when input audio or karaoke flag changes."""
    from stages.separator import resolve_stems

    drive_root = tmp_path / "AudioToMidi"
    input_file = drive_root / "input" / "same_name.flac"
    input_file.parent.mkdir(parents=True, exist_ok=True)
    input_file.write_bytes(b"AUDIO_VERSION_ONE_CONTENT")

    sep_runs: list[tuple[bytes, bool]] = []

    def fake_sep(c: PipelineConfig) -> StemPaths:
        sep_runs.append((c.input_path.read_bytes(), c.karaoke))
        stems = StemPaths.from_cache_dir(c.resolved_cache_dir)
        for name, p in stems.as_dict().items():
            tag = b"KARAOKE" if c.karaoke else b"STD"
            p.write_bytes(tag + b"_" + c.input_path.read_bytes() + b"_" + name.encode())
        return stems

    # 1. Initial run populates stems + cache_meta.json
    cfg1 = PipelineConfig(input_path=input_file, drive_root=drive_root, karaoke=False)
    cfg1.ensure_workspace_dirs()
    stems1 = resolve_stems(cfg1, separator_fn=fake_sep)
    assert len(sep_runs) == 1
    assert stems1.vocals.read_bytes().startswith(b"STD_AUDIO_VERSION_ONE")

    # 2. Same input + same params -> verified cache hit (no re-separation)
    resolve_stems(cfg1, separator_fn=fake_sep)
    assert len(sep_runs) == 1

    # 3. Enabling --karaoke invalidates auto-reuse and re-separates
    cfg_karaoke = PipelineConfig(input_path=input_file, drive_root=drive_root, karaoke=True)
    stems_k = resolve_stems(cfg_karaoke, separator_fn=fake_sep)
    assert len(sep_runs) == 2
    assert stems_k.vocals.read_bytes().startswith(b"KARAOKE_AUDIO_VERSION_ONE")

    # 4. Replacing source file with different audio content under same filename invalidates cache
    input_file.write_bytes(b"AUDIO_VERSION_TWO_COMPLETELY_DIFFERENT")
    stems_v2 = resolve_stems(cfg_karaoke, separator_fn=fake_sep)
    assert len(sep_runs) == 3
    assert stems_v2.vocals.read_bytes().startswith(b"KARAOKE_AUDIO_VERSION_TWO")

    # 5. Explicit --skip-sep still works on legacy caches without cache_meta.json
    (cfg_karaoke.resolved_cache_dir / "cache_meta.json").unlink()
    cfg_skip = PipelineConfig(
        input_path=input_file,
        drive_root=drive_root,
        karaoke=False,
        skip_sep=True,
    )
    resolve_stems(cfg_skip, separator_fn=fake_sep)
    assert len(sep_runs) == 3


@pytest.mark.parametrize(
    "filename,secondary_first",
    [
        ("demo (Instrumental).flac", False),
        ("demo (Instrumental).flac", True),
        ("demo (Vocals).flac", False),
        ("demo (Vocals).flac", True),
    ],
)
def test_song_title_with_parenthesized_stem_tags_maps_correctly(
    tmp_path: Path,
    filename: str,
    secondary_first: bool,
) -> None:
    """Regression test for P1 #1 follow-up: song title containing (Instrumental) or (Vocals)."""
    drive_root = tmp_path / "AudioToMidi"
    input_file = drive_root / "input" / filename
    input_file.parent.mkdir(parents=True, exist_ok=True)
    input_file.write_bytes(b"fLaC_parenthesized_title")

    cfg = PipelineConfig(input_path=input_file, drive_root=drive_root, karaoke=True)
    cfg.ensure_workspace_dirs()

    stems = run_cascade_separation(
        cfg,
        separator_cls=_make_fake_separator_cls([], secondary_first=secondary_first),
    )

    assert stems.vocals.read_bytes() == b"KARAOKE_LEAD_VOCALS"
    assert stems.instrumental.read_bytes() == b"BS_ROFORMER_INSTRUMENTAL"
    assert stems.drums.read_bytes() == b"DEMUCS_DRUMS"
    assert stems.bass.read_bytes() == b"DEMUCS_BASS"
    assert stems.other.read_bytes() == b"DEMUCS_OTHER"

    # Also verify standalone classify_stem_filename without source_stem picks the rightmost tag
    assert (
        classify_stem_filename(
            Path("demo (Instrumental)_(Vocals)_bs_roformer.wav"),
            ("instrumental", "vocals"),
        )
        == "vocals"
    )
    assert (
        classify_stem_filename(
            Path("demo (Vocals)_(Instrumental)_bs_roformer.wav"),
            ("instrumental", "vocals"),
        )
        == "instrumental"
    )


def test_full_file_fingerprint_detects_single_byte_change_outside_sample_windows(
    tmp_path: Path,
) -> None:
    """Regression test for P2 #6 follow-up: 1-byte mutation in middle of same-size 480 KB file."""
    from stages.separator import resolve_stems

    drive_root = tmp_path / "AudioToMidi"
    input_file = drive_root / "input" / "large_same_size.flac"
    input_file.parent.mkdir(parents=True, exist_ok=True)

    payload = bytearray(b"A" * 480_000)
    input_file.write_bytes(payload)

    sep_calls = 0

    def fake_sep(c: PipelineConfig) -> StemPaths:
        nonlocal sep_calls
        sep_calls += 1
        stems = StemPaths.from_cache_dir(c.resolved_cache_dir)
        for p in stems.as_dict().values():
            p.write_bytes(f"run_{sep_calls}".encode())
        return stems

    cfg = PipelineConfig(input_path=input_file, drive_root=drive_root)
    cfg.ensure_workspace_dirs()

    resolve_stems(cfg, separator_fn=fake_sep)
    assert sep_calls == 1

    # Unmodified file hits cache
    resolve_stems(cfg, separator_fn=fake_sep)
    assert sep_calls == 1

    # Flip 1 byte outside head/mid/tail 64 KB windows while keeping identical 480,000 byte size
    payload[150_000] = ord("B")
    input_file.write_bytes(payload)
    assert input_file.stat().st_size == 480_000

    resolve_stems(cfg, separator_fn=fake_sep)
    assert sep_calls == 2
