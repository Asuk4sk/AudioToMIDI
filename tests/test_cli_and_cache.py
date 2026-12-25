"""Unit tests for main.py CLI parsing, workspace creation, --skip-sep cache, and tempo guardrails."""

from __future__ import annotations

import os
from pathlib import Path

import mido
import pretty_midi
import pytest

from core.router import PipelineRouter, StemTranscriber
from core.types import PipelineConfig, StemPaths, TempoContext
from main import parse_args, prepare_workspace, run_pipeline
from stages.tempo import extract_tempo


class SimpleMockTranscriber(StemTranscriber):
    def __init__(self, stem_name: str, pitch: int, *, is_drum: bool = False) -> None:
        self.stem_name = stem_name
        self.pitch = pitch
        self.is_drum = is_drum

    def transcribe_gpu(
        self,
        prepared_input: Path,
        tempo_ctx: TempoContext,
        config: PipelineConfig,
    ) -> pretty_midi.Instrument:
        assert prepared_input.is_file()
        inst = pretty_midi.Instrument(
            program=0, is_drum=self.is_drum, name=self.stem_name
        )
        inst.notes.append(
            pretty_midi.Note(velocity=100, pitch=self.pitch, start=0.0, end=0.5)
        )
        return inst


def _build_mock_router() -> PipelineRouter:
    router = PipelineRouter(gpu_concurrency=1)
    router.register(SimpleMockTranscriber("vocals", pitch=64))
    router.register(SimpleMockTranscriber("bass", pitch=40))
    router.register(SimpleMockTranscriber("drums", pitch=36, is_drum=True))
    router.register(SimpleMockTranscriber("other", pitch=60))
    return router


def _populate_5_stems(cache_song_dir: Path) -> StemPaths:
    cache_song_dir.mkdir(parents=True, exist_ok=True)
    stems = StemPaths.from_cache_dir(cache_song_dir)
    for path in stems.as_dict().values():
        path.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    return stems


def test_cli_parses_all_required_arguments(tmp_path: Path) -> None:
    cfg = parse_args(
        [
            "--input",
            str(tmp_path / "my_track.wav"),
            "--drive-root",
            str(tmp_path / "AudioToMidi"),
            "--output",
            str(tmp_path / "custom_out"),
            "--cache-dir",
            str(tmp_path / "custom_cache"),
            "--model-dir",
            str(tmp_path / "custom_models"),
            "--targets",
            "vocals",
            "drums",
            "--lang",
            "ja",
            "--karaoke",
            "--skip-sep",
            "--quantize",
            "1/16",
            "--gpu-concurrency",
            "1",
        ]
    )

    assert cfg.song_name == "my_track"
    assert cfg.targets == ("vocals", "drums")
    assert cfg.lang == "ja"
    assert cfg.karaoke is True
    assert cfg.skip_sep is True
    assert cfg.quantize == "1/16"
    assert cfg.resolved_output_dir == tmp_path / "custom_out" / "my_track"
    assert cfg.resolved_cache_dir == tmp_path / "custom_cache" / "my_track"
    assert cfg.resolved_model_dir == tmp_path / "custom_models"


def test_cli_targets_comma_and_quantize_shorthand(tmp_path: Path) -> None:
    cfg_default = parse_args(["--input", str(tmp_path / "a.wav")])
    assert cfg_default.quantize == "none"
    assert cfg_default.targets == ("vocals", "bass", "drums")

    cfg_bare_quantize = parse_args(
        [
            "--input",
            str(tmp_path / "a.wav"),
            "--targets",
            "vocals,bass",
            "--quantize",
        ]
    )
    assert cfg_bare_quantize.targets == ("vocals", "bass")
    assert cfg_bare_quantize.quantize == "auto"


def test_cli_rejects_conflicting_skip_and_force_sep(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(
            [
                "--input",
                str(tmp_path / "a.wav"),
                "--skip-sep",
                "--force-sep",
            ]
        )


def test_prepare_workspace_creates_drive_directories_and_env_vars(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in (
        "HF_HOME",
        "HUGGINGFACE_HUB_CACHE",
        "TORCH_HOME",
        "AUDIO_SEPARATOR_MODEL_DIR",
        "GAME_MODEL_DIR",
    ):
        monkeypatch.delenv(key, raising=False)

    drive_root = tmp_path / "AudioToMidi"
    cfg = PipelineConfig(
        input_path=drive_root / "input" / "song_01.wav",
        drive_root=drive_root,
    )

    model_paths = prepare_workspace(cfg)

    assert (drive_root / "models" / "huggingface").is_dir()
    assert (drive_root / "models" / "torch").is_dir()
    assert (drive_root / "models" / "audio_separator").is_dir()
    assert (drive_root / "models" / "game").is_dir()
    assert (drive_root / "input").is_dir()
    assert (drive_root / "cache_stems" / "song_01").is_dir()
    assert (drive_root / "output" / "song_01").is_dir()

    assert os.environ["HF_HOME"] == str(model_paths.huggingface)
    assert os.environ["TORCH_HOME"] == str(model_paths.torch)
    assert os.environ["AUDIO_SEPARATOR_MODEL_DIR"] == str(model_paths.audio_separator)
    assert os.environ["GAME_MODEL_DIR"] == str(model_paths.game)


def test_skip_sep_reuses_complete_cache_without_calling_separator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HOME", "")
    drive_root = tmp_path / "AudioToMidi"
    input_path = drive_root / "input" / "cached_song.wav"
    _populate_5_stems(drive_root / "cache_stems" / "cached_song")

    sep_called = False

    def fail_if_called(cfg: PipelineConfig) -> StemPaths:
        nonlocal sep_called
        sep_called = True
        raise AssertionError("Separator must NOT run when --skip-sep is enabled")

    tempo_sources: list[Path] = []

    def mock_tempo(audio_path: Path, cfg: PipelineConfig) -> TempoContext:
        tempo_sources.append(audio_path)
        return TempoContext(bpm=118.0, beats=[0.0, 0.508], downbeats=[0.0])

    cfg = PipelineConfig(
        input_path=input_path,
        drive_root=drive_root,
        targets=("vocals", "drums"),
        skip_sep=True,
        quantize="auto",
    )

    result = run_pipeline(
        cfg,
        router=_build_mock_router(),
        separator_fn=fail_if_called,
        tempo_fn=mock_tempo,
    )

    assert sep_called is False
    assert tempo_sources == [drive_root / "cache_stems" / "cached_song" / "instrumental.wav"]
    assert set(result.export_result.single_track_paths.keys()) == {"vocals", "drums"}
    assert result.export_result.merged_path.is_file()
    assert mido.MidiFile(str(result.export_result.merged_path)).type == 1


def test_skip_sep_raises_on_missing_or_empty_stem_cache(tmp_path: Path) -> None:
    drive_root = tmp_path / "AudioToMidi"
    cache_song_dir = drive_root / "cache_stems" / "broken_cache"
    stems = _populate_5_stems(cache_song_dir)
    # Corrupt one stem to 0 bytes
    stems.bass.write_bytes(b"")

    sep_called = False

    def mock_sep(cfg: PipelineConfig) -> StemPaths:
        nonlocal sep_called
        sep_called = True
        return _populate_5_stems(cfg.resolved_cache_dir)

    cfg = PipelineConfig(
        input_path=drive_root / "input" / "broken_cache.wav",
        drive_root=drive_root,
        skip_sep=True,
    )

    with pytest.raises(FileNotFoundError, match="bass.wav"):
        run_pipeline(
            cfg,
            router=_build_mock_router(),
            separator_fn=mock_sep,
            tempo_fn=lambda p, c: TempoContext(bpm=120.0),
        )
    assert sep_called is False


def test_normal_run_separates_cleans_gpu_then_reuses_idempotently(
    tmp_path: Path,
) -> None:
    drive_root = tmp_path / "AudioToMidi"
    input_path = drive_root / "input" / "fresh_song.wav"
    sep_calls = 0
    cleanup_calls = 0

    def mock_sep(cfg: PipelineConfig) -> StemPaths:
        nonlocal sep_calls
        sep_calls += 1
        return _populate_5_stems(cfg.resolved_cache_dir)

    def on_cleanup() -> None:
        nonlocal cleanup_calls
        cleanup_calls += 1

    # Run 1: Empty cache -> separator runs once + Stage 1 GPU cleanup fires
    cfg1 = PipelineConfig(
        input_path=input_path,
        drive_root=drive_root,
        targets=("vocals", "bass", "drums"),
        skip_sep=False,
    )
    res1 = run_pipeline(
        cfg1,
        router=_build_mock_router(),
        separator_fn=mock_sep,
        tempo_fn=lambda p, c: TempoContext(bpm=124.0),
        memory_cleanup_hook=on_cleanup,
    )
    assert sep_calls == 1
    assert cleanup_calls == 1
    assert res1.export_result.merged_path.is_file()

    # Run 2: Complete cache -> idempotent reuse without calling separator again
    res2 = run_pipeline(
        cfg1,
        router=_build_mock_router(),
        separator_fn=mock_sep,
        tempo_fn=lambda p, c: TempoContext(bpm=124.0),
        memory_cleanup_hook=on_cleanup,
    )
    assert sep_calls == 1
    assert res2.export_result.merged_path.is_file()

    # Run 3: --force-sep forces re-separation
    cfg3 = PipelineConfig(
        input_path=input_path,
        drive_root=drive_root,
        targets=("vocals",),
        force_sep=True,
    )
    run_pipeline(
        cfg3,
        router=_build_mock_router(),
        separator_fn=mock_sep,
        tempo_fn=lambda p, c: TempoContext(bpm=124.0),
        memory_cleanup_hook=on_cleanup,
    )
    assert sep_calls == 2
    assert cleanup_calls == 2


def test_tempo_stage_refuses_vocals_only_audio(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        input_path=tmp_path / "song.wav",
        drive_root=tmp_path / "AudioToMidi",
    )
    with pytest.raises(ValueError, match="vocals-only"):
        extract_tempo(
            tmp_path / "vocals.wav",
            cfg,
            tempo_fn=lambda p, c: TempoContext(bpm=120.0),
        )


def test_unregistered_target_fails_fast_before_stage1_separation(tmp_path: Path) -> None:
    """Regression test for P2 #9: --targets other must fail before running Stage 1/2."""
    drive_root = tmp_path / "AudioToMidi"
    cfg = PipelineConfig(
        input_path=drive_root / "input" / "song.flac",
        drive_root=drive_root,
        targets=("other",),
    )

    sep_called = False
    tempo_called = False

    def fail_sep(c: PipelineConfig) -> StemPaths:
        nonlocal sep_called
        sep_called = True
        raise AssertionError("Stage 1 separator must not run when target plugin is missing")

    def fail_tempo(p: Path, c: PipelineConfig) -> TempoContext:
        nonlocal tempo_called
        tempo_called = True
        raise AssertionError("Stage 2 tempo must not run when target plugin is missing")

    with pytest.raises(KeyError, match="other"):
        run_pipeline(cfg, separator_fn=fail_sep, tempo_fn=fail_tempo)

    assert sep_called is False
    assert tempo_called is False
