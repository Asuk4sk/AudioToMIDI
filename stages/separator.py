"""Stage 1: Two-stage cascade source separation & 5-stem Google Drive cache."""

from __future__ import annotations

import logging
import re
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from core.router import release_gpu_memory
from core.types import PipelineConfig, StemPaths

logger = logging.getLogger(__name__)

_STEM_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    # Check instrumental / no-vocals BEFORE vocals so "(No Vocals)" is never misclassified.
    "instrumental": (
        re.compile(r"\((?:instrumental|inst|no[ _-]?vocals?)\)", re.IGNORECASE),
        re.compile(r"(?:^|[_\-\s])(instrumental|no[ _-]?vocals?)(?:[_\-\s.]|$)", re.IGNORECASE),
    ),
    "vocals": (
        re.compile(r"\((?:vocals?|lead[ _-]?vocals?)\)", re.IGNORECASE),
        re.compile(r"(?:^|[_\-\s])vocals?(?:[_\-\s.]|$)", re.IGNORECASE),
    ),
    "drums": (
        re.compile(r"\(drums?\)", re.IGNORECASE),
        re.compile(r"(?:^|[_\-\s])drums?(?:[_\-\s.]|$)", re.IGNORECASE),
    ),
    "bass": (
        re.compile(r"\(bass\)", re.IGNORECASE),
        re.compile(r"(?:^|[_\-\s])bass(?:[_\-\s.]|$)", re.IGNORECASE),
    ),
    "other": (
        re.compile(r"\(other\)", re.IGNORECASE),
        re.compile(r"(?:^|[_\-\s])other(?:[_\-\s.]|$)", re.IGNORECASE),
    ),
}


def _import_audio_separator_cls() -> type[Any]:
    """Lazily import audio-separator's Separator class (Colab GPU dependency)."""
    try:
        from audio_separator.separator import Separator
    except ImportError as exc:
        raise ImportError(
            "audio-separator is required for Stage 1 separation. "
            "Run scripts/colab_setup.sh in your Colab GPU environment first."
        ) from exc
    return Separator


def _resolve_output_path(raw_path: str | Path, output_dir: Path) -> Path:
    """Resolve paths returned by audio-separator (which may be relative to output_dir)."""
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    in_out_dir = output_dir / candidate
    if in_out_dir.exists():
        return in_out_dir
    in_out_name = output_dir / candidate.name
    if in_out_name.exists():
        return in_out_name
    return candidate.resolve()


def classify_stem_filename(path: Path, expected_stems: Sequence[str]) -> str | None:
    """Classify an audio-separator output filename into one of ``expected_stems``."""
    name = path.name
    # First pass: match parenthesized UVR/audio-separator tags like "(Vocals)", "(Instrumental)".
    for stem in expected_stems:
        patterns = _STEM_PATTERNS.get(stem, ())
        if patterns and patterns[0].search(name):
            return stem
    # Second pass: fallback word-boundary matching.
    for stem in expected_stems:
        patterns = _STEM_PATTERNS.get(stem, ())
        for pat in patterns[1:]:
            if pat.search(name):
                return stem
    return None


def map_separated_files(
    raw_paths: Sequence[str | Path],
    work_dir: Path,
    expected_stems: Sequence[str],
) -> dict[str, Path]:
    """Map raw files produced by an audio-separator pass to canonical stem keys."""
    mapped: dict[str, Path] = {}
    resolved = [_resolve_output_path(p, work_dir) for p in raw_paths]

    for path in resolved:
        stem = classify_stem_filename(path, expected_stems)
        if stem is not None and stem not in mapped:
            mapped[stem] = path

    missing = [s for s in expected_stems if s not in mapped]
    if missing:
        found_names = [p.name for p in resolved]
        raise RuntimeError(
            f"Could not map expected stems {missing!r} from audio-separator outputs {found_names!r}."
        )
    return mapped


def _move_non_empty(src: Path, dst: Path) -> Path:
    if not src.is_file() or src.stat().st_size == 0:
        raise RuntimeError(f"Separated stem file is missing or empty: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    shutil.move(str(src), str(dst))
    return dst


def _run_separator_pass(
    *,
    input_audio: Path,
    model_filename: str,
    model_file_dir: Path,
    work_dir: Path,
    separator_cls: type[Any],
    memory_cleanup_hook: Callable[[], None] | None = None,
) -> list[Path]:
    """Run one audio-separator model pass and immediately destroy the model & reclaim VRAM."""
    work_dir.mkdir(parents=True, exist_ok=True)
    sep: Any = None
    try:
        sep = separator_cls(
            model_file_dir=str(model_file_dir),
            output_dir=str(work_dir),
            output_format="WAV",
        )
        logger.info("Loading audio-separator model %s (cache: %s)", model_filename, model_file_dir)
        sep.load_model(model_filename=model_filename)
        logger.info("Running separation pass (%s) on %s", model_filename, input_audio)
        raw_outputs = sep.separate(str(input_audio))
        return [_resolve_output_path(p, work_dir) for p in raw_outputs]
    finally:
        if sep is not None:
            del sep
        release_gpu_memory(memory_cleanup_hook)
        logger.info("Released GPU memory after separation pass (%s).", model_filename)


def run_cascade_separation(
    config: PipelineConfig,
    *,
    separator_cls: type[Any] | None = None,
    memory_cleanup_hook: Callable[[], None] | None = None,
) -> StemPaths:
    """Execute two-stage cascade source separation and persist 5 standard WAV stems.

    Stage 1a: BS-RoFormer splits original mix -> ``vocals.wav`` + ``instrumental.wav``.
    Stage 1a (optional ``--karaoke``): Mel-Band RoFormer Karaoke splits ``vocals.wav``
              -> pure lead ``vocals.wav`` (discarding backing harmonies).
    Stage 1b: ``htdemucs_ft`` splits ONLY ``instrumental.wav`` -> ``drums.wav``,
              ``bass.wav``, ``other.wav`` (discarding residual vocals).
    """
    input_audio = Path(config.input_path)
    if not input_audio.is_file() or input_audio.stat().st_size == 0:
        raise FileNotFoundError(
            f"Input audio file not found or empty: {input_audio}"
        )

    sep_cls = separator_cls or _import_audio_separator_cls()
    model_dir = config.model_paths.audio_separator
    model_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = config.resolved_cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_stems = StemPaths.from_cache_dir(cache_dir)

    tmp_root = cache_dir / "_tmp_separation"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)

    try:
        # Stage 1a: Primary vocal / instrumental split (BS-RoFormer)
        stage1a_dir = tmp_root / "stage1a_bs_roformer"
        stage1a_files = _run_separator_pass(
            input_audio=input_audio,
            model_filename=config.vocal_model,
            model_file_dir=model_dir,
            work_dir=stage1a_dir,
            separator_cls=sep_cls,
            memory_cleanup_hook=memory_cleanup_hook,
        )
        stage1a_map = map_separated_files(
            stage1a_files,
            stage1a_dir,
            expected_stems=("instrumental", "vocals"),
        )
        _move_non_empty(stage1a_map["vocals"], target_stems.vocals)
        _move_non_empty(stage1a_map["instrumental"], target_stems.instrumental)

        # Optional Stage 1a-karaoke: Strip backing harmonies from vocals.wav
        if config.karaoke:
            karaoke_dir = tmp_root / "stage1a_karaoke"
            karaoke_files = _run_separator_pass(
                input_audio=target_stems.vocals,
                model_filename=config.karaoke_model,
                model_file_dir=model_dir,
                work_dir=karaoke_dir,
                separator_cls=sep_cls,
                memory_cleanup_hook=memory_cleanup_hook,
            )
            karaoke_map = map_separated_files(
                karaoke_files,
                karaoke_dir,
                expected_stems=("vocals",),
            )
            _move_non_empty(karaoke_map["vocals"], target_stems.vocals)
            logger.info("Applied --karaoke lead-vocal isolation to %s", target_stems.vocals)

        # Stage 1b: Split vocal-stripped instrumental.wav via htdemucs_ft
        stage1b_dir = tmp_root / "stage1b_htdemucs_ft"
        stage1b_files = _run_separator_pass(
            input_audio=target_stems.instrumental,
            model_filename=config.demucs_model,
            model_file_dir=model_dir,
            work_dir=stage1b_dir,
            separator_cls=sep_cls,
            memory_cleanup_hook=memory_cleanup_hook,
        )
        stage1b_map = map_separated_files(
            stage1b_files,
            stage1b_dir,
            expected_stems=("drums", "bass", "other"),
        )
        _move_non_empty(stage1b_map["drums"], target_stems.drums)
        _move_non_empty(stage1b_map["bass"], target_stems.bass)
        _move_non_empty(stage1b_map["other"], target_stems.other)
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)

    return target_stems


def resolve_stems(
    config: PipelineConfig,
    *,
    separator_fn: Callable[[PipelineConfig], StemPaths] | None = None,
    memory_cleanup_hook: Callable[[], None] | None = None,
) -> StemPaths:
    """Resolve the 5 separated WAV stems from cache or invoke Stage 1 separation.

    Rules enforced:
    - With ``--skip-sep``: strictly reuses ``cache_stems/<song_name>/`` and raises
      ``FileNotFoundError`` if any of the 5 WAV files is missing or empty.
    - Without ``--skip-sep`` and without ``--force-sep``: idempotently reuses complete
      non-empty 5-stem caches if already present on Google Drive.
    - Whenever separation runs, GPU memory reclamation is forced in ``finally`` before
      downstream stages start.
    """
    cached = StemPaths.from_cache_dir(config.resolved_cache_dir)

    if config.skip_sep:
        missing = cached.missing_or_empty()
        if missing:
            missing_str = ", ".join(str(p) for p in missing)
            raise FileNotFoundError(
                f"--skip-sep specified, but stem cache is incomplete or empty: {missing_str}"
            )
        logger.info("Skipping Stage 1 separation (--skip-sep); reusing %s", config.resolved_cache_dir)
        return cached

    if not config.force_sep and cached.all_exist_and_non_empty():
        logger.info(
            "Found complete 5-stem cache at %s; reusing cached WAVs (pass --force-sep to recompute).",
            config.resolved_cache_dir,
        )
        return cached

    config.resolved_cache_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Running Stage 1 source separation for %s", config.input_path)
    try:
        if separator_fn is not None:
            stems = separator_fn(config)
        else:
            stems = run_cascade_separation(
                config,
                memory_cleanup_hook=memory_cleanup_hook,
            )
    finally:
        release_gpu_memory(memory_cleanup_hook)
        logger.info("Completed post-Stage 1 GPU memory reclamation.")

    missing = stems.missing_or_empty()
    if missing:
        missing_str = ", ".join(str(p) for p in missing)
        raise RuntimeError(
            f"Stage 1 separation completed but expected stems are missing or empty: {missing_str}"
        )

    return stems
