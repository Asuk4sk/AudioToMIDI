"""Stage 1: Two-stage cascade source separation & 5-stem Google Drive cache."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from core.router import release_gpu_memory
from core.types import PipelineConfig, StemPaths

logger = logging.getLogger(__name__)

CACHE_META_FILENAME = "cache_meta.json"
CACHE_META_SCHEMA_VERSION = 2
_HASH_CHUNK_BYTES = 1024 * 1024  # 1 MiB streaming chunks for full-file SHA-256

# Ordered so "instrumental" / "(No Vocals)" is ALWAYS checked before "vocals".
_ALL_KNOWN_STEMS: tuple[str, ...] = (
    "instrumental",
    "vocals",
    "drums",
    "bass",
    "other",
)

_STEM_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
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


def classify_stem_filename(
    path: Path,
    expected_stems: Sequence[str],
    *,
    source_stem: str | None = None,
    model_name: str | None = None,
) -> str | None:
    """Classify an audio-separator output filename into one of ``expected_stems``.

    Upstream ``audio-separator`` formats filenames as
    ``{sanitized_audio_base}_({sanitized_stem_name})_{sanitized_model_name}.wav``.
    To avoid misclassifying parenthesized text inside the original song title (e.g.
    ``demo (Instrumental)_(Vocals)_bs_roformer.wav``), we strip any matching source-stem
    prefix and model-name suffix when provided, and select the RIGHTMOST parenthesized
    stem tag across all known stem types. If that explicit tag belongs to a stem NOT in
    ``expected_stems`` (e.g. ``(Instrumental)`` during Karaoke), we return ``None``
    immediately without falling back to filename-prefix matching.
    """
    name = path.name
    stem_text = path.stem

    if source_stem:
        # Strip exact source stem prefix (case-insensitive) plus delimiter if present.
        if stem_text.lower().startswith(source_stem.lower()):
            remainder = stem_text[len(source_stem) :].lstrip("_- ")
            if remainder:
                stem_text = remainder

    if model_name:
        model_stem = Path(model_name).stem
        if model_stem and stem_text.lower().endswith(model_stem.lower()):
            remainder = stem_text[: -len(model_stem)].rstrip("_- ")
            if remainder:
                stem_text = remainder

    expected_set = set(expected_stems)

    # First pass: locate the RIGHTMOST parenthesized UVR tag across all known stems.
    best_match: tuple[int, int, str] | None = None  # (start_pos, -priority, stem)
    for priority, stem in enumerate(_ALL_KNOWN_STEMS):
        paren_pat = _STEM_PATTERNS[stem][0]
        for match in paren_pat.finditer(stem_text):
            candidate = (match.start(), -priority, stem)
            if best_match is None or candidate > best_match:
                best_match = candidate

    if best_match is not None:
        matched_stem = best_match[2]
        return matched_stem if matched_stem in expected_set else None

    # Second pass: fallback word-boundary matching only when no parenthesized tag exists.
    fallback_target = stem_text if stem_text else name
    for stem in _ALL_KNOWN_STEMS:
        patterns = _STEM_PATTERNS[stem]
        for pat in patterns[1:]:
            if pat.search(fallback_target):
                return stem if stem in expected_set else None
    return None


def map_separated_files(
    raw_paths: Sequence[str | Path],
    work_dir: Path,
    expected_stems: Sequence[str],
    *,
    source_stem: str | None = None,
    model_name: str | None = None,
) -> dict[str, Path]:
    """Map raw files produced by an audio-separator pass to canonical stem keys."""
    mapped: dict[str, Path] = {}
    resolved = [_resolve_output_path(p, work_dir) for p in raw_paths]

    for path in resolved:
        stem = classify_stem_filename(
            path,
            expected_stems,
            source_stem=source_stem,
            model_name=model_name,
        )
        if stem is not None and stem not in mapped:
            mapped[stem] = path

    missing = [s for s in expected_stems if s not in mapped]
    if missing:
        found_names = [p.name for p in resolved]
        raise RuntimeError(
            f"Could not map expected stems {missing!r} from audio-separator outputs {found_names!r}."
        )
    return mapped


def compute_audio_fingerprint(audio_path: Path) -> dict[str, Any] | None:
    """Compute a full-file streaming SHA-256 content fingerprint for an input audio file."""
    path = Path(audio_path)
    if not path.is_file():
        return None

    size = path.stat().st_size
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)

    return {
        "size_bytes": size,
        "sha256": hasher.hexdigest(),
    }


def build_cache_metadata(config: PipelineConfig) -> dict[str, Any]:
    """Build cache validation metadata describing source audio and separation params."""
    return {
        "schema_version": CACHE_META_SCHEMA_VERSION,
        "input_name": config.input_path.name,
        "input_path": str(config.input_path),
        "input_fingerprint": compute_audio_fingerprint(config.input_path),
        "karaoke": bool(config.karaoke),
        "vocal_model": config.vocal_model,
        "karaoke_model": config.karaoke_model if config.karaoke else None,
        "demucs_model": config.demucs_model,
    }


def _cache_meta_path(cache_song_dir: Path) -> Path:
    return Path(cache_song_dir) / CACHE_META_FILENAME


def _write_cache_metadata(cache_song_dir: Path, metadata: dict[str, Any]) -> Path:
    target = _cache_meta_path(cache_song_dir)
    tmp_target = target.with_suffix(".json.tmp")
    tmp_target.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_target, target)
    return target


def _load_cache_metadata(cache_song_dir: Path) -> dict[str, Any] | None:
    meta_path = _cache_meta_path(cache_song_dir)
    if not meta_path.is_file():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception as exc:
        logger.warning("Failed to read %s (%s); treating cache metadata as invalid.", meta_path, exc)
        return None


def cache_mismatch_reasons(config: PipelineConfig, cached_meta: dict[str, Any] | None) -> list[str]:
    """Compare cached separation metadata against current config and input audio."""
    if cached_meta is None:
        return ["missing cache_meta.json"]

    expected = build_cache_metadata(config)
    reasons: list[str] = []

    for field in ("karaoke", "vocal_model", "karaoke_model", "demucs_model"):
        if cached_meta.get(field) != expected.get(field):
            reasons.append(
                f"{field} changed ({cached_meta.get(field)!r} -> {expected.get(field)!r})"
            )

    expected_fp = expected["input_fingerprint"]
    cached_fp = cached_meta.get("input_fingerprint")
    if expected_fp is not None:
        if cached_fp != expected_fp:
            reasons.append("source audio content fingerprint changed")
    elif cached_fp is not None:
        reasons.append("source audio fingerprint unavailable for comparison")
    elif cached_meta.get("input_path") != expected["input_path"]:
        reasons.append(
            f"input_path changed ({cached_meta.get('input_path')!r} -> {expected['input_path']!r})"
        )

    return reasons


def _move_non_empty(src: Path, dst: Path) -> Path:
    if not src.is_file() or src.stat().st_size == 0:
        raise RuntimeError(f"Separated stem file is missing or empty: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    shutil.move(str(src), str(dst))
    return dst


def _publish_staged_stems(
    staged_stems: StemPaths,
    target_stems: StemPaths,
    metadata: dict[str, Any],
) -> StemPaths:
    """Atomically validate and publish a complete 5-stem batch into the cache directory."""
    missing = staged_stems.missing_or_empty()
    if missing:
        missing_str = ", ".join(str(p) for p in missing)
        raise RuntimeError(
            f"Staged separation outputs are incomplete or empty before publish: {missing_str}"
        )

    target_dir = target_stems.vocals.parent
    target_dir.mkdir(parents=True, exist_ok=True)

    # Remove stale metadata before swapping files so an interrupted publish never looks valid.
    meta_path = _cache_meta_path(target_dir)
    if meta_path.exists():
        meta_path.unlink()

    for stem_name, src_path in staged_stems.as_dict().items():
        dst_path = target_stems.get(stem_name)
        os.replace(src_path, dst_path)

    _write_cache_metadata(target_dir, metadata)
    return target_stems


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
    """Execute two-stage cascade source separation and atomically publish 5 standard WAV stems.

    All intermediate and final stems are produced inside ``_tmp_separation/staging`` first.
    Only after all 5 stems exist and are non-empty are they published together into
    ``cache_stems/<song_name>/`` alongside ``cache_meta.json``, ensuring a mid-stage failure
    never leaves mixed old/new stems in the cache.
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

    staging_dir = tmp_root / "staging"
    staged_stems = StemPaths.from_cache_dir(staging_dir)

    try:
        # Stage 1a: Primary vocal / instrumental split (BS-RoFormer) -> staging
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
            source_stem=input_audio.stem,
            model_name=config.vocal_model,
        )
        _move_non_empty(stage1a_map["vocals"], staged_stems.vocals)
        _move_non_empty(stage1a_map["instrumental"], staged_stems.instrumental)

        # Optional Stage 1a-karaoke: Strip backing harmonies from staged vocals.wav
        if config.karaoke:
            karaoke_dir = tmp_root / "stage1a_karaoke"
            karaoke_files = _run_separator_pass(
                input_audio=staged_stems.vocals,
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
                source_stem=staged_stems.vocals.stem,
                model_name=config.karaoke_model,
            )
            _move_non_empty(karaoke_map["vocals"], staged_stems.vocals)
            logger.info("Applied --karaoke lead-vocal isolation to staged vocals.wav")

        # Stage 1b: Split vocal-stripped staged instrumental.wav via htdemucs_ft
        stage1b_dir = tmp_root / "stage1b_htdemucs_ft"
        stage1b_files = _run_separator_pass(
            input_audio=staged_stems.instrumental,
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
            source_stem=staged_stems.instrumental.stem,
            model_name=config.demucs_model,
        )
        _move_non_empty(stage1b_map["drums"], staged_stems.drums)
        _move_non_empty(stage1b_map["bass"], staged_stems.bass)
        _move_non_empty(stage1b_map["other"], staged_stems.other)

        # Publish all 5 validated stems + cache metadata together
        metadata = build_cache_metadata(config)
        _publish_staged_stems(staged_stems, target_stems, metadata)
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
      ``FileNotFoundError`` if any of the 5 WAV files is missing or empty. Logs a
      warning if ``cache_meta.json`` is missing or mismatched, while honoring the
      explicit override.
    - Without ``--skip-sep`` and without ``--force-sep``: automatically reuses cache
      only when all 5 WAVs are non-empty AND ``cache_meta.json`` matches the current
      source audio fingerprint and separation parameters.
    - Whenever separation runs, GPU memory reclamation is forced in ``finally`` before
      downstream stages start.
    """
    cached = StemPaths.from_cache_dir(config.resolved_cache_dir)
    cached_meta = _load_cache_metadata(config.resolved_cache_dir)

    if config.skip_sep:
        missing = cached.missing_or_empty()
        if missing:
            missing_str = ", ".join(str(p) for p in missing)
            raise FileNotFoundError(
                f"--skip-sep specified, but stem cache is incomplete or empty: {missing_str}"
            )
        mismatches = cache_mismatch_reasons(config, cached_meta)
        if mismatches:
            logger.warning(
                "Reusing cached stems due to explicit --skip-sep despite metadata mismatch: %s",
                "; ".join(mismatches),
            )
        logger.info("Skipping Stage 1 separation (--skip-sep); reusing %s", config.resolved_cache_dir)
        return cached

    if not config.force_sep and cached.all_exist_and_non_empty():
        mismatches = cache_mismatch_reasons(config, cached_meta)
        if not mismatches:
            logger.info(
                "Found verified 5-stem cache at %s; reusing cached WAVs (pass --force-sep to recompute).",
                config.resolved_cache_dir,
            )
            return cached
        logger.info(
            "Existing stem cache at %s invalidated (%s); re-running separation.",
            config.resolved_cache_dir,
            "; ".join(mismatches),
        )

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

    # Persist metadata for custom separator_fn runs too (run_cascade_separation already writes it).
    if separator_fn is not None:
        _write_cache_metadata(stems.vocals.parent, build_cache_metadata(config))

    return stems
