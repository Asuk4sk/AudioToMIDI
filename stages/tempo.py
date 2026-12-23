"""Stage 2: Global tempo, beat, and downbeat extraction via CPJKU/beat_this."""

from __future__ import annotations

import logging
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from core.router import release_gpu_memory
from core.types import PipelineConfig, TempoContext

logger = logging.getLogger(__name__)

_FORBIDDEN_TEMPO_STEMS = frozenset({"vocals", "vocal"})
_MIN_BEAT_INTERVAL_SEC = 0.20  # 300 BPM upper bound
_MAX_BEAT_INTERVAL_SEC = 2.00  # 30 BPM lower bound
_DEFAULT_FALLBACK_BPM = 120.0
_VALID_BEATS_PER_BAR = frozenset({2, 3, 4, 5, 6, 7})


def validate_tempo_source(audio_path: Path) -> None:
    """Enforce that tempo/downbeat detection never runs on a vocals-only stem."""
    path = Path(audio_path)
    if path.stem.lower() in _FORBIDDEN_TEMPO_STEMS:
        raise ValueError(
            f"Refusing to extract tempo from vocals-only stem ({path}). "
            "Tempo and downbeats must be extracted from the original mix or instrumental.wav."
        )


def estimate_bpm_from_beats(beats: Sequence[float]) -> float:
    """Compute a robust global BPM from beat timestamps using median inter-beat interval."""
    clean = sorted(float(t) for t in beats if np.isfinite(t) and float(t) >= 0.0)
    if len(clean) < 2:
        logger.warning(
            "Fewer than 2 valid beat timestamps detected (%d); falling back to %.1f BPM.",
            len(clean),
            _DEFAULT_FALLBACK_BPM,
        )
        return _DEFAULT_FALLBACK_BPM

    intervals = np.diff(np.asarray(clean, dtype=np.float64))
    valid = intervals[
        (intervals >= _MIN_BEAT_INTERVAL_SEC) & (intervals <= _MAX_BEAT_INTERVAL_SEC)
    ]
    if len(valid) == 0:
        positive = intervals[intervals > 0]
        if len(positive) == 0:
            return _DEFAULT_FALLBACK_BPM
        valid = positive

    median_ibi = float(np.median(valid))
    return round(60.0 / median_ibi, 2)


def estimate_time_signature(
    beats: Sequence[float],
    downbeats: Sequence[float],
) -> tuple[int, int]:
    """Infer time signature numerator (beats per bar) from consecutive downbeat spans."""
    clean_beats = np.asarray(
        sorted(float(t) for t in beats if np.isfinite(t) and float(t) >= 0.0),
        dtype=np.float64,
    )
    clean_downbeats = np.asarray(
        sorted(float(t) for t in downbeats if np.isfinite(t) and float(t) >= 0.0),
        dtype=np.float64,
    )
    if len(clean_beats) < 2 or len(clean_downbeats) < 2:
        return (4, 4)

    beat_diffs = np.diff(clean_beats)
    positive_diffs = beat_diffs[beat_diffs > 0]
    median_ibi = float(np.median(positive_diffs)) if len(positive_diffs) > 0 else 0.5
    tol = min(0.08, 0.25 * median_ibi)

    counts: list[int] = []
    for d0, d1 in zip(clean_downbeats[:-1], clean_downbeats[1:]):
        if d1 <= d0:
            continue
        in_bar = int(
            np.sum((clean_beats >= d0 - tol) & (clean_beats < d1 - tol))
        )
        if in_bar in _VALID_BEATS_PER_BAR:
            counts.append(in_bar)

    if not counts:
        return (4, 4)

    most_common_beats_per_bar = Counter(counts).most_common(1)[0][0]
    return (int(most_common_beats_per_bar), 4)


def _select_device() -> str:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        try:
            import torch as torch_mod  # type: ignore[no-redef]
        except ImportError:
            return "cpu"
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is not None and callable(getattr(cuda, "is_available", None)) and cuda.is_available():
        return "cuda"
    return "cpu"


def _configure_torch_hub_dir(config: PipelineConfig) -> None:
    """Ensure PyTorch hub caches Beat This! checkpoints inside Google Drive TORCH_HOME."""
    config.model_paths.ensure_dirs()
    config.model_paths.apply_env_vars()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        hub = getattr(torch_mod, "hub", None)
        set_dir = getattr(hub, "set_dir", None)
        if callable(set_dir):
            set_dir(str(config.model_paths.torch / "hub"))


def _create_beat_this_predictor(checkpoint_path: str, device: str) -> Any:
    try:
        from beat_this.inference import File2Beats
    except ImportError as exc:
        raise ImportError(
            "beat_this is required for Stage 2 tempo extraction. "
            "Run scripts/colab_setup.sh in your Colab GPU environment first."
        ) from exc
    return File2Beats(checkpoint_path=checkpoint_path, device=device, dbn=False)


def run_beat_this(
    audio_path: Path,
    config: PipelineConfig,
    *,
    predictor_factory: Callable[[str, str], Any] | None = None,
    memory_cleanup_hook: Callable[[], None] | None = None,
) -> TempoContext:
    """Run CPJKU/beat_this on ``audio_path`` and return a normalized ``TempoContext``."""
    source = Path(audio_path)
    validate_tempo_source(source)
    if not source.is_file() or source.stat().st_size == 0:
        raise FileNotFoundError(f"Tempo reference audio not found or empty: {source}")

    _configure_torch_hub_dir(config)
    device = _select_device()
    factory = predictor_factory or _create_beat_this_predictor

    predictor: Any = None
    try:
        logger.info(
            "Loading Beat This! checkpoint=%s on device=%s (TORCH_HOME=%s)",
            config.beat_this_checkpoint,
            device,
            config.model_paths.torch,
        )
        predictor = factory(config.beat_this_checkpoint, device)
        raw_beats, raw_downbeats = predictor(str(source))
    finally:
        if predictor is not None:
            del predictor
        release_gpu_memory(memory_cleanup_hook)
        logger.info("Released GPU memory after Beat This! inference.")

    beats = sorted(
        float(t) for t in np.asarray(raw_beats, dtype=np.float64).ravel()
        if np.isfinite(t) and float(t) >= 0.0
    )
    downbeats = sorted(
        float(t) for t in np.asarray(raw_downbeats, dtype=np.float64).ravel()
        if np.isfinite(t) and float(t) >= 0.0
    )
    bpm = estimate_bpm_from_beats(beats)
    time_signature = estimate_time_signature(beats, downbeats)

    tempo_ctx = TempoContext(
        bpm=bpm,
        beats=beats,
        downbeats=downbeats,
        time_signature=time_signature,
        source_audio=source,
    )
    tempo_ctx.save_json(config.resolved_tempo_cache_path)
    logger.info(
        "Extracted TempoContext: bpm=%.2f, time_signature=%d/%d, beats=%d, downbeats=%d (saved to %s)",
        tempo_ctx.bpm,
        tempo_ctx.time_signature[0],
        tempo_ctx.time_signature[1],
        len(tempo_ctx.beats),
        len(tempo_ctx.downbeats),
        config.resolved_tempo_cache_path,
    )
    return tempo_ctx


def extract_tempo(
    audio_path: Path,
    config: PipelineConfig,
    *,
    tempo_fn: Callable[[Path, PipelineConfig], TempoContext] | None = None,
    memory_cleanup_hook: Callable[[], None] | None = None,
) -> TempoContext:
    """Validate audio source and extract shared TempoContext for downstream stages."""
    source = Path(audio_path)
    validate_tempo_source(source)
    logger.info("Extracting global tempo and downbeats from %s", source)
    if tempo_fn is not None:
        tempo_ctx = tempo_fn(source, config)
    else:
        tempo_ctx = run_beat_this(
            source,
            config,
            memory_cleanup_hook=memory_cleanup_hook,
        )
    if tempo_ctx.source_audio is None:
        tempo_ctx.source_audio = source
    return tempo_ctx
