"""Drums transcription plugin powered by xavriley/ADTOF-pytorch (GM Channel 10)."""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pretty_midi

from core.router import StemTranscriber
from core.types import PipelineConfig, TempoContext

logger = logging.getLogger(__name__)

# ADTOF Frame_RNN outputs 5 drum classes in order: [Kick, Snare, Tom, Hi-Hat, Cymbal].
# Upstream ADTOF LABELS_5 uses 35 for Kick; map 35 -> 36 (GM Bass Drum 1) per project spec.
ADTOF_RAW_LABELS: tuple[int, ...] = (35, 38, 47, 42, 49)
GM_DRUM_PITCH_REMAP: dict[int, int] = {
    35: 36,  # Acoustic Bass Drum -> Bass Drum 1 (GM standard Kick = 36)
    38: 38,  # Acoustic Snare
    47: 47,  # Low-Mid Tom
    42: 42,  # Closed Hi-Hat
    49: 49,  # Crash Cymbal 1
}
VALID_GM_DRUM_PITCHES: frozenset[int] = frozenset(range(35, 82))
DEFAULT_ADTOF_THRESHOLDS: tuple[float, ...] = (0.22, 0.24, 0.32, 0.22, 0.30)
DEFAULT_ADTOF_FPS = 100
DEFAULT_DRUM_NOTE_DURATION_SEC = 0.10
DEFAULT_MIN_HIT_SPACING_SEC = 0.03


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


def _moving_average(x: np.ndarray, win_left: int, win_right: int) -> np.ndarray:
    if win_left <= 0 and win_right <= 0:
        return x
    kernel = np.ones(win_left + 1 + win_right, dtype=np.float32)
    kernel /= float(kernel.size)
    padded = np.pad(x, (win_left, win_right), mode="edge")
    return np.convolve(padded, kernel, mode="valid").astype(np.float32, copy=False)


def _local_maxima(x: np.ndarray, w_left: int, w_right: int) -> np.ndarray:
    if w_left <= 0 and w_right <= 0:
        return x
    size = w_left + 1 + w_right
    padded = np.pad(x, (w_left, w_right), mode="edge")
    windows = np.stack([padded[k : k + len(x)] for k in range(size)], axis=0)
    return windows.max(axis=0)


def pick_drum_peaks(
    activation_1d: np.ndarray,
    *,
    threshold: float,
    fps: int = DEFAULT_ADTOF_FPS,
    pre_avg: float = 0.10,
    post_avg: float = 0.01,
    pre_max: float = 0.02,
    post_max: float = 0.01,
    combine: float = 0.02,
) -> list[tuple[float, float]]:
    """ADTOF-compatible peak picker returning ``(onset_sec, peak_strength)`` tuples."""
    act = np.asarray(activation_1d, dtype=np.float32).reshape(-1)
    if act.size == 0:
        return []

    pre_avg_f = int(round(pre_avg * fps))
    post_avg_f = int(round(post_avg * fps))
    if pre_avg_f > 0 or post_avg_f > 0:
        avg = _moving_average(act, pre_avg_f, post_avg_f)
        proc = np.maximum(0.0, act - avg)
    else:
        proc = act

    pre_max_f = int(round(pre_max * fps))
    post_max_f = int(round(post_max * fps))
    if pre_max_f > 0 or post_max_f > 0:
        window_max = _local_maxima(proc, pre_max_f, post_max_f)
        is_peak = (proc >= window_max) & (proc >= threshold)
    else:
        is_peak = proc >= threshold

    peak_indices = np.where(is_peak)[0]
    if peak_indices.size == 0:
        return []

    combine_frames = max(1, int(round(combine * fps)))
    kept: list[int] = []
    group: list[int] = [int(peak_indices[0])]
    for idx in peak_indices[1:]:
        if int(idx) - group[-1] <= combine_frames:
            group.append(int(idx))
        else:
            kept.append(int(max(group, key=lambda i: proc[i])))
            group = [int(idx)]
    kept.append(int(max(group, key=lambda i: proc[i])))

    return [(i / float(fps), float(act[i])) for i in kept]


def activations_to_gm_drum_instrument(
    activations: np.ndarray,
    *,
    thresholds: Sequence[float] = DEFAULT_ADTOF_THRESHOLDS,
    fps: int = DEFAULT_ADTOF_FPS,
    raw_labels: Sequence[int] = ADTOF_RAW_LABELS,
    pitch_remap: dict[int, int] | None = None,
    note_duration_sec: float = DEFAULT_DRUM_NOTE_DURATION_SEC,
    min_hit_spacing_sec: float = DEFAULT_MIN_HIT_SPACING_SEC,
) -> pretty_midi.Instrument:
    """Convert ADTOF ``[T, 5]`` or ``[1, T, 5]`` activations into GM Channel 10 MIDI."""
    arr = np.asarray(activations, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.shape[1] != len(raw_labels):
        raise ValueError(
            f"Expected ADTOF activations of shape [T, {len(raw_labels)}], got {arr.shape}"
        )

    remap = GM_DRUM_PITCH_REMAP if pitch_remap is None else pitch_remap
    instrument = pretty_midi.Instrument(program=0, is_drum=True, name="drums")

    for class_idx, raw_pitch in enumerate(raw_labels):
        gm_pitch = int(remap.get(int(raw_pitch), int(raw_pitch)))
        if gm_pitch not in VALID_GM_DRUM_PITCHES:
            raise ValueError(
                f"Drum pitch {gm_pitch} is outside valid GM Percussion range (35..81)."
            )

        thr = float(thresholds[class_idx])
        peaks = pick_drum_peaks(arr[:, class_idx], threshold=thr, fps=fps)

        last_time = -1e9
        for onset_sec, strength in peaks:
            if onset_sec - last_time < min_hit_spacing_sec:
                continue
            last_time = onset_sec
            # Scale velocity smoothly from activation confidence into [60, 125]
            norm = float(np.clip((strength - thr) / max(1.0 - thr, 1e-4), 0.0, 1.0))
            velocity = int(round(60 + norm * 65))
            instrument.notes.append(
                pretty_midi.Note(
                    velocity=int(np.clip(velocity, 1, 127)),
                    pitch=gm_pitch,
                    start=float(onset_sec),
                    end=float(onset_sec + note_duration_sec),
                )
            )

    instrument.notes.sort(key=lambda n: (n.start, n.pitch))
    return instrument


def _default_load_features(audio_path: Path) -> Any:
    try:
        from adtof_pytorch import load_audio_for_model
    except ImportError as exc:
        raise ImportError(
            "adtof-pytorch is required for Stage 3 drums transcription. "
            "Run scripts/colab_setup.sh in your Colab GPU environment first."
        ) from exc
    return load_audio_for_model(str(audio_path))


def _default_infer_activations(features: Any, device: str, weights_path: Path | None) -> np.ndarray:
    try:
        import torch
        from adtof_pytorch import (
            calculate_n_bins,
            create_frame_rnn_model,
            get_default_weights_path,
            load_pytorch_weights,
        )
    except ImportError as exc:
        raise ImportError(
            "torch and adtof-pytorch are required for ADTOF drums inference. "
            "Run scripts/colab_setup.sh in your Colab GPU environment first."
        ) from exc

    n_bins = calculate_n_bins()
    model = create_frame_rnn_model(n_bins)
    model.eval()

    resolved_weights = weights_path
    if resolved_weights is None:
        default_w = get_default_weights_path()
        resolved_weights = Path(default_w) if default_w else None

    if resolved_weights is None or not resolved_weights.is_file():
        raise FileNotFoundError(
            "ADTOF-pytorch model weights not found "
            f"(searched path: {str(resolved_weights) if resolved_weights is not None else '<default package data unavailable>'}). "
            "Refusing to run drum transcription with uninitialized weights."
        )

    from transcribers._compat import torch_load_weights_only_false

    with torch_load_weights_only_false():
        model = load_pytorch_weights(model, str(resolved_weights), strict=False)

    model.to(device)
    try:
        x = features.to(device) if hasattr(features, "to") else torch.as_tensor(features, device=device)
        with torch.inference_mode():
            pred = model(x).detach().cpu().numpy()
    finally:
        del model
    return np.asarray(pred, dtype=np.float32)


class DrumsAdtofTranscriber(StemTranscriber):
    """Drum stem transcription plugin using pure-PyTorch ADTOF Frame_RNN."""

    stem_name: ClassVar[str] = "drums"
    uses_gpu: ClassVar[bool] = True

    def __init__(
        self,
        *,
        thresholds: Sequence[float] = DEFAULT_ADTOF_THRESHOLDS,
        fps: int = DEFAULT_ADTOF_FPS,
        note_duration_sec: float = DEFAULT_DRUM_NOTE_DURATION_SEC,
        weights_path: Path | None = None,
        feature_loader: Callable[[Path], Any] | None = None,
        activation_infer_fn: Callable[[Any, str, Path | None], np.ndarray] | None = None,
    ) -> None:
        self.thresholds = tuple(float(t) for t in thresholds)
        self.fps = int(fps)
        self.note_duration_sec = float(note_duration_sec)
        self.weights_path = Path(weights_path) if weights_path is not None else None
        self._feature_loader = feature_loader or _default_load_features
        self._activation_infer_fn = activation_infer_fn or _default_infer_activations

    def preprocess(
        self,
        audio_path: Path,
        tempo_ctx: TempoContext,
        config: PipelineConfig,
    ) -> Any:
        logger.info("[drums] Extracting ADTOF spectrogram features from %s", audio_path)
        return self._feature_loader(Path(audio_path))

    def transcribe_gpu(
        self,
        prepared_input: Any,
        tempo_ctx: TempoContext,
        config: PipelineConfig,
    ) -> np.ndarray:
        device = _select_device()
        logger.info("[drums] Running ADTOF-pytorch inference on device=%s", device)
        return self._activation_infer_fn(prepared_input, device, self.weights_path)

    def postprocess(
        self,
        raw_output: np.ndarray,
        tempo_ctx: TempoContext,
        config: PipelineConfig,
    ) -> pretty_midi.Instrument:
        instrument = activations_to_gm_drum_instrument(
            raw_output,
            thresholds=self.thresholds,
            fps=self.fps,
            note_duration_sec=self.note_duration_sec,
        )
        logger.info(
            "[drums] Postprocessed %d GM Channel 10 drum hits (pitches=%s)",
            len(instrument.notes),
            sorted({n.pitch for n in instrument.notes}),
        )
        return instrument
