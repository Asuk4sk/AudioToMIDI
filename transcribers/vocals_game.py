"""Vocals transcription plugin powered by openvpi/GAME (v1.0.3 ONNX Runtime)."""

from __future__ import annotations

import json
import logging
import shutil
import urllib.request
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pretty_midi

from core.router import StemTranscriber
from core.types import PipelineConfig, TempoContext

logger = logging.getLogger(__name__)

GAME_RELEASE_URLS: dict[str, str] = {
    "large": "https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-large-onnx.zip",
    "medium": "https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-medium-onnx.zip",
    "small": "https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-small-onnx.zip",
}
REQUIRED_GAME_FILES: tuple[str, ...] = (
    "config.json",
    "encoder.onnx",
    "segmenter.onnx",
    "estimator.onnx",
    "dur2bd.onnx",
    "bd2dur.onnx",
)

MIN_VOCAL_NOTE_DURATION_SEC = 0.05  # Project rule: prune fragments shorter than 50ms
MIN_VOCAL_MIDI_PITCH = 36  # C2
MAX_VOCAL_MIDI_PITCH = 96  # C7


@dataclass(frozen=True)
class RawVocalNote:
    """Raw note prediction emitted by GAME before postprocessing."""

    start: float
    end: float
    pitch_semitone: float
    velocity: int = 96


def _find_game_bundle_dir(base_dir: Path, *, recursive: bool = True) -> Path | None:
    """Locate the directory containing GAME's config.json and 5 ONNX files."""
    if all((base_dir / name).is_file() for name in REQUIRED_GAME_FILES):
        return base_dir
    if recursive and base_dir.is_dir():
        for candidate in sorted(base_dir.rglob("config.json")):
            parent = candidate.parent
            if all((parent / name).is_file() for name in REQUIRED_GAME_FILES):
                return parent
    return None


def ensure_game_onnx_model(
    game_model_dir: Path,
    *,
    variant: str = "large",
    explicit_model_dir: Path | None = None,
    download_fn: Callable[[str, Path], None] | None = None,
) -> Path:
    """Ensure the GAME v1.0.3 ONNX bundle is cached inside Google Drive ``models/game/``.

    When ``explicit_model_dir`` is given, loads strictly from that user-specified path
    without falling back to downloads. Otherwise searches strictly inside the requested
    variant directory ``models/game/GAME-1.0.3-{variant}-onnx`` so flat or sibling models
    of a different variant are never misidentified.
    """
    if explicit_model_dir is not None:
        resolved = _find_game_bundle_dir(Path(explicit_model_dir), recursive=True)
        if resolved is None:
            raise FileNotFoundError(
                f"Explicit GAME ONNX model directory {explicit_model_dir} is missing "
                f"required files: {REQUIRED_GAME_FILES}"
            )
        return resolved

    if variant not in GAME_RELEASE_URLS:
        raise ValueError(
            f"Unsupported GAME variant {variant!r}. Choose from {tuple(GAME_RELEASE_URLS)}."
        )

    bundle_root = Path(game_model_dir) / f"GAME-1.0.3-{variant}-onnx"
    existing = _find_game_bundle_dir(bundle_root, recursive=True)
    if existing is not None:
        return existing

    bundle_root.mkdir(parents=True, exist_ok=True)
    url = GAME_RELEASE_URLS[variant]
    zip_path = bundle_root / f"GAME-1.0.3-{variant}-onnx.zip.tmp"

    logger.info("Downloading openvpi/GAME (%s) ONNX bundle to %s ...", variant, bundle_root)
    try:
        if download_fn is not None:
            download_fn(url, zip_path)
        else:
            urllib.request.urlretrieve(url, str(zip_path))

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(bundle_root)
    finally:
        if zip_path.exists():
            zip_path.unlink()

    found = _find_game_bundle_dir(bundle_root)
    if found is None:
        shutil.rmtree(bundle_root, ignore_errors=True)
        raise RuntimeError(
            f"Extracted GAME archive at {bundle_root} is missing required files: {REQUIRED_GAME_FILES}"
        )
    logger.info("Cached openvpi/GAME ONNX model at %s", found)
    return found


def resolve_language_id(lang: str, lang_map: dict[str, int] | None) -> int:
    """Resolve CLI language code (zh/ja/en/yue) to GAME's integer language ID."""
    if not lang_map:
        return 0
    key = lang.strip().lower()
    if key in lang_map:
        return int(lang_map[key])
    # Cantonese fallback to Chinese if model map only exposes zh
    if key == "yue" and "zh" in lang_map:
        return int(lang_map["zh"])
    return 0


def slice_waveform_for_game(
    waveform: np.ndarray,
    sr: int,
    *,
    max_chunk_sec: float = 25.0,
    min_silence_sec: float = 0.25,
    silence_db: float = -45.0,
) -> list[tuple[float, np.ndarray]]:
    """Split a long vocal track into manageable chunks at low-energy boundaries.

    Returns a list of ``(offset_seconds, chunk_float32)`` tuples, skipping pure
    silence chunks so long full songs run smoothly without OOM.
    """
    wave = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if wave.size == 0 or sr <= 0:
        return []

    peak = float(np.max(np.abs(wave)))
    if peak < 1e-6:
        return []

    max_samples = max(int(round(max_chunk_sec * sr)), sr)
    hop = max(int(round(0.01 * sr)), 1)  # 10ms RMS frame
    silence_amp = peak * (10.0 ** (silence_db / 20.0))

    # Compute 10ms frame RMS profile
    n_frames = max(1, int(np.ceil(wave.size / hop)))
    padded = np.pad(wave, (0, n_frames * hop - wave.size))
    rms = np.sqrt(np.mean(padded.reshape(n_frames, hop) ** 2, axis=1))
    is_silent = rms < silence_amp

    min_sil_frames = max(1, int(round(min_silence_sec * sr / hop)))

    # Identify active (non-silent) spans separated by silences >= min_silence_sec
    spans: list[tuple[int, int]] = []
    in_active = False
    seg_start = 0
    sil_run = 0

    for idx, silent in enumerate(is_silent):
        if not silent:
            if not in_active:
                seg_start = max(0, idx - 2) * hop
                in_active = True
            sil_run = 0
        elif in_active:
            sil_run += 1
            if sil_run >= min_sil_frames:
                seg_end = min(wave.size, (idx - sil_run + 3) * hop)
                if seg_end > seg_start:
                    spans.append((seg_start, seg_end))
                in_active = False
                sil_run = 0

    if in_active:
        spans.append((seg_start, wave.size))

    # Sub-split any active span longer than max_chunk_sec at local RMS minima
    chunks: list[tuple[float, np.ndarray]] = []
    for start, end in spans:
        cur = start
        while cur < end:
            if end - cur <= max_samples:
                chunk = wave[cur:end]
                if chunk.size >= int(0.05 * sr):
                    chunks.append((cur / float(sr), chunk))
                break

            # Search the second half of [cur, cur + max_samples] for quietest split frame
            search_lo = cur + int(0.55 * max_samples)
            search_hi = min(end, cur + max_samples)
            f_lo = min(n_frames - 1, search_lo // hop)
            f_hi = min(n_frames, max(f_lo + 1, search_hi // hop))
            best_frame = f_lo + int(np.argmin(rms[f_lo:f_hi]))
            split_pos = min(end, max(cur + hop, best_frame * hop))

            chunk = wave[cur:split_pos]
            if chunk.size >= int(0.05 * sr):
                chunks.append((cur / float(sr), chunk))
            cur = split_pos

    return chunks


def _load_mono_audio(audio_path: Path, target_sr: int) -> np.ndarray:
    """Load audio as mono float32 resampled to ``target_sr``."""
    try:
        import soundfile as sf

        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        mono = np.mean(data, axis=1, dtype=np.float32)
        if sr != target_sr:
            try:
                import soxr

                mono = soxr.resample(mono, sr, target_sr).astype(np.float32)
            except ImportError:
                import librosa

                mono = librosa.resample(mono, orig_sr=sr, target_sr=target_sr).astype(
                    np.float32
                )
        return mono
    except ImportError:
        import librosa

        mono, _ = librosa.load(str(audio_path), sr=target_sr, mono=True)
        return np.asarray(mono, dtype=np.float32)


def _create_ort_session(onnx_path: Path, providers: Sequence[str]) -> Any:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "onnxruntime / onnxruntime-gpu is required for openvpi/GAME vocals transcription. "
            "Run scripts/colab_setup.sh in your Colab GPU environment first."
        ) from exc

    available = set(ort.get_available_providers())
    selected = [p for p in providers if p in available] or list(available)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3  # Suppress benign CUDA memcpy info/warning spam
    try:
        session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=selected)
        logger.debug("Loaded ONNX %s with providers=%s", onnx_path.name, session.get_providers())
        return session
    except Exception as exc:
        if "CPUExecutionProvider" in available and selected != ["CPUExecutionProvider"]:
            logger.warning(
                "ONNX session for %s failed with providers=%s (%s); falling back to CPUExecutionProvider.",
                onnx_path.name,
                selected,
                exc,
            )
            return ort.InferenceSession(
                str(onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
        raise


def clean_vocal_notes(
    raw_notes: Sequence[RawVocalNote],
    *,
    min_duration_sec: float = MIN_VOCAL_NOTE_DURATION_SEC,
    min_pitch: int = MIN_VOCAL_MIDI_PITCH,
    max_pitch: int = MAX_VOCAL_MIDI_PITCH,
) -> list[pretty_midi.Note]:
    """Postprocess raw vocal notes: filter <50ms fragments and enforce strict monophony.

    Expressive micro-timing is intentionally preserved (no quantization here).
    """
    candidates: list[pretty_midi.Note] = []
    for item in raw_notes:
        if not (np.isfinite(item.start) and np.isfinite(item.end) and np.isfinite(item.pitch_semitone)):
            continue
        start = max(0.0, float(item.start))
        end = float(item.end)
        if end - start < min_duration_sec:
            continue
        midi_pitch = int(round(float(item.pitch_semitone)))
        if midi_pitch < min_pitch or midi_pitch > max_pitch:
            continue
        vel = int(np.clip(item.velocity, 1, 127))
        candidates.append(
            pretty_midi.Note(velocity=vel, pitch=midi_pitch, start=start, end=end)
        )

    candidates.sort(key=lambda n: (n.start, n.end, n.pitch))

    monophonic: list[pretty_midi.Note] = []
    for note in candidates:
        if monophonic:
            prev = monophonic[-1]
            if note.start < prev.end:
                # Trim overlapping tail of previous note to maintain strict monophony
                prev.end = note.start
                if prev.end - prev.start < min_duration_sec:
                    monophonic.pop()
        if note.end - note.start >= min_duration_sec:
            monophonic.append(note)

    return monophonic


class VocalsGameTranscriber(StemTranscriber):
    """Singing voice transcription plugin using openvpi/GAME v1.0.3 ONNX models."""

    stem_name: ClassVar[str] = "vocals"
    uses_gpu: ClassVar[bool] = True

    def __init__(
        self,
        *,
        variant: str = "large",
        model_dir: Path | None = None,
        d3pm_nsteps: int = 8,
        seg_threshold: float = 0.2,
        seg_radius: int = 2,
        est_threshold: float = 0.2,
        min_note_duration_sec: float = MIN_VOCAL_NOTE_DURATION_SEC,
        program: int = 52,
        audio_loader: Callable[[Path, int], np.ndarray] | None = None,
        session_factory: Callable[[Path, Sequence[str]], Any] | None = None,
        model_ensurer: Callable[[Path, str], Path] | None = None,
    ) -> None:
        self.variant = variant
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self.d3pm_nsteps = max(1, int(d3pm_nsteps))
        self.seg_threshold = float(seg_threshold)
        self.seg_radius = int(seg_radius)
        self.est_threshold = float(est_threshold)
        self.min_note_duration_sec = float(min_note_duration_sec)
        self.program = int(program)
        self._audio_loader = audio_loader or _load_mono_audio
        self._session_factory = session_factory or _create_ort_session
        self._model_ensurer = model_ensurer
        self._sessions: dict[str, Any] = {}

    def _ensure_model(self, config: PipelineConfig) -> Path:
        if self._model_ensurer is not None:
            return self._model_ensurer(config.model_paths.game, self.variant)
        return ensure_game_onnx_model(
            config.model_paths.game,
            variant=self.variant,
            explicit_model_dir=self.model_dir,
        )

    def preprocess(
        self,
        audio_path: Path,
        tempo_ctx: TempoContext,
        config: PipelineConfig,
    ) -> dict[str, Any]:
        model_dir = self._ensure_model(config)
        game_cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        sr = int(game_cfg.get("samplerate", 44100))

        waveform = self._audio_loader(Path(audio_path), sr)
        chunks = slice_waveform_for_game(waveform, sr)
        logger.info(
            "[vocals] Prepared %d vocal chunk(s) at %d Hz from %s",
            len(chunks),
            sr,
            audio_path,
        )
        return {
            "model_dir": model_dir,
            "game_cfg": game_cfg,
            "samplerate": sr,
            "chunks": chunks,
        }

    def _load_sessions(self, model_dir: Path) -> dict[str, Any]:
        providers = ("CUDAExecutionProvider", "CPUExecutionProvider")
        self._sessions = {
            "encoder": self._session_factory(model_dir / "encoder.onnx", providers),
            "segmenter": self._session_factory(model_dir / "segmenter.onnx", providers),
            "estimator": self._session_factory(model_dir / "estimator.onnx", providers),
            "bd2dur": self._session_factory(model_dir / "bd2dur.onnx", providers),
        }
        return self._sessions

    def _infer_chunk(
        self,
        sessions: dict[str, Any],
        game_cfg: dict[str, Any],
        chunk: np.ndarray,
        sr: int,
        offset_sec: float,
        lang: str,
    ) -> list[RawVocalNote]:
        waveform = np.asarray(chunk, dtype=np.float32)[None, :]  # [1, L]
        dur_val = float(chunk.shape[0]) / float(sr)
        duration = np.array([dur_val], dtype=np.float32)  # [1]

        # 1. Encoder: waveform -> (x_seg, x_est, maskT)
        x_seg, x_est, mask_t = sessions["encoder"].run(
            None,
            {"waveform": waveform, "duration": duration},
        )
        mask_t = np.asarray(mask_t, dtype=np.bool_)
        if mask_t.size == 0 or not np.any(mask_t):
            return []

        # 2. Without pre-defined word boundaries, format_boundaries([duration], T) is all-False.
        # Constructing it directly avoids invoking dur2bd.onnx with a zero-length slice axis (N=1).
        known_boundaries = np.zeros_like(mask_t, dtype=np.bool_)

        # 3. Segmenter: optional D3PM loop + optional language conditioning
        seg_sess = sessions["segmenter"]
        seg_input_names = {inp.name for inp in seg_sess.get_inputs()}
        use_loop = bool(game_cfg.get("loop", True)) and "t" in seg_input_names
        lang_id = resolve_language_id(lang, game_cfg.get("languages"))

        seg_threshold = np.array(self.seg_threshold, dtype=np.float32)
        seg_radius = np.array(self.seg_radius, dtype=np.int64)

        boundaries = known_boundaries
        t_schedule = (
            [i / float(self.d3pm_nsteps) for i in range(self.d3pm_nsteps)]
            if use_loop
            else [None]
        )

        for ti in t_schedule:
            feeds: dict[str, Any] = {
                "x_seg": x_seg,
                "known_boundaries": known_boundaries,
                "maskT": mask_t,
                "threshold": seg_threshold,
                "radius": seg_radius,
            }
            if "language" in seg_input_names:
                feeds["language"] = np.array([lang_id], dtype=np.int64)
            if "prev_boundaries" in seg_input_names:
                feeds["prev_boundaries"] = boundaries
            if ti is not None and "t" in seg_input_names:
                feeds["t"] = np.array([ti], dtype=np.float32)
            (boundaries,) = seg_sess.run(None, feeds)
            boundaries = np.asarray(boundaries, dtype=np.bool_)

        # 4. Convert boundaries -> note durations and note mask
        durations_out, mask_n = sessions["bd2dur"].run(
            None,
            {"boundaries": boundaries, "maskT": mask_t},
        )
        mask_n = np.asarray(mask_n, dtype=np.bool_)
        if mask_n.ndim < 2 or mask_n.shape[1] == 0 or not np.any(mask_n):
            return []

        # 5. Estimator: note presence flags and floating-point semitone scores
        presence, scores = sessions["estimator"].run(
            None,
            {
                "x_est": x_est,
                "boundaries": boundaries,
                "maskT": mask_t,
                "maskN": mask_n,
                "threshold": np.array(self.est_threshold, dtype=np.float32),
            },
        )

        durs_1d = np.asarray(durations_out, dtype=np.float64)[0]
        mask_1d = mask_n[0]
        pres_1d = np.asarray(presence, dtype=np.bool_)[0]
        scores_1d = np.asarray(scores, dtype=np.float64)[0]

        notes: list[RawVocalNote] = []
        cursor = float(offset_sec)
        for dur, valid, voiced, score in zip(durs_1d, mask_1d, pres_1d, scores_1d):
            if not valid:
                break
            seg_dur = max(0.0, float(dur))
            if voiced and seg_dur > 0.0:
                notes.append(
                    RawVocalNote(
                        start=cursor,
                        end=cursor + seg_dur,
                        pitch_semitone=float(score),
                        velocity=96,
                    )
                )
            cursor += seg_dur
        return notes

    def transcribe_gpu(
        self,
        prepared_input: dict[str, Any],
        tempo_ctx: TempoContext,
        config: PipelineConfig,
    ) -> list[RawVocalNote]:
        chunks: list[tuple[float, np.ndarray]] = prepared_input["chunks"]
        if not chunks:
            return []

        sessions = self._load_sessions(prepared_input["model_dir"])
        game_cfg = prepared_input["game_cfg"]
        sr = int(prepared_input["samplerate"])

        all_notes: list[RawVocalNote] = []
        for offset_sec, chunk in chunks:
            all_notes.extend(
                self._infer_chunk(sessions, game_cfg, chunk, sr, offset_sec, config.lang)
            )
        logger.info("[vocals] GAME raw inference produced %d candidate notes", len(all_notes))
        return all_notes

    def unload(self) -> None:
        self._sessions.clear()

    def postprocess(
        self,
        raw_output: list[RawVocalNote],
        tempo_ctx: TempoContext,
        config: PipelineConfig,
    ) -> pretty_midi.Instrument:
        cleaned = clean_vocal_notes(
            raw_output,
            min_duration_sec=self.min_note_duration_sec,
        )
        instrument = pretty_midi.Instrument(
            program=self.program,
            is_drum=False,
            name="vocals",
        )
        instrument.notes = cleaned
        logger.info(
            "[vocals] Postprocessed %d -> %d monophonic vocal notes (>= %.0fms)",
            len(raw_output),
            len(cleaned),
            self.min_note_duration_sec * 1000.0,
        )
        return instrument
