"""Bass transcription plugin using pure-PyTorch FCPE (30–400 Hz) + onset slicing."""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pretty_midi

from core.router import StemTranscriber
from core.types import PipelineConfig, TempoContext

logger = logging.getLogger(__name__)

BASS_F0_MIN_HZ = 30.0
BASS_F0_MAX_HZ = 400.0
# Strict integer MIDI bounds whose frequencies lie inside [30.0 Hz, 400.0 Hz]:
# MIDI 23 (B0) = 30.87 Hz >= 30 Hz; MIDI 67 (G4) = 392.00 Hz <= 400 Hz.
BASS_MIN_MIDI_PITCH = 23
BASS_MAX_MIDI_PITCH = 67

DEFAULT_FCPE_SR = 16000
DEFAULT_FCPE_HOP_SIZE = 160  # 10ms per frame at 16 kHz
DEFAULT_MIN_BASS_NOTE_SEC = 0.05
DEFAULT_BASS_PROGRAM = 33  # GM Electric Bass (finger)


def hz_to_midi(freq_hz: np.ndarray | float) -> np.ndarray:
    """Convert frequency in Hz to continuous MIDI note numbers."""
    arr = np.asarray(freq_hz, dtype=np.float64)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    positive = arr > 0.0
    out[positive] = 69.0 + 12.0 * np.log2(arr[positive] / 440.0)
    return out


def midi_to_hz(midi_pitch: float) -> float:
    return float(440.0 * (2.0 ** ((midi_pitch - 69.0) / 12.0)))


def _median_filter_1d(values: np.ndarray, kernel_size: int) -> np.ndarray:
    if kernel_size <= 1 or values.size < kernel_size:
        return values.copy()
    half = kernel_size // 2
    padded = np.pad(values, (half, half), mode="edge")
    out = np.empty_like(values)
    for idx in range(values.size):
        out[idx] = float(np.median(padded[idx : idx + kernel_size]))
    return out


def compute_frame_rms(audio: np.ndarray, hop_size: int, n_frames: int) -> np.ndarray:
    """Compute per-frame RMS aligned to FCPE's hop grid."""
    wave = np.asarray(audio, dtype=np.float32).reshape(-1)
    win = max(hop_size * 2, 1)
    half = win // 2
    padded = np.pad(wave, (half, half + hop_size))
    rms = np.zeros(n_frames, dtype=np.float32)
    for idx in range(n_frames):
        start = idx * hop_size
        segment = padded[start : start + win]
        if segment.size > 0:
            rms[idx] = float(np.sqrt(np.mean(segment * segment)))
    return rms


def detect_bass_onsets(
    audio: np.ndarray,
    sr: int = DEFAULT_FCPE_SR,
    hop_size: int = DEFAULT_FCPE_HOP_SIZE,
    n_frames: int | None = None,
) -> set[int]:
    """Detect note re-articulation onset frames on the bass stem."""
    wave = np.asarray(audio, dtype=np.float32).reshape(-1)
    if wave.size == 0:
        return set()

    total_frames = n_frames or ((wave.size // hop_size) + 1)
    try:
        import librosa

        onset_env = librosa.onset.onset_strength(
            y=wave,
            sr=sr,
            hop_length=hop_size,
            fmin=BASS_F0_MIN_HZ,
            fmax=BASS_F0_MAX_HZ * 2.0,
        )
        frames = librosa.onset.onset_detect(
            onset_envelope=onset_env,
            sr=sr,
            hop_length=hop_size,
            units="frames",
            backtrack=False,
            delta=0.12,
            wait=max(1, int(round(0.06 * sr / hop_size))),
        )
        return {int(f) for f in frames if 0 <= int(f) < total_frames}
    except ImportError:
        # Lightweight pure-NumPy RMS flux fallback (used in local tests without librosa)
        rms = compute_frame_rms(wave, hop_size, total_frames)
        peak = float(np.max(rms)) if rms.size > 0 else 0.0
        if peak < 1e-6:
            return set()
        flux = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
        threshold = max(0.18 * peak, float(np.mean(flux) + 2.0 * np.std(flux)))
        min_wait = max(1, int(round(0.06 * sr / hop_size)))
        onsets: set[int] = set()
        last = -min_wait
        for idx in range(1, total_frames - 1):
            if (
                flux[idx] >= threshold
                and flux[idx] >= flux[idx - 1]
                and flux[idx] >= flux[idx + 1]
                and idx - last >= min_wait
            ):
                onsets.add(idx)
                last = idx
        return onsets


def segment_bass_f0_to_notes(
    f0_hz: np.ndarray,
    rms: np.ndarray,
    onset_frames: set[int],
    *,
    frame_sec: float = DEFAULT_FCPE_HOP_SIZE / float(DEFAULT_FCPE_SR),
    f0_min_hz: float = BASS_F0_MIN_HZ,
    f0_max_hz: float = BASS_F0_MAX_HZ,
    min_note_duration_sec: float = DEFAULT_MIN_BASS_NOTE_SEC,
    silence_db: float = -40.0,
    median_kernel_frames: int = 5,
) -> list[pretty_midi.Note]:
    """Convert framewise F0 + RMS + onset frames into strictly monophonic 30–400 Hz bass notes."""
    f0 = np.asarray(f0_hz, dtype=np.float64).reshape(-1)
    energy = np.asarray(rms, dtype=np.float64).reshape(-1)
    n_frames = min(f0.size, energy.size)
    if n_frames == 0:
        return []

    f0 = f0[:n_frames]
    energy = energy[:n_frames]

    peak_rms = float(np.max(energy))
    if peak_rms < 1e-6:
        return []
    rms_gate = max(1e-4, peak_rms * (10.0 ** (silence_db / 20.0)))

    # Strict frequency lock: reject frames outside [30, 400] Hz or below RMS noise floor
    voiced = (
        np.isfinite(f0)
        & (f0 >= f0_min_hz)
        & (f0 <= f0_max_hz)
        & (energy >= rms_gate)
    )

    midi_cont = hz_to_midi(np.where(voiced, f0, 0.0))

    # Median-smooth pitch within each contiguous voiced island to prevent octave glitches
    midi_quant = np.full(n_frames, -1, dtype=np.int32)
    idx = 0
    while idx < n_frames:
        if not voiced[idx]:
            idx += 1
            continue
        end = idx
        while end < n_frames and voiced[end]:
            end += 1
        island = midi_cont[idx:end]
        k = min(median_kernel_frames, island.size)
        if k % 2 == 0:
            k = max(1, k - 1)
        smoothed = _median_filter_1d(island, k)
        rounded = np.rint(smoothed).astype(np.int32)
        valid_pitch = (rounded >= BASS_MIN_MIDI_PITCH) & (rounded <= BASS_MAX_MIDI_PITCH)
        midi_quant[idx:end] = np.where(valid_pitch, rounded, -1)
        idx = end

    # Segment into notes on silence transitions, onset re-attacks, or stable pitch changes
    min_frames = max(1, int(round(min_note_duration_sec / frame_sec)))
    raw_notes: list[pretty_midi.Note] = []
    seg_start: int | None = None
    seg_pitch: int = -1

    def _flush(end_idx: int) -> None:
        nonlocal seg_start, seg_pitch
        if seg_start is None or seg_pitch < 0:
            seg_start = None
            seg_pitch = -1
            return
        length = end_idx - seg_start
        if length >= min_frames:
            slice_midi = midi_cont[seg_start:end_idx]
            finite = slice_midi[np.isfinite(slice_midi)]
            pitch_val = int(round(float(np.median(finite)))) if finite.size > 0 else seg_pitch
            if BASS_MIN_MIDI_PITCH <= pitch_val <= BASS_MAX_MIDI_PITCH:
                seg_rms = float(np.mean(energy[seg_start:end_idx]))
                rel = float(np.clip(seg_rms / max(peak_rms, 1e-6), 0.0, 1.0))
                vel = int(round(55 + (rel ** 0.6) * 65))
                start_sec = seg_start * frame_sec
                end_sec = end_idx * frame_sec
                if end_sec - start_sec >= min_note_duration_sec:
                    raw_notes.append(
                        pretty_midi.Note(
                            velocity=int(np.clip(vel, 1, 127)),
                            pitch=pitch_val,
                            start=start_sec,
                            end=end_sec,
                        )
                    )
        seg_start = None
        seg_pitch = -1

    for i in range(n_frames):
        p = int(midi_quant[i])
        if p < 0:
            _flush(i)
            continue

        if seg_start is None:
            seg_start = i
            seg_pitch = p
            continue

        is_onset_split = (i in onset_frames) and (i - seg_start >= min_frames)
        is_pitch_split = p != seg_pitch

        if is_onset_split or is_pitch_split:
            _flush(i)
            seg_start = i
            seg_pitch = p

    _flush(n_frames)

    # Final strict monophonic overlap cleanup
    raw_notes.sort(key=lambda n: (n.start, n.end))
    monophonic: list[pretty_midi.Note] = []
    for note in raw_notes:
        if monophonic:
            prev = monophonic[-1]
            if note.start < prev.end:
                prev.end = note.start
                if prev.end - prev.start < min_note_duration_sec:
                    monophonic.pop()
        if note.end - note.start >= min_note_duration_sec:
            monophonic.append(note)

    return monophonic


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


def _load_mono_16k(audio_path: Path, target_sr: int = DEFAULT_FCPE_SR) -> np.ndarray:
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


def _default_fcpe_infer(
    audio: np.ndarray,
    sr: int,
    hop_size: int,
    f0_min_hz: float,
    f0_max_hz: float,
    device: str,
) -> np.ndarray:
    try:
        import torch
        from torchfcpe import spawn_bundled_infer_model
    except ImportError as exc:
        raise ImportError(
            "torch and torchfcpe are required for Stage 3 bass transcription. "
            "Run scripts/colab_setup.sh in your Colab GPU environment first."
        ) from exc

    total_frames = (audio.shape[0] // hop_size) + 1
    from transcribers._compat import torch_load_weights_only_false

    with torch_load_weights_only_false():
        model = spawn_bundled_infer_model(device=device)

    chunk_frames = max(1, int(round(60.0 * sr / hop_size)))  # 60s chunks keep VRAM low
    chunk_samples = chunk_frames * hop_size
    f0_out = np.zeros(total_frames, dtype=np.float64)

    try:
        for start_frame in range(0, total_frames, chunk_frames):
            end_frame = min(total_frames, start_frame + chunk_frames)
            expected_len = end_frame - start_frame
            s0 = start_frame * hop_size
            s1 = min(audio.shape[0], s0 + expected_len * hop_size)
            seg = audio[s0:s1]
            if seg.size < hop_size:
                continue
            tensor = torch.from_numpy(seg).float().unsqueeze(0).unsqueeze(-1).to(device)
            with torch.inference_mode():
                # Pass f0_max=None so torchfcpe does not clamp >400 Hz harmonics to 400 Hz;
                # strict [30, 400] Hz rejection is enforced in segment_bass_f0_to_notes().
                chunk_f0 = model.infer(
                    tensor,
                    sr=sr,
                    decoder_mode="local_argmax",
                    threshold=0.006,
                    f0_min=f0_min_hz,
                    f0_max=None,
                    interp_uv=False,
                    output_interp_target_length=expected_len,
                )
            arr = chunk_f0.reshape(-1).detach().cpu().numpy().astype(np.float64)
            copy_len = min(expected_len, arr.size)
            f0_out[start_frame : start_frame + copy_len] = arr[:copy_len]
        return f0_out
    finally:
        del model


class BassTranscriber(StemTranscriber):
    """Bass stem transcription plugin using pure-PyTorch FCPE (30–400 Hz) + onset slicing."""

    stem_name: ClassVar[str] = "bass"
    uses_gpu: ClassVar[bool] = True

    def __init__(
        self,
        *,
        sr: int = DEFAULT_FCPE_SR,
        hop_size: int = DEFAULT_FCPE_HOP_SIZE,
        f0_min_hz: float = BASS_F0_MIN_HZ,
        f0_max_hz: float = BASS_F0_MAX_HZ,
        min_note_duration_sec: float = DEFAULT_MIN_BASS_NOTE_SEC,
        program: int = DEFAULT_BASS_PROGRAM,
        audio_loader: Callable[[Path, int], np.ndarray] | None = None,
        f0_infer_fn: Callable[[np.ndarray, int, int, float, float, str], np.ndarray] | None = None,
    ) -> None:
        self.sr = int(sr)
        self.hop_size = int(hop_size)
        self.f0_min_hz = float(f0_min_hz)
        self.f0_max_hz = float(f0_max_hz)
        self.min_note_duration_sec = float(min_note_duration_sec)
        self.program = int(program)
        self._audio_loader = audio_loader or _load_mono_16k
        self._f0_infer_fn = f0_infer_fn or _default_fcpe_infer

    def preprocess(
        self,
        audio_path: Path,
        tempo_ctx: TempoContext,
        config: PipelineConfig,
    ) -> dict[str, Any]:
        audio = self._audio_loader(Path(audio_path), self.sr)
        n_frames = (audio.shape[0] // self.hop_size) + 1
        rms = compute_frame_rms(audio, self.hop_size, n_frames)
        onsets = detect_bass_onsets(audio, sr=self.sr, hop_size=self.hop_size, n_frames=n_frames)
        logger.info(
            "[bass] Preprocessed %s (%.2fs at %d Hz, %d onset candidates)",
            audio_path,
            audio.shape[0] / float(self.sr),
            self.sr,
            len(onsets),
        )
        return {
            "audio": audio,
            "rms": rms,
            "onsets": onsets,
        }

    def transcribe_gpu(
        self,
        prepared_input: dict[str, Any],
        tempo_ctx: TempoContext,
        config: PipelineConfig,
    ) -> dict[str, Any]:
        audio: np.ndarray = prepared_input["audio"]
        if audio.size == 0:
            return {
                "f0": np.zeros(0, dtype=np.float64),
                "rms": prepared_input["rms"],
                "onsets": prepared_input["onsets"],
            }

        device = _select_device()
        logger.info(
            "[bass] Running pure-PyTorch FCPE (%.0f–%.0f Hz) on device=%s",
            self.f0_min_hz,
            self.f0_max_hz,
            device,
        )
        f0 = self._f0_infer_fn(
            audio,
            self.sr,
            self.hop_size,
            self.f0_min_hz,
            self.f0_max_hz,
            device,
        )
        return {
            "f0": np.asarray(f0, dtype=np.float64).reshape(-1),
            "rms": prepared_input["rms"],
            "onsets": prepared_input["onsets"],
        }

    def postprocess(
        self,
        raw_output: dict[str, Any],
        tempo_ctx: TempoContext,
        config: PipelineConfig,
    ) -> pretty_midi.Instrument:
        frame_sec = self.hop_size / float(self.sr)
        notes = segment_bass_f0_to_notes(
            raw_output["f0"],
            raw_output["rms"],
            raw_output["onsets"],
            frame_sec=frame_sec,
            f0_min_hz=self.f0_min_hz,
            f0_max_hz=self.f0_max_hz,
            min_note_duration_sec=self.min_note_duration_sec,
        )
        instrument = pretty_midi.Instrument(
            program=self.program,
            is_drum=False,
            name="bass",
        )
        instrument.notes = notes
        logger.info(
            "[bass] Postprocessed %d monophonic bass notes within %.0f–%.0f Hz (MIDI %d–%d)",
            len(notes),
            self.f0_min_hz,
            self.f0_max_hz,
            BASS_MIN_MIDI_PITCH,
            BASS_MAX_MIDI_PITCH,
        )
        return instrument
