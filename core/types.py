"""Shared data structures and workspace path contracts for AudioToMIDI."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_DRIVE_ROOT = Path("/content/drive/MyDrive/AudioToMidi")
STANDARD_STEMS: tuple[str, ...] = (
    "vocals",
    "instrumental",
    "bass",
    "drums",
    "other",
)
SUPPORTED_TARGETS: tuple[str, ...] = ("vocals", "bass", "drums", "other")
DEFAULT_TARGETS: tuple[str, ...] = ("vocals", "bass", "drums")
SUPPORTED_LANGS: tuple[str, ...] = ("zh", "ja", "en", "yue")
QUANTIZE_MODES: tuple[str, ...] = ("none", "auto", "1/16", "1/8")

DEFAULT_VOCAL_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
DEFAULT_KARAOKE_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
DEFAULT_DEMUCS_MODEL = "htdemucs_ft.yaml"
DEFAULT_BEAT_THIS_CHECKPOINT = "final0"


@dataclass
class TempoContext:
    """Global tempo and metrical grid extracted from the mix or instrumental stem."""

    bpm: float
    beats: list[float] = field(default_factory=list)
    downbeats: list[float] = field(default_factory=list)
    time_signature: tuple[int, int] = (4, 4)
    source_audio: Path | None = None

    def __post_init__(self) -> None:
        if self.bpm <= 0:
            raise ValueError(f"TempoContext.bpm must be > 0, got {self.bpm!r}")
        num, den = self.time_signature
        if num < 1 or den not in (1, 2, 4, 8, 16, 32):
            raise ValueError(
                f"Invalid time_signature {self.time_signature!r}; "
                "numerator must be >= 1 and denominator must be a power of 2 in 1..32."
            )
        if any(t < 0 for t in self.beats):
            raise ValueError("TempoContext.beats timestamps must be non-negative.")
        if any(t < 0 for t in self.downbeats):
            raise ValueError("TempoContext.downbeats timestamps must be non-negative.")
        if self.source_audio is not None and not isinstance(self.source_audio, Path):
            self.source_audio = Path(self.source_audio)

    @property
    def seconds_per_beat(self) -> float:
        return 60.0 / self.bpm

    def to_dict(self) -> dict[str, Any]:
        return {
            "bpm": float(self.bpm),
            "beats": [round(float(t), 6) for t in self.beats],
            "downbeats": [round(float(t), 6) for t in self.downbeats],
            "time_signature": [int(self.time_signature[0]), int(self.time_signature[1])],
            "source_audio": str(self.source_audio) if self.source_audio is not None else None,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TempoContext:
        ts = payload.get("time_signature", [4, 4])
        source = payload.get("source_audio")
        return cls(
            bpm=float(payload["bpm"]),
            beats=[float(t) for t in payload.get("beats", [])],
            downbeats=[float(t) for t in payload.get("downbeats", [])],
            time_signature=(int(ts[0]), int(ts[1])),
            source_audio=Path(source) if source else None,
        )

    def save_json(self, path: Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return target

    @classmethod
    def load_json(cls, path: Path) -> TempoContext:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


@dataclass
class StemPaths:
    """Paths to the 5 standardized cached WAV stems for a single song."""

    vocals: Path
    instrumental: Path
    bass: Path
    drums: Path
    other: Path

    def __post_init__(self) -> None:
        self.vocals = Path(self.vocals)
        self.instrumental = Path(self.instrumental)
        self.bass = Path(self.bass)
        self.drums = Path(self.drums)
        self.other = Path(self.other)

    @classmethod
    def from_cache_dir(cls, cache_song_dir: Path) -> StemPaths:
        base = Path(cache_song_dir)
        return cls(
            vocals=base / "vocals.wav",
            instrumental=base / "instrumental.wav",
            bass=base / "bass.wav",
            drums=base / "drums.wav",
            other=base / "other.wav",
        )

    def as_dict(self) -> dict[str, Path]:
        return {
            "vocals": self.vocals,
            "instrumental": self.instrumental,
            "bass": self.bass,
            "drums": self.drums,
            "other": self.other,
        }

    def get(self, stem_name: str) -> Path:
        mapping = self.as_dict()
        if stem_name not in mapping:
            raise KeyError(
                f"Unknown stem {stem_name!r}. Expected one of {STANDARD_STEMS}."
            )
        return mapping[stem_name]

    def missing_or_empty(self) -> list[Path]:
        missing: list[Path] = []
        for path in self.as_dict().values():
            if not path.is_file() or path.stat().st_size == 0:
                missing.append(path)
        return missing

    def all_exist_and_non_empty(self) -> bool:
        return len(self.missing_or_empty()) == 0


@dataclass
class ModelPaths:
    """Google Drive model weight cache layout."""

    root: Path
    huggingface: Path
    torch: Path
    audio_separator: Path
    game: Path

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> ModelPaths:
        root = Path(model_dir)
        return cls(
            root=root,
            huggingface=root / "huggingface",
            torch=root / "torch",
            audio_separator=root / "audio_separator",
            game=root / "game",
        )

    def ensure_dirs(self) -> None:
        for path in (
            self.root,
            self.huggingface,
            self.huggingface / "hub",
            self.torch,
            self.torch / "hub",
            self.audio_separator,
            self.game,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def apply_env_vars(self) -> dict[str, str]:
        """Redirect HuggingFace / PyTorch / plugin model caches into Google Drive."""
        env_map = {
            "HF_HOME": str(self.huggingface),
            "HUGGINGFACE_HUB_CACHE": str(self.huggingface / "hub"),
            "TORCH_HOME": str(self.torch),
            "AUDIO_SEPARATOR_MODEL_DIR": str(self.audio_separator),
            "GAME_MODEL_DIR": str(self.game),
        }
        os.environ.update(env_map)
        return env_map


@dataclass
class PipelineConfig:
    """Runtime configuration for a single AudioToMIDI pipeline execution."""

    input_path: Path
    drive_root: Path = DEFAULT_DRIVE_ROOT
    output_dir: Path | None = None
    cache_dir: Path | None = None
    model_dir: Path | None = None
    targets: tuple[str, ...] = DEFAULT_TARGETS
    lang: str = "zh"
    karaoke: bool = False
    skip_sep: bool = False
    force_sep: bool = False
    prep_only: bool = False
    quantize: str = "none"
    gpu_concurrency: int = 1
    max_workers: int | None = None
    vocal_model: str = DEFAULT_VOCAL_MODEL
    karaoke_model: str = DEFAULT_KARAOKE_MODEL
    demucs_model: str = DEFAULT_DEMUCS_MODEL
    beat_this_checkpoint: str = DEFAULT_BEAT_THIS_CHECKPOINT

    def __post_init__(self) -> None:
        self.input_path = Path(self.input_path)
        self.drive_root = Path(self.drive_root)
        if self.output_dir is not None:
            self.output_dir = Path(self.output_dir)
        if self.cache_dir is not None:
            self.cache_dir = Path(self.cache_dir)
        if self.model_dir is not None:
            self.model_dir = Path(self.model_dir)

        deduped_targets = tuple(dict.fromkeys(self.targets))
        if not deduped_targets:
            raise ValueError("PipelineConfig.targets must contain at least one target.")
        invalid_targets = [t for t in deduped_targets if t not in SUPPORTED_TARGETS]
        if invalid_targets:
            raise ValueError(
                f"Unsupported targets {invalid_targets!r}. "
                f"Expected subset of {SUPPORTED_TARGETS}."
            )
        self.targets = deduped_targets

        if self.lang not in SUPPORTED_LANGS:
            raise ValueError(
                f"Unsupported lang {self.lang!r}. Expected one of {SUPPORTED_LANGS}."
            )
        if self.quantize not in QUANTIZE_MODES:
            raise ValueError(
                f"Unsupported quantize mode {self.quantize!r}. "
                f"Expected one of {QUANTIZE_MODES}."
            )
        if self.gpu_concurrency < 1:
            raise ValueError(
                f"gpu_concurrency must be >= 1, got {self.gpu_concurrency!r}"
            )
        if self.max_workers is not None and self.max_workers < 1:
            raise ValueError(
                f"max_workers must be >= 1 when provided, got {self.max_workers!r}"
            )
        if self.skip_sep and self.force_sep:
            raise ValueError("--skip-sep and --force-sep cannot be used together.")

    @property
    def song_name(self) -> str:
        return self.input_path.stem

    @property
    def _uses_drive_root(self) -> bool:
        return (
            self.drive_root != DEFAULT_DRIVE_ROOT
            or self.model_dir is None
            or self.cache_dir is None
            or self.output_dir is None
        )

    @property
    def resolved_model_dir(self) -> Path:
        return self.model_dir if self.model_dir is not None else self.drive_root / "models"

    @property
    def resolved_input_dir(self) -> Path:
        if self._uses_drive_root:
            return self.drive_root / "input"
        return self.input_path.parent

    @property
    def resolved_cache_root(self) -> Path:
        return (
            self.cache_dir
            if self.cache_dir is not None
            else self.drive_root / "cache_stems"
        )

    @property
    def resolved_cache_dir(self) -> Path:
        return self.resolved_cache_root / self.song_name

    @property
    def resolved_tempo_cache_path(self) -> Path:
        return self.resolved_cache_dir / "tempo.json"

    @property
    def resolved_output_root(self) -> Path:
        return (
            self.output_dir
            if self.output_dir is not None
            else self.drive_root / "output"
        )

    @property
    def resolved_output_dir(self) -> Path:
        return self.resolved_output_root / self.song_name

    @property
    def model_paths(self) -> ModelPaths:
        return ModelPaths.from_model_dir(self.resolved_model_dir)

    def ensure_workspace_dirs(self) -> ModelPaths:
        """Create AudioToMidi/{models,input,cache_stems,output} directories and export cache env vars."""
        model_paths = self.model_paths
        model_paths.ensure_dirs()
        self.resolved_input_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_cache_root.mkdir(parents=True, exist_ok=True)
        self.resolved_cache_dir.mkdir(parents=True, exist_ok=True)
        self.resolved_output_root.mkdir(parents=True, exist_ok=True)
        self.resolved_output_dir.mkdir(parents=True, exist_ok=True)
        model_paths.apply_env_vars()
        return model_paths


@dataclass
class ExportResult:
    """File paths written by Stage 4 MIDI assembly."""

    single_track_paths: dict[str, Path]
    merged_path: Path


@dataclass
class PipelineResult:
    """Complete output artifacts produced by an AudioToMIDI pipeline run."""

    config: PipelineConfig
    stem_paths: StemPaths
    tempo_context: TempoContext
    instruments: dict[str, Any] = field(default_factory=dict)
    export_result: ExportResult | None = None
