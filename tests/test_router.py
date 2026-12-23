"""Unit tests for StemTranscriber, PipelineRouter, concurrency, and GPU cleanup."""

from __future__ import annotations

import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import pretty_midi
import pytest

from core.router import PipelineRouter, StemTranscriber, release_gpu_memory
from core.types import PipelineConfig, StemPaths, TempoContext


class RecordingMockTranscriber(StemTranscriber):
    """Configurable mock transcriber that records concurrency and lifecycle hooks."""

    def __init__(
        self,
        stem_name: str,
        *,
        program: int = 0,
        is_drum: bool = False,
        pitch: int = 60,
        preprocess_barrier: threading.Barrier | None = None,
        gpu_barrier: threading.Barrier | None = None,
        gpu_delay: float = 0.0,
        fail_in_gpu: bool = False,
        tracker: dict[str, Any] | None = None,
        lock: threading.Lock | None = None,
    ) -> None:
        self.stem_name = stem_name
        self.program = program
        self.is_drum = is_drum
        self.pitch = pitch
        self.preprocess_barrier = preprocess_barrier
        self.gpu_barrier = gpu_barrier
        self.gpu_delay = gpu_delay
        self.fail_in_gpu = fail_in_gpu
        self.tracker = tracker if tracker is not None else {}
        self.lock = lock or threading.Lock()
        self.calls: list[str] = []

    def preprocess(
        self,
        audio_path: Path,
        tempo_ctx: TempoContext,
        config: PipelineConfig,
    ) -> Path:
        self.calls.append("preprocess")
        with self.lock:
            self.tracker["active_cpu"] = self.tracker.get("active_cpu", 0) + 1
            self.tracker["max_active_cpu"] = max(
                self.tracker.get("max_active_cpu", 0),
                self.tracker["active_cpu"],
            )
        try:
            if self.preprocess_barrier is not None:
                self.preprocess_barrier.wait(timeout=5.0)
            return audio_path
        finally:
            with self.lock:
                self.tracker["active_cpu"] -= 1

    def transcribe_gpu(
        self,
        prepared_input: Path,
        tempo_ctx: TempoContext,
        config: PipelineConfig,
    ) -> pretty_midi.Instrument:
        self.calls.append("transcribe_gpu")
        with self.lock:
            self.tracker["active_gpu"] = self.tracker.get("active_gpu", 0) + 1
            self.tracker["max_active_gpu"] = max(
                self.tracker.get("max_active_gpu", 0),
                self.tracker["active_gpu"],
            )
            self.tracker.setdefault("gpu_order", []).append(self.stem_name)
        try:
            if self.gpu_barrier is not None:
                self.gpu_barrier.wait(timeout=5.0)
            if self.gpu_delay > 0:
                time.sleep(self.gpu_delay)
            if self.fail_in_gpu:
                raise RuntimeError(f"Simulated GPU error in {self.stem_name}")

            inst = pretty_midi.Instrument(
                program=self.program,
                is_drum=self.is_drum,
                name=self.stem_name,
            )
            inst.notes.append(
                pretty_midi.Note(velocity=100, pitch=self.pitch, start=0.0, end=0.5)
            )
            return inst
        finally:
            with self.lock:
                self.tracker["active_gpu"] -= 1

    def unload(self) -> None:
        self.calls.append("unload")
        with self.lock:
            self.tracker["unload_count"] = self.tracker.get("unload_count", 0) + 1

    def postprocess(
        self,
        raw_output: Any,
        tempo_ctx: TempoContext,
        config: PipelineConfig,
    ) -> pretty_midi.Instrument:
        self.calls.append("postprocess")
        return super().postprocess(raw_output, tempo_ctx, config)


def _make_stems(tmp_path: Path) -> StemPaths:
    stems = StemPaths.from_cache_dir(tmp_path / "cache")
    (tmp_path / "cache").mkdir(parents=True, exist_ok=True)
    for path in stems.as_dict().values():
        path.write_bytes(b"RIFFmockwav")
    return stems


def test_router_filters_strictly_by_targets(tmp_path: Path) -> None:
    stems = _make_stems(tmp_path)
    tempo_ctx = TempoContext(bpm=120.0)
    config = PipelineConfig(
        input_path=tmp_path / "demo.wav",
        drive_root=tmp_path / "AudioToMidi",
        targets=("vocals", "drums"),
    )

    vocals = RecordingMockTranscriber("vocals", pitch=64)
    bass = RecordingMockTranscriber("bass", pitch=40)
    drums = RecordingMockTranscriber("drums", is_drum=True, pitch=36)
    other = RecordingMockTranscriber("other", pitch=60)

    router = PipelineRouter(gpu_concurrency=1)
    for plugin in (vocals, bass, drums, other):
        router.register(plugin)

    results = router.run(stems, tempo_ctx, config)

    assert list(results.keys()) == ["vocals", "drums"]
    assert vocals.calls == ["preprocess", "transcribe_gpu", "unload", "postprocess"]
    assert drums.calls == ["preprocess", "transcribe_gpu", "unload", "postprocess"]
    assert bass.calls == []
    assert other.calls == []
    assert results["drums"].is_drum is True


def test_router_rejects_unregistered_and_duplicate_targets(tmp_path: Path) -> None:
    router = PipelineRouter()
    v1 = RecordingMockTranscriber("vocals", pitch=60)
    v2 = RecordingMockTranscriber("vocals", pitch=62)

    router.register(v1)
    with pytest.raises(ValueError, match="already registered"):
        router.register(v2)

    router.register(v2, overwrite=True)
    assert router.get("vocals") is v2

    stems = _make_stems(tmp_path)
    config = PipelineConfig(
        input_path=tmp_path / "demo.wav",
        drive_root=tmp_path / "AudioToMidi",
        targets=("vocals", "bass"),
    )
    with pytest.raises(KeyError, match="bass"):
        router.run(stems, TempoContext(bpm=120.0), config)


def test_cpu_concurrency_with_single_gpu_semaphore_mutex(tmp_path: Path) -> None:
    stems = _make_stems(tmp_path)
    tempo_ctx = TempoContext(bpm=120.0)
    config = PipelineConfig(
        input_path=tmp_path / "demo.wav",
        drive_root=tmp_path / "AudioToMidi",
        targets=("vocals", "bass", "drums"),
        gpu_concurrency=1,
    )

    tracker: dict[str, Any] = {}
    lock = threading.Lock()
    cleanup_calls = 0

    def on_cleanup() -> None:
        nonlocal cleanup_calls
        with lock:
            cleanup_calls += 1

    # Barrier(3) proves all 3 threads overlap in CPU preprocess simultaneously.
    cpu_barrier = threading.Barrier(3)
    router = PipelineRouter(
        gpu_concurrency=1,
        max_workers=3,
        memory_cleanup_hook=on_cleanup,
    )
    for stem_name, pitch, is_drum in (
        ("vocals", 64, False),
        ("bass", 40, False),
        ("drums", 36, True),
    ):
        router.register(
            RecordingMockTranscriber(
                stem_name,
                pitch=pitch,
                is_drum=is_drum,
                preprocess_barrier=cpu_barrier,
                gpu_delay=0.04,
                tracker=tracker,
                lock=lock,
            )
        )

    results = router.run(stems, tempo_ctx, config)

    assert list(results.keys()) == ["vocals", "bass", "drums"]
    assert tracker["max_active_cpu"] == 3
    assert tracker["max_active_gpu"] == 1
    assert tracker["unload_count"] == 3
    assert cleanup_calls == 3


def test_gpu_concurrency_scales_when_configured(tmp_path: Path) -> None:
    stems = _make_stems(tmp_path)
    tempo_ctx = TempoContext(bpm=120.0)
    config = PipelineConfig(
        input_path=tmp_path / "demo.wav",
        drive_root=tmp_path / "AudioToMidi",
        targets=("vocals", "bass"),
        gpu_concurrency=2,
    )

    tracker: dict[str, Any] = {}
    lock = threading.Lock()
    gpu_barrier = threading.Barrier(2)

    router = PipelineRouter(gpu_concurrency=2, max_workers=2)
    router.register(
        RecordingMockTranscriber(
            "vocals", gpu_barrier=gpu_barrier, tracker=tracker, lock=lock
        )
    )
    router.register(
        RecordingMockTranscriber(
            "bass", gpu_barrier=gpu_barrier, tracker=tracker, lock=lock
        )
    )

    results = router.run(stems, tempo_ctx, config)
    assert set(results.keys()) == {"vocals", "bass"}
    assert tracker["max_active_gpu"] == 2


def test_gpu_failure_releases_semaphore_and_invokes_cleanup(tmp_path: Path) -> None:
    stems = _make_stems(tmp_path)
    tempo_ctx = TempoContext(bpm=120.0)
    config = PipelineConfig(
        input_path=tmp_path / "demo.wav",
        drive_root=tmp_path / "AudioToMidi",
        targets=("vocals", "bass"),
    )

    tracker: dict[str, Any] = {}
    lock = threading.Lock()
    cleanup_calls = 0

    def on_cleanup() -> None:
        nonlocal cleanup_calls
        with lock:
            cleanup_calls += 1

    failing = RecordingMockTranscriber(
        "vocals", fail_in_gpu=True, gpu_delay=0.02, tracker=tracker, lock=lock
    )
    healthy = RecordingMockTranscriber(
        "bass", fail_in_gpu=False, gpu_delay=0.02, tracker=tracker, lock=lock
    )

    router = PipelineRouter(
        gpu_concurrency=1, max_workers=2, memory_cleanup_hook=on_cleanup
    )
    router.register(failing)
    router.register(healthy)

    with pytest.raises(RuntimeError, match="Simulated GPU error in vocals"):
        router.run(stems, tempo_ctx, config)

    # Both workers must finish unload & cleanup without deadlocking the semaphore.
    assert "unload" in failing.calls
    assert "unload" in healthy.calls
    assert cleanup_calls == 2
    assert tracker["max_active_gpu"] == 1


def test_release_gpu_memory_with_mocked_torch_and_without_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Without torch loaded
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    hook_called = False

    def hook() -> None:
        nonlocal hook_called
        hook_called = True

    assert release_gpu_memory() is False
    assert release_gpu_memory(on_release=hook) is True
    assert hook_called is True

    # 2. With fake torch module simulating CUDA availability
    calls: list[str] = []
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        empty_cache=lambda: calls.append("empty_cache"),
        ipc_collect=lambda: calls.append("ipc_collect"),
    )
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = fake_cuda  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    assert release_gpu_memory() is True
    assert calls == ["empty_cache", "ipc_collect"]
