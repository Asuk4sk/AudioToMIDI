"""Plugin contract, registry, thread-pool scheduler, and GPU semaphore router."""

from __future__ import annotations

import gc
import logging
import sys
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, ClassVar

import pretty_midi

from core.types import PipelineConfig, StemPaths, TempoContext

logger = logging.getLogger(__name__)


def release_gpu_memory(on_release: Callable[[], None] | None = None) -> bool:
    """Force Python GC and clear PyTorch CUDA cache if torch is loaded and CUDA is active.

    Never imports PyTorch on its own so lightweight local environments without PyTorch
    continue to run cleanly.
    """
    gc.collect()
    released = False

    if on_release is not None:
        on_release()
        released = True

    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        cuda = getattr(torch_mod, "cuda", None)
        is_available = getattr(cuda, "is_available", None)
        if callable(is_available) and is_available():
            empty_cache = getattr(cuda, "empty_cache", None)
            if callable(empty_cache):
                empty_cache()
                released = True
            ipc_collect = getattr(cuda, "ipc_collect", None)
            if callable(ipc_collect):
                ipc_collect()

    return released


class StemTranscriber(ABC):
    """Abstract base class for stem-specific MIDI transcription plugins.

    Execution is split into three hooks so CPU preprocessing and MIDI postprocessing
    can overlap across threads in ``ThreadPoolExecutor`` while GPU inference remains
    serialized under ``PipelineRouter``'s single-GPU ``Semaphore(1)``.
    """

    stem_name: ClassVar[str] = ""
    uses_gpu: ClassVar[bool] = True

    def preprocess(
        self,
        audio_path: Path,
        tempo_ctx: TempoContext,
        config: PipelineConfig,
    ) -> Any:
        """CPU-bound I/O or audio preparation executed outside the GPU semaphore."""
        return audio_path

    @abstractmethod
    def transcribe_gpu(
        self,
        prepared_input: Any,
        tempo_ctx: TempoContext,
        config: PipelineConfig,
    ) -> Any:
        """Primary inference step guarded by the router's GPU semaphore."""

    def postprocess(
        self,
        raw_output: Any,
        tempo_ctx: TempoContext,
        config: PipelineConfig,
    ) -> pretty_midi.Instrument:
        """CPU-bound MIDI cleaning executed outside the GPU semaphore."""
        if not isinstance(raw_output, pretty_midi.Instrument):
            raise TypeError(
                f"{self.__class__.__name__}.postprocess expected pretty_midi.Instrument, "
                f"got {type(raw_output).__name__}"
            )
        return raw_output

    def unload(self) -> None:
        """Release model weights/references right after GPU inference."""
        return None


class PipelineRouter:
    """Registry and concurrent scheduler for stem transcriber plugins.

    Uses ``ThreadPoolExecutor`` for parallel CPU preprocessing, I/O, and postprocessing,
    and gates GPU inference with ``threading.Semaphore(gpu_concurrency)`` (default 1)
    to prevent single-GPU OOM on Colab T4/L4 instances.
    """

    def __init__(
        self,
        gpu_concurrency: int = 1,
        max_workers: int | None = None,
        memory_cleanup_hook: Callable[[], None] | None = None,
        release_after_each_task: bool = True,
    ) -> None:
        if gpu_concurrency < 1:
            raise ValueError(f"gpu_concurrency must be >= 1, got {gpu_concurrency!r}")
        if max_workers is not None and max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers!r}")

        self._gpu_concurrency = gpu_concurrency
        self._max_workers = max_workers
        self._gpu_semaphore = threading.Semaphore(gpu_concurrency)
        self._memory_cleanup_hook = memory_cleanup_hook
        self._release_after_each_task = release_after_each_task
        self._registry: dict[str, StemTranscriber] = {}

    @property
    def gpu_concurrency(self) -> int:
        return self._gpu_concurrency

    @property
    def registered_targets(self) -> tuple[str, ...]:
        return tuple(self._registry.keys())

    def register(
        self,
        transcriber: StemTranscriber | type[StemTranscriber],
        name: str | None = None,
        *,
        overwrite: bool = False,
    ) -> StemTranscriber:
        """Register a transcriber instance (or class to instantiate) under a stem name."""
        instance = transcriber() if isinstance(transcriber, type) else transcriber
        if not isinstance(instance, StemTranscriber):
            raise TypeError(
                f"Expected StemTranscriber instance or subclass, got {type(transcriber).__name__}"
            )

        target_name = (name or instance.stem_name).strip()
        if not target_name:
            raise ValueError(
                f"Transcriber {instance.__class__.__name__} must declare a non-empty stem_name or name."
            )
        if target_name in self._registry and not overwrite:
            raise ValueError(
                f"Transcriber for target {target_name!r} is already registered. "
                "Pass overwrite=True to replace it."
            )

        self._registry[target_name] = instance
        return instance

    def unregister(self, name: str) -> None:
        if name not in self._registry:
            raise KeyError(f"Target {name!r} is not registered.")
        del self._registry[name]

    def get(self, name: str) -> StemTranscriber:
        if name not in self._registry:
            raise KeyError(
                f"No transcriber registered for target {name!r}. "
                f"Registered targets: {self.registered_targets}"
            )
        return self._registry[name]

    def _execute_target(
        self,
        target: str,
        transcriber: StemTranscriber,
        audio_path: Path,
        tempo_ctx: TempoContext,
        config: PipelineConfig,
    ) -> pretty_midi.Instrument:
        logger.info("[%s] Starting CPU preprocess for %s", target, audio_path)
        prepared = transcriber.preprocess(audio_path, tempo_ctx, config)

        if transcriber.uses_gpu:
            logger.debug("[%s] Waiting for GPU semaphore (limit=%d)", target, self._gpu_concurrency)
            with self._gpu_semaphore:
                logger.info("[%s] Acquired GPU semaphore; running inference", target)
                try:
                    raw_output = transcriber.transcribe_gpu(prepared, tempo_ctx, config)
                finally:
                    try:
                        transcriber.unload()
                    finally:
                        if self._release_after_each_task:
                            release_gpu_memory(self._memory_cleanup_hook)
                            logger.debug("[%s] Released GPU memory hook", target)
        else:
            raw_output = transcriber.transcribe_gpu(prepared, tempo_ctx, config)

        logger.info("[%s] Running CPU postprocess", target)
        instrument = transcriber.postprocess(raw_output, tempo_ctx, config)
        if not isinstance(instrument, pretty_midi.Instrument):
            raise TypeError(
                f"Transcriber for {target!r} returned {type(instrument).__name__}, "
                "expected pretty_midi.Instrument."
            )
        return instrument

    def validate_targets(self, targets: tuple[str, ...] | list[str]) -> None:
        """Fail fast if any requested target has no registered transcriber."""
        missing = [t for t in targets if t not in self._registry]
        if missing:
            raise KeyError(
                f"Missing transcribers for targets {missing!r}. "
                f"Registered targets: {self.registered_targets}"
            )

    def run(
        self,
        stem_paths: StemPaths,
        tempo_ctx: TempoContext,
        config: PipelineConfig,
    ) -> dict[str, pretty_midi.Instrument]:
        """Fan out requested targets via ThreadPoolExecutor with GPU semaphore mutual exclusion."""
        targets = config.targets
        self.validate_targets(targets)

        if not targets:
            return {}

        worker_count = self._max_workers or config.max_workers or len(targets)
        futures: dict[str, Future[pretty_midi.Instrument]] = {}

        with ThreadPoolExecutor(
            max_workers=worker_count,
            thread_name_prefix="stem-worker",
        ) as executor:
            for target in targets:
                transcriber = self._registry[target]
                audio_path = stem_paths.get(target)
                futures[target] = executor.submit(
                    self._execute_target,
                    target,
                    transcriber,
                    audio_path,
                    tempo_ctx,
                    config,
                )

            results: dict[str, pretty_midi.Instrument] = {}
            for target in targets:
                results[target] = futures[target].result()

        return results
