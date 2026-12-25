"""CLI entry point and 4-stage orchestrator for the AudioToMIDI pipeline."""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable, Sequence
from pathlib import Path

from core.router import PipelineRouter
from core.types import (
    DEFAULT_BEAT_THIS_CHECKPOINT,
    DEFAULT_DEMUCS_MODEL,
    DEFAULT_DRIVE_ROOT,
    DEFAULT_KARAOKE_MODEL,
    DEFAULT_TARGETS,
    DEFAULT_VOCAL_MODEL,
    QUANTIZE_MODES,
    SUPPORTED_LANGS,
    SUPPORTED_TARGETS,
    ModelPaths,
    PipelineConfig,
    PipelineResult,
    StemPaths,
    TempoContext,
)
from stages.assembler import export_midis
from stages.separator import resolve_stems
from stages.tempo import extract_tempo
from transcribers import register_default_transcribers

logger = logging.getLogger(__name__)


def parse_targets(raw_targets: Sequence[str]) -> tuple[str, ...]:
    """Normalize space- or comma-separated target tokens and validate them."""
    parsed: list[str] = []
    for item in raw_targets:
        for token in item.split(","):
            cleaned = token.strip().lower()
            if cleaned:
                parsed.append(cleaned)

    deduped = tuple(dict.fromkeys(parsed))
    if not deduped:
        raise argparse.ArgumentTypeError("At least one target stem must be specified.")
    invalid = [t for t in deduped if t not in SUPPORTED_TARGETS]
    if invalid:
        raise argparse.ArgumentTypeError(
            f"Unsupported target(s): {', '.join(invalid)}. "
            f"Choose from: {', '.join(SUPPORTED_TARGETS)}."
        )
    return deduped


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audio-to-midi",
        description=(
            "Modular cloud-first multi-track Audio-to-MIDI pipeline "
            "(Google Colab GPU + Google Drive persistence)."
        ),
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to input audio file (wav / mp3 / flac).",
    )
    parser.add_argument(
        "--drive-root",
        type=Path,
        default=DEFAULT_DRIVE_ROOT,
        help=(
            "Root workspace directory (default: /content/drive/MyDrive/AudioToMidi). "
            "Missing {models,input,cache_stems,output} subdirectories are auto-created."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Base MIDI output directory (default: <drive-root>/output; writes to <output>/<song_name>/).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Base 5-stem WAV cache directory (default: <drive-root>/cache_stems).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Pretrained model weights cache directory (default: <drive-root>/models).",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=list(DEFAULT_TARGETS),
        help=(
            "Target stems to transcribe, space- or comma-separated "
            f"(default built-in plugins: {' '.join(DEFAULT_TARGETS)}; "
            "'other' is reserved for custom plugins)."
        ),
    )
    parser.add_argument(
        "--lang",
        choices=SUPPORTED_LANGS,
        default="zh",
        help="Primary singing language for vocals transcription (openvpi/GAME).",
    )
    parser.add_argument(
        "--karaoke",
        action="store_true",
        help="Enable mel_band_roformer_karaoke pass to strip backing harmonies from vocals.",
    )
    parser.add_argument(
        "--skip-sep",
        action="store_true",
        help="Skip Stage 1 separation and reuse existing 5-stem WAV cache in cache_stems/<song_name>/.",
    )
    parser.add_argument(
        "--force-sep",
        action="store_true",
        help="Force Stage 1 separation even when a complete 5-stem WAV cache already exists.",
    )
    parser.add_argument(
        "--prep-only",
        action="store_true",
        help=(
            "Stop cleanly after Stage 1 (5-stem separation/cache) and Stage 2 "
            "(Beat This! tempo extraction). Useful for Milestone 2 validation."
        ),
    )
    parser.add_argument(
        "--quantize",
        nargs="?",
        const="auto",
        default="none",
        choices=QUANTIZE_MODES,
        help=(
            "MIDI quantization mode. Omit for unquantized ('none'); pass bare --quantize "
            "for instrument-aware differential quantization ('auto': drums 1/16, bass light 1/16, "
            "vocals untouched); or specify '1/16' / '1/8'."
        ),
    )
    parser.add_argument(
        "--gpu-concurrency",
        type=int,
        default=1,
        help="Maximum concurrent GPU inferences in PipelineRouter (default: 1 for T4/L4).",
    )
    parser.add_argument(
        "--vocal-model",
        default=DEFAULT_VOCAL_MODEL,
        help=f"Stage 1a vocal separation checkpoint (default: {DEFAULT_VOCAL_MODEL}).",
    )
    parser.add_argument(
        "--karaoke-model",
        default=DEFAULT_KARAOKE_MODEL,
        help=f"Optional --karaoke lead-vocal checkpoint (default: {DEFAULT_KARAOKE_MODEL}).",
    )
    parser.add_argument(
        "--demucs-model",
        default=DEFAULT_DEMUCS_MODEL,
        help=f"Stage 1b instrumental separation model (default: {DEFAULT_DEMUCS_MODEL}).",
    )
    parser.add_argument(
        "--beat-this-checkpoint",
        default=DEFAULT_BEAT_THIS_CHECKPOINT,
        help=f"Stage 2 Beat This! checkpoint name or path (default: {DEFAULT_BEAT_THIS_CHECKPOINT}).",
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> PipelineConfig:
    parser = build_parser()
    ns = parser.parse_args(argv)
    try:
        targets = parse_targets(ns.targets)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))

    try:
        return PipelineConfig(
            input_path=ns.input,
            drive_root=ns.drive_root,
            output_dir=ns.output,
            cache_dir=ns.cache_dir,
            model_dir=ns.model_dir,
            targets=targets,
            lang=ns.lang,
            karaoke=ns.karaoke,
            skip_sep=ns.skip_sep,
            force_sep=ns.force_sep,
            prep_only=ns.prep_only,
            quantize=ns.quantize,
            gpu_concurrency=ns.gpu_concurrency,
            vocal_model=ns.vocal_model,
            karaoke_model=ns.karaoke_model,
            demucs_model=ns.demucs_model,
            beat_this_checkpoint=ns.beat_this_checkpoint,
        )
    except ValueError as exc:
        parser.error(str(exc))


def prepare_workspace(config: PipelineConfig) -> ModelPaths:
    """Auto-create AudioToMidi/{models,input,cache_stems,output} dirs and configure cache env vars."""
    return config.ensure_workspace_dirs()


def create_default_router(
    config: PipelineConfig,
    *,
    memory_cleanup_hook: Callable[[], None] | None = None,
) -> PipelineRouter:
    """Create the default PipelineRouter populated with Vocals/Drums/Bass plugins."""
    router = PipelineRouter(
        gpu_concurrency=config.gpu_concurrency,
        max_workers=config.max_workers,
        memory_cleanup_hook=memory_cleanup_hook,
    )
    return register_default_transcribers(router)


def _log_prep_summary(stem_paths: StemPaths, tempo_ctx: TempoContext) -> None:
    sizes = {
        name: f"{path.stat().st_size / (1024 * 1024):.2f} MB"
        for name, path in stem_paths.as_dict().items()
    }
    downbeat_preview = [round(t, 3) for t in tempo_ctx.downbeats[:10]]
    logger.info("Stage 1+2 summary:")
    logger.info("  5-stem WAV cache sizes: %s", sizes)
    logger.info(
        "  TempoContext: bpm=%.2f, time_signature=%d/%d, beats=%d, downbeats=%d",
        tempo_ctx.bpm,
        tempo_ctx.time_signature[0],
        tempo_ctx.time_signature[1],
        len(tempo_ctx.beats),
        len(tempo_ctx.downbeats),
    )
    logger.info("  First downbeats (s): %s", downbeat_preview)


def run_pipeline(
    config: PipelineConfig,
    *,
    router: PipelineRouter | None = None,
    separator_fn: Callable[[PipelineConfig], StemPaths] | None = None,
    tempo_fn: Callable[[Path, PipelineConfig], TempoContext] | None = None,
    memory_cleanup_hook: Callable[[], None] | None = None,
) -> PipelineResult:
    """Execute the Audio-to-MIDI pipeline (Stages 1–2 with --prep-only, or all 4 stages)."""
    active_router: PipelineRouter | None = None
    if not config.prep_only:
        active_router = router or create_default_router(
            config,
            memory_cleanup_hook=memory_cleanup_hook,
        )
        # Fail fast before burning GPU time on Stage 1/2 if a target has no plugin.
        active_router.validate_targets(config.targets)

    prepare_workspace(config)

    # Stage 1: Two-stage cascade separation (or 5-stem cache reuse) + GPU cleanup
    stem_paths = resolve_stems(
        config,
        separator_fn=separator_fn,
        memory_cleanup_hook=memory_cleanup_hook,
    )

    # Stage 2: Global tempo & downbeat extraction (strictly from instrumental / mix, never vocals)
    tempo_source = stem_paths.instrumental
    tempo_ctx = extract_tempo(
        tempo_source,
        config,
        tempo_fn=tempo_fn,
        memory_cleanup_hook=memory_cleanup_hook,
    )
    _log_prep_summary(stem_paths, tempo_ctx)

    if config.prep_only:
        logger.info("--prep-only enabled: stopping cleanly after Stage 1 & Stage 2.")
        return PipelineResult(
            config=config,
            stem_paths=stem_paths,
            tempo_context=tempo_ctx,
            instruments={},
            export_result=None,
        )

    # Stage 3: On-demand parallel fan-out via PipelineRouter with GPU Semaphore
    assert active_router is not None
    instruments = active_router.run(stem_paths, tempo_ctx, config)

    # Stage 4: Tempo mapping, differential quantization, single-track & Type-1 merged MIDI export
    export_result = export_midis(
        instruments=instruments,
        tempo_ctx=tempo_ctx,
        output_dir=config.resolved_output_dir,
        quantize_mode=config.quantize,
    )
    note_summary = {name: len(inst.notes) for name, inst in instruments.items()}
    logger.info(
        "Pipeline finished! Note counts=%s, merged MIDI=%s",
        note_summary,
        export_result.merged_path,
    )

    return PipelineResult(
        config=config,
        stem_paths=stem_paths,
        tempo_context=tempo_ctx,
        instruments=instruments,
        export_result=export_result,
    )


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    config = parse_args(argv)
    try:
        run_pipeline(config)
    except Exception:
        logger.exception("AudioToMIDI pipeline failed")
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
