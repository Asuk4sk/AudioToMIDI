"""Validation tests for .gitignore boundaries and Colab scaffolding red lines."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_gitignore_blocks_weights_media_and_data_dirs() -> None:
    ignored_samples = [
        "models/huggingface/model.safetensors",
        "checkpoints/weights.ckpt",
        "weights/model.pth",
        "model.onnx",
        "input/demo.wav",
        "demo.mp3",
        "demo.flac",
        "cache_stems/demo/vocals.wav",
        "output/demo/merged_all.mid",
        "vocals.mid",
    ]
    for sample in ignored_samples:
        proc = subprocess.run(
            ["git", "check-ignore", "--quiet", sample],
            cwd=str(REPO_ROOT),
            check=False,
        )
        assert proc.returncode == 0, f"Expected .gitignore to ignore {sample!r}"

    tracked_code_samples = [
        "main.py",
        "core/types.py",
        "core/router.py",
        "stages/assembler.py",
        "scripts/colab_setup.sh",
        "scripts/colab_run.sh",
        "notebooks/colab_runner.ipynb",
        "requirements.txt",
    ]
    for sample in tracked_code_samples:
        proc = subprocess.run(
            ["git", "check-ignore", "--quiet", sample],
            cwd=str(REPO_ROOT),
            check=False,
        )
        assert proc.returncode != 0, f"Source file {sample!r} must NOT be ignored by .gitignore"


def test_colab_setup_script_syntax_and_redlines() -> None:
    script = REPO_ROOT / "scripts" / "colab_setup.sh"
    assert script.is_file()

    syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    text = script.read_text(encoding="utf-8")
    assert "assert torch.cuda.is_available(), 'CUDA unavailable!'" in text
    assert "command -v ffmpeg" in text
    assert "apt-get install -y" in text and "ffmpeg" in text
    assert "HF_HOME=" in text
    assert "TORCH_HOME=" in text
    assert "AUDIO_SEPARATOR_MODEL_DIR=" in text
    assert "GAME_MODEL_DIR=" in text
    assert "/content/drive/MyDrive/AudioToMidi" in text
    assert "PRE_TORCH_VERSION" in text and "POST_TORCH_VERSION" in text
    assert "TORCH_CONSTRAINTS" in text
    assert "audio-separator[gpu]" in text
    assert "CPJKU/beat_this" in text and "--no-deps" in text
    assert "torchfcpe" in text
    assert "xavriley/ADTOF-pytorch" in text
    assert "tensorflow" not in text.lower() or "never install tensorflow" in text.lower()

    # Ensure script and requirements never install tensorflow or reinstall torch
    req_text = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "torch" not in req_text or "never declare torch" in req_text
    for line in req_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        assert not stripped.startswith(("torch", "torchaudio", "torchvision", "tensorflow"))


def test_colab_run_script_syntax_and_exit_trap() -> None:
    script = REPO_ROOT / "scripts" / "colab_run.sh"
    assert script.is_file()

    syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    text = script.read_text(encoding="utf-8")
    assert "trap 'colab stop -s audio-midi' EXIT" in text
    assert "/content/drive/MyDrive/AudioToMidi" in text


def test_colab_runner_notebook_has_ordered_teardown_failsafe() -> None:
    nb_path = REPO_ROOT / "notebooks" / "colab_runner.ipynb"
    assert nb_path.is_file()

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 3

    final_source = "".join(code_cells[-1]["source"])
    assert "try:" in final_source
    assert "finally:" in final_source

    idx_finally = final_source.index("finally:")
    idx_flush = final_source.index("drive.flush_and_unmount()")
    idx_sleep = final_source.index("time.sleep(3)")
    idx_unassign = final_source.index("runtime.unassign()")

    assert idx_finally < idx_flush < idx_sleep < idx_unassign
