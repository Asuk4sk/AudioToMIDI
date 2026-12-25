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


def test_colab_run_script_syntax_and_mock_cli_execution(tmp_path: Path) -> None:
    """Regression test for P1 #5: exact google-colab-cli flags, unique session, and scoped EXIT cleanup."""
    import base64
    import os
    import re

    script = REPO_ROOT / "scripts" / "colab_run.sh"
    assert script.is_file()

    syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    text = script.read_text(encoding="utf-8")
    assert "trap cleanup EXIT" in text
    assert "/content/drive/MyDrive/AudioToMidi" in text

    # Build a mock `colab` binary to record exact CLI invocations and simulate failures
    log_path = tmp_path / "colab_calls.jsonl"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    mock_colab = bin_dir / "colab"
    mock_colab.write_text(
        f"""#!/usr/bin/env python3
import json, os, sys
subcmd = sys.argv[1] if len(sys.argv) >= 2 else ""
stdin_data = sys.stdin.read() if subcmd == "exec" else ""
with open({str(log_path)!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({{"argv": sys.argv[1:], "stdin": stdin_data}}) + "\\n")
fail_on = os.environ.get("MOCK_FAIL_SUBCMD", "")
if fail_on and subcmd == fail_on:
    sys.exit(42)
""",
        encoding="utf-8",
    )
    mock_colab.chmod(0o755)

    base_env = os.environ.copy()
    base_env["PATH"] = f"{bin_dir}:{base_env['PATH']}"
    base_env.pop("COLAB_SESSION", None)

    def _read_calls() -> list[dict[str, object]]:
        if not log_path.exists():
            return []
        return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]

    # 1. Missing required input filename -> fails locally, NEVER invokes `colab stop`
    proc_missing = subprocess.run(
        ["bash", str(script)],
        cwd=str(REPO_ROOT),
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing.returncode != 0
    assert _read_calls() == []

    # 2. `colab new` fails -> NEVER calls `colab stop` on an uncreated/unrelated session
    env_fail_new = base_env.copy()
    env_fail_new["MOCK_FAIL_SUBCMD"] = "new"
    proc_fail_new = subprocess.run(
        ["bash", str(script), "song.wav"],
        cwd=str(REPO_ROOT),
        env=env_fail_new,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_fail_new.returncode == 42
    calls_fail_new = _read_calls()
    assert len(calls_fail_new) == 1
    assert calls_fail_new[0]["argv"][0] == "new"
    log_path.unlink()

    # 3. `colab drivemount` fails AFTER `colab new` -> MUST stop ONLY the newly created session
    env_fail_mount = base_env.copy()
    env_fail_mount["MOCK_FAIL_SUBCMD"] = "drivemount"
    proc_fail_mount = subprocess.run(
        ["bash", str(script), "song.wav"],
        cwd=str(REPO_ROOT),
        env=env_fail_mount,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_fail_mount.returncode == 42
    calls_fail_mount = _read_calls()
    mount_session = calls_fail_mount[0]["argv"][2]
    assert mount_session.startswith("audio-midi-")
    assert [c["argv"] for c in calls_fail_mount] == [
        ["new", "-s", mount_session, "--gpu", "L4"],
        ["drivemount", "-s", mount_session, "/content/drive"],
        ["stop", "-s", mount_session],
    ]
    log_path.unlink()

    # 4. `colab exec` fails -> MUST still stop the created session
    env_fail_exec = base_env.copy()
    env_fail_exec["MOCK_FAIL_SUBCMD"] = "exec"
    proc_fail_exec = subprocess.run(
        ["bash", str(script), "broken.wav"],
        cwd=str(REPO_ROOT),
        env=env_fail_exec,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_fail_exec.returncode == 42
    calls_fail_exec = _read_calls()
    exec_session = calls_fail_exec[0]["argv"][2]
    assert exec_session != mount_session
    assert calls_fail_exec[-1]["argv"] == ["stop", "-s", exec_session]
    log_path.unlink()

    # 5. Happy path with spaces & fullwidth Unicode filename
    proc = subprocess.run(
        ["bash", str(script), "140 God knows．．．.flac", "--lang", "ja", "--quantize", "auto"],
        cwd=str(REPO_ROOT),
        env=base_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    calls = _read_calls()
    happy_session = calls[0]["argv"][2]
    assert happy_session.startswith("audio-midi-")
    assert [c["argv"] for c in calls] == [
        ["new", "-s", happy_session, "--gpu", "L4"],
        ["drivemount", "-s", happy_session, "/content/drive"],
        ["exec", "-s", happy_session, "--timeout", "0"],
        ["stop", "-s", happy_session],
    ]
    exec_code = str(calls[2]["stdin"])
    compile(exec_code, "<colab_exec>", "exec")
    assert "drive.flush_and_unmount()" in exec_code
    m = re.search(r'b64decode\("([A-Za-z0-9+/=]+)"\)', exec_code)
    assert m is not None
    decoded_cfg = json.loads(base64.b64decode(m.group(1)).decode("utf-8"))
    assert decoded_cfg["input_filename"] == "140 God knows．．．.flac"
    assert decoded_cfg["extra_args"] == ["--lang", "ja", "--quantize", "auto"]


def test_colab_runner_notebook_has_ordered_teardown_failsafe() -> None:
    """Regression test for P1 #4 and P2 #10: unified try/finally, nested unassign, SKIP_SEP=False."""
    nb_path = REPO_ROOT / "notebooks" / "colab_runner.ipynb"
    assert nb_path.is_file()

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) == 2

    # P2 #10: SKIP_SEP defaults to False so brand-new songs auto-separate cleanly
    params_source = "".join(code_cells[0]["source"])
    assert "SKIP_SEP = False" in params_source

    # P1 #4: Mount, setup, and inference are all inside one try block, with nested finally
    # guaranteeing runtime.unassign() even if drive.flush_and_unmount() raises.
    runner_source = "".join(code_cells[1]["source"])
    compile(runner_source, "<colab_runner>", "exec")

    idx_try = runner_source.index("try:\n    # 1. Mount Google Drive")
    idx_mount = runner_source.index('drive.mount("/content/drive")')
    idx_setup = runner_source.index('"scripts/colab_setup.sh"')
    idx_main = runner_source.index('"main.py"')
    idx_outer_finally = runner_source.index("\nfinally:\n")
    idx_flush = runner_source.index("drive.flush_and_unmount()", idx_outer_finally)
    idx_sleep = runner_source.index("time.sleep(3)", idx_flush)
    idx_inner_finally = runner_source.index("    finally:\n", idx_sleep)
    idx_unassign = runner_source.index("runtime.unassign()", idx_inner_finally)

    assert idx_try < idx_mount < idx_setup < idx_main < idx_outer_finally < idx_flush < idx_sleep < idx_inner_finally < idx_unassign

    # Simulate execution where setup fails AND drive.flush_and_unmount() raises -> unassign MUST still run
    import sys
    import types

    events: list[str] = []

    class FakeDrive:
        @staticmethod
        def mount(path: str) -> None:
            events.append("mount")

        @staticmethod
        def flush_and_unmount() -> None:
            events.append("flush_fail")
            raise RuntimeError("FUSE transport disconnected")

    class FakeRuntime:
        @staticmethod
        def unassign() -> None:
            events.append("unassign")

    fake_google = types.ModuleType("google")
    fake_colab = types.ModuleType("google.colab")
    fake_colab.drive = FakeDrive  # type: ignore[attr-defined]
    fake_colab.runtime = FakeRuntime  # type: ignore[attr-defined]
    fake_google.colab = fake_colab  # type: ignore[attr-defined]

    old_google = sys.modules.get("google")
    old_colab = sys.modules.get("google.colab")
    sys.modules["google"] = fake_google
    sys.modules["google.colab"] = fake_colab
    try:
        ns: dict[str, object] = {}
        exec(params_source, ns)
        ns["DRIVE_ROOT"] = str(REPO_ROOT / ".pytest_cache" / "nb_sim_drive")
        ns["REPO_URL"] = "invalid://force-failure"
        try:
            exec(runner_source, ns)
        except Exception:
            pass
    finally:
        if old_google is None:
            sys.modules.pop("google", None)
        else:
            sys.modules["google"] = old_google
        if old_colab is None:
            sys.modules.pop("google.colab", None)
        else:
            sys.modules["google.colab"] = old_colab

    assert events == ["mount", "flush_fail", "unassign"]
