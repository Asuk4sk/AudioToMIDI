#!/usr/bin/env bash
# ==============================================================================
# Google Colab CLI Runner (googlecolab/google-colab-cli)
#
# Rules enforced:
# 1. Validates local arguments first and uses a unique per-run session name by
#    default so failed startups never stop unrelated active Colab sessions.
# 2. Arms EXIT cleanup for the session as soon as it is created so GPU compute
#    units are never burned while idle on success or failure.
# 3. Provisions session via `colab new`, mounts Google Drive via `colab drivemount`,
#    and executes Python via `colab exec -s <session> --timeout 0` from stdin.
# 4. All model weights, 5-stem caches, and MIDI outputs are written directly to
#    Google Drive (/content/drive/MyDrive/AudioToMidi/).
# ==============================================================================

set -euo pipefail

# Validate required local arguments before provisioning any remote session
INPUT_FILENAME="${1:?Usage: bash scripts/colab_run.sh <input_filename> [extra main.py args...]}"
shift

COLAB_GPU="${COLAB_GPU:-L4}"
SESSION_NAME="${COLAB_SESSION:-audio-midi-$(date +%Y%m%d%H%M%S)-$$}"
REPO_URL="${REPO_URL:-https://github.com/Asuk4sk/AudioToMIDI.git}"
REPO_BRANCH="${REPO_BRANCH:-main}"
DRIVE_MOUNT_POINT="${DRIVE_MOUNT_POINT:-/content/drive}"
DRIVE_ROOT="${AUDIO_TO_MIDI_ROOT:-/content/drive/MyDrive/AudioToMidi}"
REMOTE_WORK_DIR="/content/AudioToMIDI"

# Serialize parameters as base64-encoded JSON locally before allocating a GPU VM.
PAYLOAD_B64="$(
  python3 - "${REPO_URL}" "${REPO_BRANCH}" "${DRIVE_MOUNT_POINT}" "${DRIVE_ROOT}" "${INPUT_FILENAME}" "${REMOTE_WORK_DIR}" "$@" <<'PY'
import base64
import json
import sys

payload = {
    "repo_url": sys.argv[1],
    "repo_branch": sys.argv[2],
    "drive_mount_point": sys.argv[3],
    "drive_root": sys.argv[4],
    "input_filename": sys.argv[5],
    "remote_work_dir": sys.argv[6],
    "extra_args": sys.argv[7:],
}
raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
print(base64.b64encode(raw).decode("ascii"))
PY
)"

SESSION_CREATED=0
cleanup() {
  if [[ "${SESSION_CREATED}" -eq 1 ]]; then
    echo "[colab_run] Stopping Colab session '${SESSION_NAME}'..."
    colab stop -s "${SESSION_NAME}" || true
  fi
}
trap cleanup EXIT

echo "[colab_run] Provisioning session '${SESSION_NAME}' (GPU=${COLAB_GPU})..."
colab new -s "${SESSION_NAME}" --gpu "${COLAB_GPU}"
SESSION_CREATED=1

echo "[colab_run] Mounting Google Drive at ${DRIVE_MOUNT_POINT}..."
colab drivemount -s "${SESSION_NAME}" "${DRIVE_MOUNT_POINT}"

echo "[colab_run] Executing pipeline via 'colab exec -s ${SESSION_NAME} --timeout 0'..."
colab exec -s "${SESSION_NAME}" --timeout 0 <<PYEOF
import base64
import json
import os
import subprocess
import time
from pathlib import Path

CFG = json.loads(base64.b64decode("${PAYLOAD_B64}").decode("utf-8"))
drive_mount = Path(CFG["drive_mount_point"])
drive_root = Path(CFG["drive_root"])
repo_dir = Path(CFG["remote_work_dir"])
input_path = drive_root / "input" / CFG["input_filename"]

if not (drive_mount / "MyDrive").is_dir():
    raise RuntimeError(f"Google Drive is not mounted at {drive_mount}")

model_dir = drive_root / "models"
os.environ["AUDIO_TO_MIDI_ROOT"] = str(drive_root)
os.environ["HF_HOME"] = str(model_dir / "huggingface")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(model_dir / "huggingface" / "hub")
os.environ["TORCH_HOME"] = str(model_dir / "torch")
os.environ["AUDIO_SEPARATOR_MODEL_DIR"] = str(model_dir / "audio_separator")
os.environ["GAME_MODEL_DIR"] = str(model_dir / "game")

try:
    if (repo_dir / ".git").is_dir():
        subprocess.run(["git", "-C", str(repo_dir), "fetch", "--all", "--prune"], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "checkout", CFG["repo_branch"]], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "pull", "--ff-only", "origin", CFG["repo_branch"]], check=True)
    else:
        subprocess.run(["git", "clone", "--branch", CFG["repo_branch"], CFG["repo_url"], str(repo_dir)], check=True)

    subprocess.run(["bash", "scripts/colab_setup.sh"], cwd=str(repo_dir), check=True)

    cmd = [
        "python3",
        "-u",
        "main.py",
        "--drive-root",
        str(drive_root),
        "--input",
        str(input_path),
        *CFG["extra_args"],
    ]
    subprocess.run(cmd, cwd=str(repo_dir), check=True)
finally:
    os.sync()
    try:
        from google.colab import drive
        drive.flush_and_unmount()
        time.sleep(3)
    except Exception as exc:
        print(f"[colab_run] Note: flush_and_unmount skipped/warned: {exc}", flush=True)
PYEOF

echo "[colab_run] Finished writing artifacts to ${DRIVE_ROOT}/output/. Session '${SESSION_NAME}' will stop via EXIT trap."
