#!/usr/bin/env bash
# ==============================================================================
# Google Colab CLI Runner Template (google-colab-cli)
#
# Rules enforced:
# 1. Mandatory EXIT trap immediately shuts down the Colab GPU session on success
#    or failure so compute units are never burned while idle.
# 2. All model weights, 5-stem caches, and MIDI outputs are written directly to
#    Google Drive (/content/drive/MyDrive/AudioToMidi/) — never left solely on
#    the ephemeral /content/ VM disk.
# ==============================================================================

set -euo pipefail

# Mandatory GPU auto-release failsafe: always stop session on exit/error
trap 'colab stop -s audio-midi' EXIT

REPO_URL="${REPO_URL:-https://github.com/Asuk4sk/AudioToMIDI.git}"
REPO_BRANCH="${REPO_BRANCH:-main}"
DRIVE_ROOT="${AUDIO_TO_MIDI_ROOT:-/content/drive/MyDrive/AudioToMidi}"
INPUT_FILENAME="${1:?Usage: bash scripts/colab_run.sh <input_filename> [extra main.py args...]}"
shift

REMOTE_WORK_DIR="/content/AudioToMIDI"

# Safely shell-escape filenames (handles spaces and Unicode characters) and extra args
Q_REPO_URL="$(printf '%q' "${REPO_URL}")"
Q_REPO_BRANCH="$(printf '%q' "${REPO_BRANCH}")"
Q_DRIVE_ROOT="$(printf '%q' "${DRIVE_ROOT}")"
Q_DRIVE_PARENT="$(printf '%q' "${DRIVE_ROOT%/*}")"
Q_INPUT_PATH="$(printf '%q' "${DRIVE_ROOT}/input/${INPUT_FILENAME}")"
Q_REMOTE_WORK_DIR="$(printf '%q' "${REMOTE_WORK_DIR}")"

Q_EXTRA_ARGS=""
for arg in "$@"; do
  Q_EXTRA_ARGS+=" $(printf '%q' "${arg}")"
done

echo "[colab_run] Starting session 'audio-midi' (auto-stop trap armed)..."
colab start -s audio-midi --gpu l4

colab exec -s audio-midi -- bash -lc "
set -euo pipefail
if [[ ! -d ${Q_DRIVE_PARENT} ]]; then
  echo '[colab_run] ERROR: Google Drive must be mounted at /content/drive before running.' >&2
  exit 1
fi

if [[ -d ${Q_REMOTE_WORK_DIR}/.git ]]; then
  git -C ${Q_REMOTE_WORK_DIR} fetch --all --prune
  git -C ${Q_REMOTE_WORK_DIR} checkout ${Q_REPO_BRANCH}
  git -C ${Q_REMOTE_WORK_DIR} pull --ff-only origin ${Q_REPO_BRANCH}
else
  git clone --branch ${Q_REPO_BRANCH} ${Q_REPO_URL} ${Q_REMOTE_WORK_DIR}
fi

cd ${Q_REMOTE_WORK_DIR}
export AUDIO_TO_MIDI_ROOT=${Q_DRIVE_ROOT}
bash scripts/colab_setup.sh
source /tmp/audio_to_midi_env.sh

python main.py \
  --drive-root ${Q_DRIVE_ROOT} \
  --input ${Q_INPUT_PATH}${Q_EXTRA_ARGS}

sync
"

echo "[colab_run] Finished writing artifacts to ${DRIVE_ROOT}/output/. Session will stop via EXIT trap."
