#!/usr/bin/env bash
# ==============================================================================
# Google Colab Incremental Environment Setup (L4 / T4 CUDA Linux)
#
# Rules enforced:
# 1. Redirect all pretrained model caches to Google Drive (/content/drive/MyDrive/AudioToMidi/models).
# 2. NEVER overwrite, downgrade, or reinstall Colab's native CUDA PyTorch stack.
# 3. NEVER install TensorFlow (pure PyTorch / ONNX Runtime only).
# 4. Enforce hard self-checks for CUDA availability and ffmpeg before exit.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

# ------------------------------------------------------------------------------
# 1. Google Drive Workspace & Model Cache Environment Redirection
# ------------------------------------------------------------------------------
export AUDIO_TO_MIDI_ROOT="${AUDIO_TO_MIDI_ROOT:-/content/drive/MyDrive/AudioToMidi}"
MODEL_DIR="${AUDIO_TO_MIDI_ROOT}/models"

export HF_HOME="${MODEL_DIR}/huggingface"
export HUGGINGFACE_HUB_CACHE="${HF_HOME}/hub"
export TORCH_HOME="${MODEL_DIR}/torch"
export AUDIO_SEPARATOR_MODEL_DIR="${MODEL_DIR}/audio_separator"
export GAME_MODEL_DIR="${MODEL_DIR}/game"

mkdir -p \
  "${HF_HOME}" \
  "${HUGGINGFACE_HUB_CACHE}" \
  "${TORCH_HOME}" \
  "${TORCH_HOME}/hub" \
  "${AUDIO_SEPARATOR_MODEL_DIR}" \
  "${GAME_MODEL_DIR}" \
  "${AUDIO_TO_MIDI_ROOT}/input" \
  "${AUDIO_TO_MIDI_ROOT}/cache_stems" \
  "${AUDIO_TO_MIDI_ROOT}/output"

# Persist env exports for subsequent shell invocations in the same Colab VM
cat > /tmp/audio_to_midi_env.sh <<EOF
export AUDIO_TO_MIDI_ROOT="${AUDIO_TO_MIDI_ROOT}"
export HF_HOME="${HF_HOME}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE}"
export TORCH_HOME="${TORCH_HOME}"
export AUDIO_SEPARATOR_MODEL_DIR="${AUDIO_SEPARATOR_MODEL_DIR}"
export GAME_MODEL_DIR="${GAME_MODEL_DIR}"
EOF

echo "[setup] Workspace root: ${AUDIO_TO_MIDI_ROOT}"
echo "[setup] HF_HOME=${HF_HOME}"
echo "[setup] TORCH_HOME=${TORCH_HOME}"
echo "[setup] AUDIO_SEPARATOR_MODEL_DIR=${AUDIO_SEPARATOR_MODEL_DIR}"

# ------------------------------------------------------------------------------
# 2. System Dependency Check: ffmpeg
# ------------------------------------------------------------------------------
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "[setup] ffmpeg not found; installing via apt-get..."
  apt-get update -qq
  apt-get install -y -qq ffmpeg
fi
ffmpeg -version | head -n 1

# ------------------------------------------------------------------------------
# 3. Protect Native Colab CUDA PyTorch & Install Incremental Dependencies
# ------------------------------------------------------------------------------
PRE_TORCH_VERSION="$(python -c 'import torch; print(torch.__version__)')"
PRE_TORCHAUDIO_VERSION="$(python -c 'import importlib.metadata as m; print(m.version("torchaudio"))' 2>/dev/null || echo 'none')"
echo "[setup] Detected Colab native torch=${PRE_TORCH_VERSION}, torchaudio=${PRE_TORCHAUDIO_VERSION}"

# Pin pre-installed PyTorch stack so pip refuses to downgrade or overwrite Colab CUDA wheels
TORCH_CONSTRAINTS="/tmp/colab_torch_constraints.txt"
python -c '
import importlib.metadata as m
for pkg in ("torch", "torchaudio", "torchvision"):
    try:
        print(f"{pkg}=={m.version(pkg)}")
    except m.PackageNotFoundError:
        pass
' > "${TORCH_CONSTRAINTS}"

# 3a. Lightweight core dependencies + Milestone 2 separation runtime (audio-separator[gpu])
echo "[setup] Installing core & Stage 1 audio-separator[gpu] dependencies (preserving native torch)..."
python -m pip install -q --no-cache-dir --upgrade-strategy only-if-needed \
  -c "${TORCH_CONSTRAINTS}" \
  -r "${REPO_ROOT}/requirements.txt" \
  soxr soundfile "audio-separator[gpu]"

# 3b. Milestone 2 tempo/downbeat model: CPJKU/beat_this (pure PyTorch; --no-deps protects torch/torchaudio)
echo "[setup] Installing Stage 2 CPJKU/beat_this (--no-deps)..."
python -m pip install -q --no-cache-dir --no-deps \
  "https://github.com/CPJKU/beat_this/archive/main.zip"

# 3c. Milestone 3 stem transcription plugins (pure PyTorch / ONNX Runtime; zero TensorFlow)
# - Vocals (openvpi/GAME v1.0.3 ONNX): uses onnxruntime-gpu already installed via audio-separator[gpu]
# - Drums (xavriley/ADTOF-pytorch): pure PyTorch; deps (torch, librosa, pretty_midi, numpy) already present
# - Bass (CNChTu/FCPE -> torchfcpe): pure PyTorch; install local-attention under torch pin, then --no-deps
echo "[setup] Installing Stage 3 transcription plugins (ADTOF-pytorch, torchfcpe) without modifying torch..."
python -m pip install -q --no-cache-dir --upgrade-strategy only-if-needed \
  -c "${TORCH_CONSTRAINTS}" \
  local-attention
python -m pip install -q --no-cache-dir --no-deps \
  torchfcpe \
  "https://github.com/xavriley/ADTOF-pytorch/archive/main.zip"

if [[ -f "${REPO_ROOT}/requirements-colab-ml.txt" ]]; then
  echo "[setup] Installing optional extra ML packages (--no-deps)..."
  python -m pip install -q --no-cache-dir --no-deps -r "${REPO_ROOT}/requirements-colab-ml.txt"
fi

# Verify native PyTorch & torchaudio were NOT modified or overwritten
POST_TORCH_VERSION="$(python -c 'import torch; print(torch.__version__)')"
POST_TORCHAUDIO_VERSION="$(python -c 'import importlib.metadata as m; print(m.version("torchaudio"))' 2>/dev/null || echo 'none')"
if [[ "${PRE_TORCH_VERSION}" != "${POST_TORCH_VERSION}" ]]; then
  echo "[setup] ERROR: Native Colab torch changed (${PRE_TORCH_VERSION} -> ${POST_TORCH_VERSION})!" >&2
  exit 1
fi
if [[ "${PRE_TORCHAUDIO_VERSION}" != "${POST_TORCHAUDIO_VERSION}" ]]; then
  echo "[setup] ERROR: Native Colab torchaudio changed (${PRE_TORCHAUDIO_VERSION} -> ${POST_TORCHAUDIO_VERSION})!" >&2
  exit 1
fi

# ------------------------------------------------------------------------------
# 4. Mandatory Hard Self-Checks (CUDA + ffmpeg + Stage 1/2/3 imports)
# ------------------------------------------------------------------------------
python -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable!'"
command -v ffmpeg >/dev/null 2>&1 || { echo "[setup] ERROR: ffmpeg unavailable!" >&2; exit 1; }
python -c "import pretty_midi, audio_separator, beat_this, onnxruntime, adtof_pytorch, torchfcpe; print('[setup] All M1-M3 imports verified.')"

echo "[setup] Self-check passed: CUDA is available (torch ${POST_TORCH_VERSION}) and ffmpeg is ready."
