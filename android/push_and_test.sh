#!/usr/bin/env bash
# Push omni_runner + libwebgpu_dawn.so + .litertlm + WAVs to an adb Android device
# and run the LiteRT-LM omni_runner ASR smoke test (CPU backend).
#
# Usage:
#   ./push_and_test.sh [--model PATH] [--runner PATH] [--clean] [MODEL_PATH] [WAV ...]
#
# Defaults:
#   model  = <script dir>/../fluid-speech-pro_int8_8s.litertlm
#            (a positional argument that is not a .wav overrides it)
#   runner = <script dir>/omni_runner
#   dawn   = <script dir>/libwebgpu_dawn.so
#   wavs   = all <script dir>/testaudio/*.wav
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEVICE_DIR="/data/local/tmp/fluid-speech-pro"
MODEL_NAME="parakeet-tdt"
DEFAULT_MODEL="$SCRIPT_DIR/../fluid-speech-pro_int8_8s.litertlm"

MODEL="$DEFAULT_MODEL"
RUNNER="$SCRIPT_DIR/omni_runner"
DAWN="$SCRIPT_DIR/libwebgpu_dawn.so"
CLEAN=0
WAVS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)  MODEL="$2"; shift 2 ;;
    --runner) RUNNER="$2"; shift 2 ;;
    --clean)  CLEAN=1; shift ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    -*) echo "Unknown option: $1" >&2; exit 2 ;;
    *)
      if [[ "$1" == *.wav ]]; then WAVS+=("$1"); else MODEL="$1"; fi
      shift ;;
  esac
done

if [[ ${#WAVS[@]} -eq 0 ]]; then
  mapfile -t WAVS < <(find "$SCRIPT_DIR/testaudio" -maxdepth 1 -name '*.wav' | sort)
fi

for required in "$MODEL" "$RUNNER" "$DAWN"; do
  if [[ ! -f "$required" ]]; then
    echo "ERROR: missing file: $required" >&2
    exit 1
  fi
done
if [[ ${#WAVS[@]} -eq 0 ]]; then
  echo "ERROR: no test WAVs found (expected $SCRIPT_DIR/testaudio/*.wav)" >&2
  exit 1
fi

mapfile -t DEVICES < <(adb devices | awk 'NR>1 && $2=="device" {print $1}')
if [[ ${#DEVICES[@]} -eq 0 ]]; then
  echo "ERROR: no adb device in 'device' state:" >&2
  adb devices -l >&2
  exit 1
fi
SERIAL="${ANDROID_SERIAL:-${DEVICES[0]}}"
ADB=(adb -s "$SERIAL")
echo "Device: $SERIAL ($("${ADB[@]}" shell getprop ro.product.model | tr -d '\r'), $("${ADB[@]}" shell getprop ro.product.cpu.abi | tr -d '\r'), Android $("${ADB[@]}" shell getprop ro.build.version.release | tr -d '\r'))"

"${ADB[@]}" shell "mkdir -p '$DEVICE_DIR'"

# Model: skip re-push if remote size already matches local size.
MODEL_BASE="$(basename "$MODEL")"
LOCAL_MODEL_SIZE="$(stat -c %s "$MODEL")"
REMOTE_MODEL_SIZE="$("${ADB[@]}" shell "stat -c %s '$DEVICE_DIR/$MODEL_BASE' 2>/dev/null" | tr -d '\r' || true)"
if [[ "$REMOTE_MODEL_SIZE" != "$LOCAL_MODEL_SIZE" ]]; then
  echo "Pushing model $MODEL_BASE ($LOCAL_MODEL_SIZE bytes)..."
  "${ADB[@]}" push "$MODEL" "$DEVICE_DIR/$MODEL_BASE"
else
  echo "Model already on device ($MODEL_BASE, $LOCAL_MODEL_SIZE bytes), skipping push."
fi

echo "Pushing runner + libwebgpu_dawn.so..."
"${ADB[@]}" push "$RUNNER" "$DAWN" "$DEVICE_DIR/"
"${ADB[@]}" shell "chmod 755 '$DEVICE_DIR/$(basename "$RUNNER")'"

for wav in "${WAVS[@]}"; do
  if [[ ! -f "$wav" ]]; then echo "ERROR: missing WAV: $wav" >&2; exit 1; fi
  wav_base="$(basename "$wav")"
  "${ADB[@]}" push "$wav" "$DEVICE_DIR/$wav_base" >/dev/null
  echo "=== ASR: $wav_base ==="
  out_base="${wav_base%.wav}.txt"
  "${ADB[@]}" shell "cd '$DEVICE_DIR' && LD_LIBRARY_PATH=. ./$(basename "$RUNNER") \
    --backend=cpu --model_name=$MODEL_NAME \
    --model_path='$DEVICE_DIR/$MODEL_BASE' --cache_dir=. \
    --audio_path='$DEVICE_DIR/$wav_base' --output_path='$DEVICE_DIR/$out_base' \
    && echo '--- transcript ---' && cat '$DEVICE_DIR/$out_base'"
  echo
done

if [[ "$CLEAN" -eq 1 ]]; then
  echo "Cleaning $DEVICE_DIR ..."
  "${ADB[@]}" shell "rm -rf '$DEVICE_DIR'"
fi
