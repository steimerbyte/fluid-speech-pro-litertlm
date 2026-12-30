#!/usr/bin/env python3
"""Transcribe a WAV file with a MediaPipe AudioTranscriber .litertlm ASR bundle.

Usage: transcribe.py <model.litertlm> <audio.wav>
Prints the transcript on stdout; exits 0 only for non-empty text.
"""
import argparse
import sys
from pathlib import Path

import soundfile as sf
from mediapipe.tasks.python.audio import audio_transcriber
from mediapipe.tasks.python.core import base_options


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("audio", type=Path)
    args = parser.parse_args()

    if not args.model.is_file():
        print(f"model not found: {args.model}", file=sys.stderr)
        return 2
    if not args.audio.is_file():
        print(f"audio not found: {args.audio}", file=sys.stderr)
        return 2

    samples, sample_rate = sf.read(str(args.audio), dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)

    cache_dir = Path(__file__).resolve().parent / ".mediapipe_cache"
    cache_dir.mkdir(exist_ok=True)
    options = audio_transcriber.AudioTranscriberOptions(
        base_options=base_options.BaseOptions(
            model_asset_path=str(args.model),
            delegate=base_options.BaseOptions.Delegate.CPU,
        ),
        sample_rate_hz=int(sample_rate),
        enable_interim_results=False,
        cache_dir=str(cache_dir),
    )

    with audio_transcriber.AudioTranscriber.create_from_options(options) as transcriber:
        result = transcriber.transcribe(samples, end_of_stream=True)

    text = result.text.strip()
    if not text:
        return 1
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
