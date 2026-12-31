#!/usr/bin/env python3
"""CPU-Benchmark Fluid Speech Pro int8 vs. Stock Parakeet int8 (+ Fluid fp32) mit sherpa-onnx.

Interleaved: alle Modelle pro Runde abwechselnd, damit Hintergrundlast die Ratio nicht verzerrt.
Misst Wanduhr- und Prozess-CPU-Zeit; berichtet Median/Min/Mean.
"""
import argparse
import json
import os
import statistics
import sys
import time

import soundfile as sf
import sherpa_onnx

HERE = os.path.dirname(os.path.abspath(__file__))
ONNX_DIR = os.path.dirname(HERE)
AUDIO_DIR = os.path.join(ONNX_DIR, "verify", "audio")

MODELS = {
    "fluid_dyn": {
        "encoder": os.path.join(HERE, "encoder.int8.onnx"),
        "decoder": os.path.join(HERE, "decoder.int8.onnx"),
        "joiner": os.path.join(HERE, "joiner.int8.onnx"),
        "tokens": os.path.join(HERE, "tokens.txt"),
    },
    "fluid_int8": {
        "encoder": os.path.join(HERE, "models", "fluid_wo", "encoder.int8.onnx"),
        "decoder": os.path.join(HERE, "models", "fluid_wo", "decoder.int8.onnx"),
        "joiner": os.path.join(HERE, "models", "fluid_wo", "joiner.int8.onnx"),
        "tokens": os.path.join(HERE, "models", "fluid_wo", "tokens.txt"),
    },
    "stock_int8": {
        "encoder": os.path.join(HERE, "models", "stock_int8", "encoder.int8.onnx"),
        "decoder": os.path.join(HERE, "models", "stock_int8", "decoder.int8.onnx"),
        "joiner": os.path.join(HERE, "models", "stock_int8", "joiner.int8.onnx"),
        "tokens": os.path.join(HERE, "models", "stock_int8", "tokens.txt"),
    },
    "fluid_fp32": {
        "encoder": os.path.join(HERE, "models", "fluid_fp32", "encoder-model.onnx"),
        "decoder": os.path.join(HERE, "models", "fluid_fp32", "decoder.onnx"),
        "joiner": os.path.join(HERE, "models", "fluid_fp32", "joiner.onnx"),
        "tokens": os.path.join(HERE, "models", "fluid_fp32", "vocab.txt"),
    },
}


def make_recognizer(paths, num_threads):
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=paths["encoder"],
        decoder=paths["decoder"],
        joiner=paths["joiner"],
        tokens=paths["tokens"],
        model_type="nemo_transducer",
        num_threads=num_threads,
        sample_rate=16000,
        feature_dim=128,
        dither=0.0,
        decoding_method="greedy_search",
    )


def decode_once(recognizer, sample_rate, audio):
    stream = recognizer.create_stream()
    stream.accept_waveform(sample_rate, audio)
    t0 = time.perf_counter()
    c0 = time.process_time()
    recognizer.decode_stream(stream)
    wall = time.perf_counter() - t0
    cpu = time.process_time() - c0
    return wall, cpu, stream.result.text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["fluid_dyn", "stock_int8", "fluid_int8"])
    ap.add_argument("--clips", nargs="+", default=["de_de_1", "de_de_2", "en_us_1", "en_us_2"])
    ap.add_argument("--threads", nargs="+", type=int, default=[2])
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "results_dyn_t2.json"))
    args = ap.parse_args()

    model_names = [m for m in args.models if all(os.path.exists(p) for p in MODELS[m].values())]
    results = []
    for num_threads in args.threads:
        recognizers = {m: make_recognizer(MODELS[m], num_threads) for m in model_names}
        for clip in args.clips:
            audio, sample_rate = sf.read(os.path.join(AUDIO_DIR, clip + ".wav"), dtype="float32")
            duration = len(audio) / sample_rate
            texts = {}
            for m in model_names:
                _, _, warmup_text = decode_once(recognizers[m], sample_rate, audio)
                texts[m] = warmup_text
            wall_runs = {m: [] for m in model_names}
            cpu_runs = {m: [] for m in model_names}
            for _ in range(args.runs):
                for m in model_names:
                    wall, cpu, text = decode_once(recognizers[m], sample_rate, audio)
                    wall_runs[m].append(wall)
                    cpu_runs[m].append(cpu)
                    texts[m] = text
            for m in model_names:
                walls = wall_runs[m]
                median = statistics.median(walls)
                rec = {
                    "model": m,
                    "clip": clip,
                    "duration_s": round(duration, 3),
                    "threads": num_threads,
                    "runs_wall_s": [round(x, 4) for x in walls],
                    "runs_cpu_s": [round(x, 4) for x in cpu_runs[m]],
                    "median_s": round(median, 4),
                    "min_s": round(min(walls), 4),
                    "median_rtf": round(median / duration, 4),
                    "min_rtf": round(min(walls) / duration, 4),
                    "cpu_per_wall": round(statistics.median(cpu_runs[m]) / median, 2),
                    "text": texts[m].strip(),
                }
                results.append(rec)
                print(f"{m:10s} {clip:8s} t={num_threads} dur={duration:5.2f}s "
                      f"wall={rec['runs_wall_s']} med={median:5.3f}s min={min(walls):5.3f}s "
                      f"rtf={rec['median_rtf']:.3f} cpu/wall={rec['cpu_per_wall']:.2f} | {texts[m][:50]}",
                      flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
