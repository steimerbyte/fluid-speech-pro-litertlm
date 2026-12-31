#!/usr/bin/env python3
"""WER-Eval: Fluid-Speech-Pro-ONNX-Varianten vs. Stock Parakeet TDT 0.6B v3 int8 (sherpa-onnx).

Manifest: JSONL mit {"lang","id","audio","ref"}. Ausgabe: JSONL-Transkripte + Summary JSON/MD.
"""
import argparse
import json
import os
import random
import re
import subprocess
import sys
import time
import unicodedata

import numpy as np
import soundfile as sf
import sherpa_onnx

HERE = os.path.dirname(os.path.abspath(__file__))
ONNX_DIR = os.path.dirname(HERE)

MODELS = {
    "fluid_dyn": {
        "encoder": os.path.join(HERE, "encoder.int8.onnx"),
        "decoder": os.path.join(HERE, "decoder.int8.onnx"),
        "joiner": os.path.join(HERE, "joiner.int8.onnx"),
        "tokens": os.path.join(HERE, "tokens.txt"),
    },
    "stock_int8": {
        "encoder": os.path.join(HERE, "models", "stock_int8", "encoder.int8.onnx"),
        "decoder": os.path.join(HERE, "models", "stock_int8", "decoder.int8.onnx"),
        "joiner": os.path.join(HERE, "models", "stock_int8", "joiner.int8.onnx"),
        "tokens": os.path.join(HERE, "models", "stock_int8", "tokens.txt"),
    },
    "fluid_wo": {
        "encoder": os.path.join(HERE, "models", "fluid_wo", "encoder.int8.onnx"),
        "decoder": os.path.join(HERE, "models", "fluid_wo", "decoder.int8.onnx"),
        "joiner": os.path.join(HERE, "models", "fluid_wo", "joiner.int8.onnx"),
        "tokens": os.path.join(HERE, "models", "fluid_wo", "tokens.txt"),
    },
}

DASHES = "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"
THOUSANDS_RE = re.compile(r"(?<=\d)[.,](?=\d{3}(?!\d))")
DECIMAL_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")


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


def load_audio(path):
    """float32 mono @ 16 kHz. Fallback ffmpeg für Nicht-WAV; None bei unlesbarem/abweichendem SR."""
    try:
        audio, sr = sf.read(path, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
    except Exception:
        try:
            proc = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
                capture_output=True, check=True, timeout=120,
            )
            audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            sr = 16000
        except Exception as exc:
            print(f"WARN audio nicht lesbar: {path}: {exc}", file=sys.stderr)
            return None
    if sr != 16000:
        try:
            from scipy.signal import resample_poly
            from math import gcd
            g = gcd(int(sr), 16000)
            audio = resample_poly(audio, 16000 // g, int(sr) // g).astype(np.float32)
            sr = 16000
        except Exception:
            print(f"WARN sample_rate={sr} != 16000 (kein scipy): skip {path}", file=sys.stderr)
            return None
    return audio.astype(np.float32, copy=False), sr


def normalize_text(text):
    """NFKC, lowercase, Apostroph-Vereinheitlichung, Bindestriche→Space, Satzzeichen→Space,
    Tausendertrenner entfernen, Dezimalkomma→Punkt. Akzente/Umlaute bleiben erhalten."""
    text = unicodedata.normalize("NFKC", text).lower()
    for ch in ("\u2019", "\u2018", "\u02bc", "`", "\u00b4"):
        text = text.replace(ch, "'")
    for ch in DASHES:
        text = text.replace(ch, " ")
    text = THOUSANDS_RE.sub("", text)
    text = DECIMAL_COMMA_RE.sub(".", text)
    out = []
    for i, ch in enumerate(text):
        if ch.isalnum() or ch.isspace():
            out.append(ch)
        elif ch == "'":
            prev_ok = i > 0 and text[i - 1].isalnum()
            next_ok = i + 1 < len(text) and text[i + 1].isalnum()
            out.append("'" if (prev_ok and next_ok) else " ")
        elif ch == "." and i > 0 and i + 1 < len(text) and text[i - 1].isdigit() and text[i + 1].isdigit():
            out.append(".")
        else:
            out.append(" ")
    return " ".join("".join(out).split())


def word_tokens(normalized):
    return normalized.split() if normalized else []


def edit_distance(ref, hyp):
    if ref == hyp:
        return 0
    if not ref:
        return len(hyp)
    if not hyp:
        return len(ref)
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def wer_of(ref_tokens, hyp_tokens):
    edits = edit_distance(ref_tokens, hyp_tokens)
    return edits, edits / max(1, len(ref_tokens))


def read_manifest(path, limit):
    rows = []
    per_lang = {}
    base_dir = os.path.dirname(os.path.abspath(path))
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not os.path.isabs(rec.get("audio", "")):
                rec["audio"] = os.path.normpath(os.path.join(base_dir, rec["audio"]))
            lang = rec.get("lang", "unknown")
            if limit is not None and per_lang.get(lang, 0) >= limit:
                continue
            per_lang[lang] = per_lang.get(lang, 0) + 1
            rows.append(rec)
    return rows, per_lang


def run_model(name, recognizer, rows, out_path, log_every=25):
    print(f"=== {name}: {len(rows)} Clips ===", flush=True)
    results = {}
    n_invalid = 0
    t_start = time.perf_counter()
    with open(out_path, "w", encoding="utf-8") as out:
        for idx, rec in enumerate(rows, 1):
            audio_id = rec.get("id", os.path.basename(rec["audio"]))
            lang = rec.get("lang", "unknown")
            ref_raw = rec.get("ref", "")
            ref_norm = normalize_text(ref_raw)
            ref_tokens = word_tokens(ref_norm)
            if not ref_tokens:
                n_invalid += 1
                print(f"WARN leere Referenz: {audio_id}", file=sys.stderr)
                continue
            loaded = load_audio(rec["audio"])
            if loaded is None:
                n_invalid += 1
                continue
            audio, sr = loaded
            duration = len(audio) / sr
            stream = recognizer.create_stream()
            stream.accept_waveform(sr, audio)
            t0 = time.perf_counter()
            recognizer.decode_stream(stream)
            elapsed = time.perf_counter() - t0
            hyp = stream.result.text.strip()
            hyp_tokens = word_tokens(normalize_text(hyp))
            edits, wer = wer_of(ref_tokens, hyp_tokens)
            row = {
                "model": name,
                "lang": lang,
                "id": audio_id,
                "audio": rec["audio"],
                "ref": ref_raw,
                "hyp": hyp,
                "ref_words": len(ref_tokens),
                "hyp_words": len(hyp_tokens),
                "edits": edits,
                "wer": round(wer, 6),
                "time_s": round(elapsed, 4),
                "duration_s": round(duration, 3),
            }
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            results[audio_id] = row
            if idx <= 4 or idx % log_every == 0 or idx == len(rows):
                print(f"{name} [{idx}/{len(rows)}] {lang} {audio_id} wer={wer:.3f} "
                      f"t={elapsed:.2f}s | {hyp[:70]}", flush=True)
    print(f"=== {name}: fertig in {time.perf_counter() - t_start:.1f}s, invalid={n_invalid} ===", flush=True)
    return results, n_invalid


def aggregate_model(results):
    per_lang = {}
    for row in results.values():
        st = per_lang.setdefault(row["lang"], {"clips": 0, "ref_words": 0, "edits": 0,
                                               "clip_wers": [], "empty_hyps": 0, "time_s": 0.0,
                                               "duration_s": 0.0})
        st["clips"] += 1
        st["ref_words"] += row["ref_words"]
        st["edits"] += row["edits"]
        st["clip_wers"].append(row["wer"])
        st["empty_hyps"] += int(row["hyp_words"] == 0)
        st["time_s"] += row["time_s"]
        st["duration_s"] += row["duration_s"]
    langs = {}
    for lang, st in sorted(per_lang.items()):
        langs[lang] = {
            "clips": st["clips"],
            "ref_words": st["ref_words"],
            "edits": st["edits"],
            "micro_wer": round(st["edits"] / max(1, st["ref_words"]), 6),
            "macro_wer": round(sum(st["clip_wers"]) / max(1, len(st["clip_wers"])), 6),
            "empty_hyps": st["empty_hyps"],
            "time_s": round(st["time_s"], 2),
            "duration_s": round(st["duration_s"], 2),
        }
    total_clips = sum(v["clips"] for v in langs.values())
    total_ref = sum(v["ref_words"] for v in langs.values())
    total_edits = sum(v["edits"] for v in langs.values())
    overall = {
        "clips": total_clips,
        "ref_words": total_ref,
        "edits": total_edits,
        "micro_wer": round(total_edits / max(1, total_ref), 6),
        "macro_wer_over_langs": round(sum(v["micro_wer"] for v in langs.values()) / max(1, len(langs)), 6),
        "empty_hyps": sum(v["empty_hyps"] for v in langs.values()),
        "time_s": round(sum(v["time_s"] for v in langs.values()), 2),
        "duration_s": round(sum(v["duration_s"] for v in langs.values()), 2),
    }
    return {"overall": overall, "languages": langs}


def paired_compare(res_a, res_b, n_resamples=1000, seed=123):
    """Vergleich a (z.B. fluid_dyn) gegen b (z.B. stock_int8); Delta = WER_a - WER_b in Prozentpunkten."""
    ids = sorted(set(res_a) & set(res_b))
    if not ids:
        return None
    deltas = []
    better = equal = worse = 0
    for i in ids:
        ra, rb = res_a[i], res_b[i]
        d = ra["wer"] - rb["wer"]
        deltas.append(d)
        if d < -1e-9:
            better += 1
        elif d > 1e-9:
            worse += 1
        else:
            equal += 1
    ref_total = sum(res_a[i]["ref_words"] for i in ids)
    edits_a = sum(res_a[i]["edits"] for i in ids)
    edits_b = sum(res_b[i]["edits"] for i in ids)
    delta_pp = (edits_a - edits_b) / max(1, ref_total) * 100.0
    rng = random.Random(seed)
    boots = []
    n = len(ids)
    for _ in range(n_resamples):
        r_sum = e_a = e_b = 0
        for _ in range(n):
            i = ids[rng.randrange(n)]
            r_sum += res_a[i]["ref_words"]
            e_a += res_a[i]["edits"]
            e_b += res_b[i]["edits"]
        boots.append((e_a - e_b) / max(1, r_sum) * 100.0)
    boots.sort()
    lo = boots[int(0.025 * (len(boots) - 1))]
    hi = boots[int(0.975 * (len(boots) - 1))]
    # Sprachen nach Delta (a - b) sortiert
    lang_ids = {}
    for i in ids:
        lang_ids.setdefault(res_a[i]["lang"], []).append(i)
    lang_deltas = []
    for lang, lids in lang_ids.items():
        r = sum(res_a[i]["ref_words"] for i in lids)
        da = (sum(res_a[i]["edits"] for i in lids) - sum(res_b[i]["edits"] for i in lids)) / max(1, r) * 100.0
        lang_deltas.append({"lang": lang, "delta_pp": round(da, 3),
                            "wer_a": round(sum(res_a[i]["edits"] for i in lids) / max(1, r), 6),
                            "wer_b": round(sum(res_b[i]["edits"] for i in lids) / max(1, r), 6),
                            "clips": len(lids)})
    lang_deltas.sort(key=lambda x: abs(x["delta_pp"]), reverse=True)
    return {
        "clips": n,
        "delta_micro_wer_pp": round(delta_pp, 3),
        "ci95_pp": [round(lo, 3), round(hi, 3)],
        "bootstrap_resamples": n_resamples,
        "seed": seed,
        "better": better,
        "equal": equal,
        "worse": worse,
        "mean_clip_delta_pp": round(sum(deltas) / n * 100.0, 3),
        "top_languages_by_abs_delta": lang_deltas[:3],
        "language_deltas": lang_deltas,
    }


def write_table(path, models_summary, pairwise):
    lines = ["# WER-Eval Fluid Speech Pro ONNX vs. Stock Parakeet int8", ""]
    lines.append("## Gesamt")
    lines.append("")
    lines.append("| Modell | Clips | Ref-Wörter | Edits | Mikro-WER | Makro-WER (Sprachen) | Leere Hyps | Audio-Sek | Decode-Sek |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m, s in models_summary.items():
        o = s["overall"]
        lines.append(f"| {m} | {o['clips']} | {o['ref_words']} | {o['edits']} | "
                     f"{o['micro_wer']*100:.2f}% | {o['macro_wer_over_langs']*100:.2f}% | "
                     f"{o['empty_hyps']} | {o['duration_s']:.1f} | {o['time_s']:.1f} |")
    lines.append("")
    if pairwise:
        for key, p in pairwise.items():
            lines.append(f"## Paarvergleich: {key} (Delta = WER_a - WER_b)")
            lines.append("")
            lines.append(f"- Mikro-WER-Delta: {p['delta_micro_wer_pp']:+.2f} pp "
                         f"(95%-KI [{p['ci95_pp'][0]:+.2f}, {p['ci95_pp'][1]:+.2f}] pp, "
                         f"paired Bootstrap {p['bootstrap_resamples']}×, seed {p['seed']})")
            lines.append(f"- Clips besser/gleich/schlechter (a vs b): {p['better']}/{p['equal']}/{p['worse']}")
            lines.append(f"- Größte Sprachunterschiede: " +
                         ", ".join(f"{x['lang']} {x['delta_pp']:+.2f} pp" for x in p["top_languages_by_abs_delta"]))
            lines.append("")
    langs = sorted({lang for s in models_summary.values() for lang in s["languages"]})
    model_names = list(models_summary.keys())
    lines.append("## Pro Sprache (Mikro-WER)")
    lines.append("")
    lines.append("| Sprache | Clips " + " | ".join(model_names) + " |")
    lines.append("|---|" + "---:|" * len(model_names))
    for lang in langs:
        cells = []
        for m in model_names:
            st = models_summary[m]["languages"].get(lang)
            cells.append(f"{st['micro_wer']*100:.2f}%" if st else "-")
        clips = max((models_summary[m]["languages"].get(lang, {}).get("clips", 0) for m in model_names))
        lines.append(f"| {lang} | {clips} | " + " | ".join(cells) + " |")
    lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", nargs="+", choices=list(MODELS) + ["all"], default=["all"])
    ap.add_argument("--manifest", default=os.path.join(HERE, "manifest.jsonl"))
    ap.add_argument("--out", default=None, help="JSONL-Ausgabepfad (bei mehreren Modellen Basisname)")
    ap.add_argument("--outdir", default=HERE)
    ap.add_argument("--summary-json", default=os.path.join(HERE, "results_wer_summary.json"))
    ap.add_argument("--summary-md", default=os.path.join(HERE, "results_wer_table.md"))
    ap.add_argument("--limit", type=int, default=None, help="Max. Clips pro Sprache")
    ap.add_argument("--num-threads", type=int, default=2)
    args = ap.parse_args()

    requested = []
    for m in args.model:
        requested.extend(["fluid_dyn", "stock_int8", "fluid_wo"] if m == "all" else [m])
    model_names = [m for m in dict.fromkeys(requested) if all(os.path.exists(p) for p in MODELS[m].values())]
    if not model_names:
        sys.exit("kein Modell verfügbar")
    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.summary_json)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.summary_md)), exist_ok=True)

    rows, per_lang = read_manifest(args.manifest, args.limit)
    print(f"Manifest {args.manifest}: {len(rows)} Clips über {len(per_lang)} Sprachen", flush=True)

    all_results = {}
    invalid_counts = {}
    for name in model_names:
        if args.out and len(model_names) == 1:
            out_path = args.out
        elif args.out:
            base, ext = os.path.splitext(args.out)
            out_path = f"{base}_{name}{ext or '.jsonl'}"
        else:
            out_path = os.path.join(args.outdir, f"transcripts_{name}.jsonl")
        recognizer = make_recognizer(MODELS[name], args.num_threads)
        results, n_invalid = run_model(name, recognizer, rows, out_path)
        all_results[name] = results
        invalid_counts[name] = n_invalid
        del recognizer

    models_summary = {}
    for name in model_names:
        s = aggregate_model(all_results[name])
        s["invalid_skipped"] = invalid_counts[name]
        s["num_threads"] = args.num_threads
        models_summary[name] = s

    pairwise = {}
    if "fluid_dyn" in all_results and "stock_int8" in all_results:
        p = paired_compare(all_results["fluid_dyn"], all_results["stock_int8"])
        if p:
            pairwise["fluid_dyn_vs_stock_int8"] = p

    summary = {
        "manifest": os.path.relpath(os.path.abspath(args.manifest), HERE),
        "clips_in_manifest": len(rows),
        "langs_in_manifest": len(per_lang),
        "num_threads": args.num_threads,
        "models": models_summary,
        "pairwise": pairwise,
    }
    with open(args.summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, ensure_ascii=False)
    write_table(args.summary_md, models_summary, pairwise)

    for m in model_names:
        o = models_summary[m]["overall"]
        print(f"GESAMT {m}: clips={o['clips']} micro_wer={o['micro_wer']*100:.2f}% "
              f"macro={o['macro_wer_over_langs']*100:.2f}% empty={o['empty_hyps']}", flush=True)
    for key, p in pairwise.items():
        print(f"PAIR {key}: delta={p['delta_micro_wer_pp']:+.2f}pp CI95=[{p['ci95_pp'][0]:+.2f},{p['ci95_pp'][1]:+.2f}] "
              f"b/e/w={p['better']}/{p['equal']}/{p['worse']}", flush=True)


if __name__ == "__main__":
    main()
