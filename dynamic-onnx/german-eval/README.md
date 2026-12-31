# FLEURS de_de WER-Eval: `fluid_dyn` vs. Stock Parakeet TDT 0.6B v3 int8

Deutscher FLEURS-Test (200 Clips) für **Fluid Speech Pro ONNX dynamisch int8** (`fluid_dyn`) gegen **Stock Parakeet TDT 0.6B v3 int8** (`stock_int8`), Stand 2026-12-31.

## Zweck

Messen, ob der dynamisch-int8-quantisierte ONNX-Export (`fluid_dyn`, echte int8-Kerne: 196× `DynamicQuantizeLinear` + 219× `MatMulInteger` + 48× `ConvInteger` im Encoder, 30 Depthwise-/Subsampling-Convs fp32) auf Deutsch dieselbe Qualität wie bzw. bessere Qualität als die Stock-Parakeet-int8-Referenz von `sherpa-onnx` liefert – auf einer größeren Stichprobe als den 8 Clips pro Sprache im 25-Sprachen-Set.

## Korpus

- Quelle: Hugging Face `FluidInference/fleurs` (reorganisiertes FLEURS `test`, 16 kHz mono WAV, Transkripte + Dauern), Metadaten `de_de/de_de.csv`
- Auswahl: erste 200 Zeilen (0..199) des `de_de`-Test-Splits → `de_de_0000`..`de_de_0199`
- **200 Clips**, **4.471 Referenzwörter**, **2.817,9 s Audio** (Ø 14,09 s, Median 12,27 s, min 4,44 s, max 46,50 s)
- `ref` = rohe FLEURS-Transkription; `ref_norm` = normalisierte Referenz; Audio nicht im Repo (URL-Template in [`manifest.md`](manifest.md), Pfad `fleurs/de_de/<id>.wav`)
- Manifest: [`manifest.jsonl`](manifest.jsonl) (200 Zeilen, `lang`, `id`, `audio`, `ref`, `ref_norm`, `duration_hint`, `gender`)

## Modelle

| Identifier | Modell | Artefakte |
|---|---|---|
| `fluid_dyn` | Fluid Speech Pro ONNX dynamisch int8 (Release `v1.1.0`, Quelle HF `FluidVoice-Labs/fluid-speech-pro-onnx`) | `onnx/antivokal-dyn/{encoder,decoder,joiner}.int8.onnx` + `tokens.txt` |
| `stock_int8` | **Stock Parakeet TDT 0.6B v3 int8** (sherpa-onnx-Referenz) | `onnx/bench-why/stock/{encoder,decoder,joiner}.int8.onnx` + `tokens.txt` |

Beide Läufe: `sherpa-onnx` 2.0.4, `OfflineRecognizer.from_transducer`, `model_type=nemo_transducer`, `feature_dim=128`, `greedy_search`, 16 kHz, `num_threads=2`. Beide Transkript-Dateien haben dieselben 200 Clips in identischer Reihenfolge; `audio` ist in den Repo-Kopien relativ (`fleurs/de_de/<id>.wav`).

## Normalisierung und Metrik

Funktionen `normalize_text`, `word_tokens`, `edit_distance`, `wer_of` aus [`../../eval-fluiddyn/eval_wer.py`](../../eval-fluiddyn/eval_wer.py):

- Unicode NFKC, lowercase
- Apostroph-Varianten (`’ ‘ ʼ ` ´`) → `'` (nur zwischen Alphanumerika erhalten)
- Bindestriche (`-`, En/Em-Dash, Minus) → Space; sonstige Satzzeichen → Space
- Tausendertrenner in Zahlen entfernen, Dezimalkomma → Punkt
- Whitespace kollabieren; **Akzente/Umlaute bleiben erhalten**
- Edits = Levenshtein-Distanz über Wort-Tokens; Clip-WER = Edits / Ref-Wörter; Mikro-WER = ΣEdits / ΣRef-Wörter; Makro-WER = Mittel der Clip-WER

## Befehl

```sh
cd onnx/eval-de-de
OMP_NUM_THREADS=2 ../.venv/bin/python ../eval-fluiddyn/eval_wer.py \
  --model fluid_dyn --manifest manifest.jsonl --outdir run_fluid_dyn --num-threads 2
OMP_NUM_THREADS=2 ../.venv/bin/python ../eval-fluiddyn/eval_wer.py \
  --model stock_int8 --manifest manifest.jsonl --outdir run_stock_int8 --num-threads 2
```

Paarstatistik (identisch zu [`../../eval-fluiddyn/eval_wer.py`](../../eval-fluiddyn/eval_wer.py) `paired_compare`): Delta = WER(`fluid_dyn`) − WER(`stock_int8`); **paired Bootstrap** 1000×, Seed 123, 200 Clip-Indizes mit Zurücklegen je Resample, dieselben Indizes für beide Modelle, Statistik = Σ(Edits fluid − Edits stock) / ΣRef-Wörter × 100; 95 %-KI = Perzentile 2,5/97,5 (Index `int(p·(n−1))`). Zusätzlich wurden alle Edits aus `ref`/`hyp` unabhängig nachgerechnet (0 Abweichungen zu den JSONL-`edits`).

## Ergebnis

| Modell | Ref-Wörter | Edits | Mikro-WER | Makro-WER (Clip) | Clip-WER Median | Fehlerfreie Clips |
|---|---:|---:|---:|---:|---:|---:|
| **`fluid_dyn`** | 4.471 | 196 | **4,3838 %** | 4,6648 % | 0,00 % | 104 |
| **Stock Parakeet TDT 0.6B v3 int8** (`stock_int8`) | 4.471 | 221 | 4,9430 % | 5,1801 % | 3,67 % | 92 |

- Delta (fluid_dyn − stock_int8): **−0,56 pp** (Mikro-WER), 95 %-KI **[−1,153; 0,000] pp** (paired Bootstrap 1000×, Seed 123; lineare Interpolation [−1,149; +0,001] pp; 96,80 % der Resamples < 0)
- Clipweise besser/gleich/schlechter: **45/131/24** (Edits; 25 Edits weniger gesamt)
- Makro-WER-Delta: −0,52 pp
- Nach Audiolänge: `fluid_dyn` vorn bei 8–12 s (−1,78 pp), 12–16 s (−0,22 pp), ≥20 s (−0,11 pp); Stock vorn bei <8 s (+0,42 pp) und 16–20 s (+0,29 pp) – Details in [`results_wer_de.md`](results_wer_de.md)
- **Fazit:** Mikro-WER −0,56 pp zugunsten `fluid_dyn` (4,38 % vs. 4,94 %), KI schließt die 0 knapp ein (obere Grenze 0,000 pp); Median-Clip-WER 0,00 % vs. 3,67 % (104 vs. 92 fehlerfreie Clips). Vorteil konzentriert sich auf die 8–12-s-Clips; auf sehr kurzen und 16–20-s-Clips liegt Stock leicht vorn.

## Dateien

| Datei | Inhalt |
|---|---|
| [`summary_de.json`](summary_de.json) | alle Kennzahlen, Bootstrap (inkl. 1.000 Resample-Deltas), w/d/l, Längen-Buckets, Top-5, Per-Clip-Daten |
| [`results_wer_de.md`](results_wer_de.md) | deutsche Tabellen, Paarvergleich, Längen-Buckets, Top-5 schlechteste Clips je Modell |
| `run_fluid_dyn/transcripts_fluid_dyn.jsonl`, `run_stock_int8/transcripts_stock_int8.jsonl` | Transkripte der Läufe (Audio-Pfad im Original absolut, in der Repo-Kopie unter `dynamic-onnx/german-eval/` relativ) |
| `manifest.jsonl`, `manifest.md` | Korpus (Audio-Pfad im Original absolut; in der Repo-Kopie relativ) |
| `de_de.csv`, `fleurs/de_de/*.wav` | FLEURS-Metadaten und Audio (lokal, nicht im Repo) |

Repo-Kopie mit relativen Pfaden: [`dynamic-onnx/german-eval/`](../../dynamic-onnx/german-eval/README.md).
