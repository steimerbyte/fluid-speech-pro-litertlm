# Fluid Speech Pro – dynamisch int8-quantisiert (`fluid_dyn`)

ONNX-Export von **FluidVoice-Labs/fluid-speech-pro** (Parakeet-TDT 0.63B, FastConformer-Encoder 24 Layer/1024, 25 europäische Sprachen, 128 Mel-Bins, 8192 Vokabular) für **sherpa-onnx** und **Anti-Vocale**, Stand 2026-12-31.

Quelle: HF `FluidVoice-Labs/fluid-speech-pro-onnx` (Rev. `fa588e9f…`, CC BY 4.0). Attribution: **„Fluid Speech Pro by FluidVoice. Built on NVIDIA Parakeet TDT 0.6B v3 and Moondream Parakeet Ultra.“** (Parakeet TDT 0.6B v3: NVIDIA Corporation, CC BY 4.0; Moondream Parakeet Ultra: Moondream, CC BY 4.0).

Grafik-Überblick (Tempo + WER, `fluid_dyn` vs. Stock Parakeet TDT 0.6B v3 int8): [`../docs/fluid-dyn-results-overview.svg`](../docs/fluid-dyn-results-overview.svg).

## Quantisierung

`onnxruntime.quantization.quantize_dynamic` mit `weight_type=QuantType.QUInt8`, `op_types_to_quantize=['MatMul', 'Conv']` auf den fp32-ONNX-Dateien (externe `.data`-Gewichte vorher eingebettet):

```python
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic("encoder-model.onnx", "encoder.int8.onnx",
                 weight_type=QuantType.QUInt8,
                 op_types_to_quantize=["MatMul", "Conv"])
# analog decoder.onnx -> decoder.int8.onnx, joiner.onnx -> joiner.int8.onnx
```

- **Encoder:** 196× `DynamicQuantizeLinear` + 219× `MatMulInteger` + 48× `ConvInteger` (nur Pointwise-Convs); **30 Depthwise-/Subsampling-`Conv` bleiben fp32** (Qualität), 0× `MatMulNBits`.
- **Decoder:** 2× `DynamicQuantizedLSTM` (11,85 MB statt 47,23 MB fp32).
- **Joiner:** 3× `DynamicQuantizeLinear`/`MatMulInteger` (6,36 MB), 0× `MatMulNBits`.
- `tokens.txt` = Kopie von `antivokal/tokens.txt`.

Im Gegensatz zum weight-only-„int8“ der Quelle (MatMulNBits mit fp32-Aktivierungen) laufen hier echte int8-Kerne — das ist der Grund für den Geschwindigkeitsgewinn (Ursachenanalyse: siehe `onnx/bench-why/README.md` im Arbeits-Repo bzw. Zusammenfassung unten).

## Dateien (Release `v1.1.0`)

Self-contained (externe Gewichte eingebettet), `onnx.checker` OK. Prüfsummen auch in [`SHA256SUMS`](SHA256SUMS) (Release-Asset: `sha256sums-dyn.txt`).

| Datei | Bytes | SHA-256 |
|---|---:|---|
| `encoder.int8.onnx` | 655.505.348 | `23166fa896eaae2d35f9ef07ffd7ceb557d7da34b3d5ab07820faac3aaf4b530` |
| `decoder.int8.onnx` | 11.845.274 | `09e73f5ef2f6e7829972e8a6ad16f64133eec22fb4130be92df4830921188967` |
| `joiner.int8.onnx` | 6.355.280 | `577cd3b4cc5257dcbc7b1c6645b896dfaba54ea7df429d76a954366c3dd3f411` |
| `tokens.txt` | 93.939 | `d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d` |

Encoder-Metadaten: `model_type=nemo_transducer`, `feat_dim=128`, `vocab_size=8192`, `subsampling_factor=8`, `pred_hidden=640`, `pred_rnn_layers=2`, `normalize_type=per_feature`, `model_author=FluidVoice`, `version=2`, `url`, `comment`, `onnx.infer=onnxruntime.quant` (Decoder/Joiner nur `onnx.infer`).

Download: `https://github.com/steimerbyte/fluid-speech-pro-litertlm/releases/download/v1.1.0/<datei>`.

## Einbau in Anti-Vocale (Android)

1. Die 4 Dateien in einen Ordner legen: `encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt` (direkte Kinder, sonst nichts).
2. In Anti-Vocale: **Modelle → Erweitert → Von diesem Gerät importieren** (SAF-Ordnerauswahl), Familie **Transducer**.
3. Ordner per SAF importieren — die App liest die Pflicht-Metadaten (`model_type=nemo_transducer`, `subsampling_factor`, `vocab_size`) und `feat_dim=128` aus dem Encoder.

Das funktioniert mit **demselben Schema wie beim bisherigen ONNX-Ordner** (`encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt`): einfach den Ordner austauschen.

## Geschwindigkeit (Laptop, `sherpa-onnx` 2.0.4, 2 Threads)

Intel i5-1335U (2 P-Cores + 8 E-Cores), `taskset -c 0,2`, `OMP_NUM_THREADS=2`, 1 Warmup + 3 Läufe, interleaved, Median s (RTF); Rohdaten: [`results_dyn_t2.json`](results_dyn_t2.json).

| Modell | de_de_1 | de_de_2 | en_us_1 | en_us_2 | Mittel |
|---|---:|---:|---:|---:|---:|
| **`fluid_dyn`** | 3,129 s (0,121) | 1,755 s (0,137) | 1,792 s (0,142) | 1,775 s (0,147) | **2,113 s (0,137)** |
| `stock_int8` | 3,397 s (0,131) | 1,932 s (0,150) | 1,905 s (0,151) | 1,937 s (0,160) | 2,293 s (0,148) |
| `fluid_int8` (weight-only) | 6,184 s (0,239) | 3,853 s (0,300) | 3,753 s (0,297) | 4,017 s (0,331) | 4,452 s (0,292) |

- `fluid_dyn` / `stock_int8`: **0,92×** (≈ 8 % schneller als Stock; pro Clip 0,92 / 0,91 / 0,94 / 0,92).
- `fluid_dyn` / `fluid_int8` (weight-only): **0,475×** (≈ **2,11× schneller** als weight-only; pro Clip 0,51 / 0,46 / 0,48 / 0,44).

Die Architektur ist praktisch identisch mit Stock; der Unterschied liegt im Quantisierungstyp (echte int8-Kerne vs. `MatMulNBits`-Dequant). Transkripte stichprobenartig korrekt; `fluid_dyn` = `fluid_int8` auf 3/4 Clips byte-identisch.

## WER-Präzision (FLEURS, 200 Clips / 25 Sprachen)

2297 s Audio, `sherpa-onnx` 2.0.4, 2 Threads, greedy, `model_type=nemo_transducer`. Normalisierung: NFKC, lowercase, Apostrophe/Bindestriche/Satzzeichen wie in `eval_wer.py`, Akzente/Umlaute bleiben.

| Modell | Clips | Ref-Wörter | Edits | Mikro-WER | Makro-WER | Leere Hyps | Decode |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`fluid_dyn`** | 200 | 4237 | 507 | **11,97 %** | 12,00 % | 0 | 270,9 s |
| `stock_int8` | 200 | 4237 | 555 | 13,10 % | 13,25 % | 0 | 269,6 s |

- Delta **−1,13 pp** zugunsten `fluid_dyn`, 95 %-KI **[−2,22; −0,09] pp** (paired Bootstrap 1000×, Seed 123).
- Clips besser/gleich/schlechter: **62/98/40**; 0 leere Hypothesen.
- Größte Sprachdeltas: `sl_si` −10,29 pp, `el_gr` +8,29 pp, `et_ee` −8,00 pp (Delta = fluid − stock).
- **Kurz-Fazit:** `fluid_dyn` ist bei 200 FLEURS-Clips über alle 25 Sprachen etwas genauer als Stock-int8 und gleichzeitig ~8 % schneller; einzelne Sprachen kippen in beide Richtungen (stichprobenartig 8 Clips/Sprache).
- **Selftest (4 `verify/`-Clips, 92 Ref-Wörter):** `fluid_dyn` 3,26 %, `stock_int8` 8,70 %, `fluid_wo` 2,17 % (Mikro-WER).
- Vollständige 25-Sprachen-Tabelle: [`results_wer_table.md`](results_wer_table.md); Rohdaten: [`results_wer_summary.json`](results_wer_summary.json), [`transcripts_fluid_dyn.jsonl`](transcripts_fluid_dyn.jsonl), [`transcripts_stock_int8.jsonl`](transcripts_stock_int8.jsonl).

## Deutsch-Test (FLEURS de_de, 200 Clips)

FLEURS `de_de` test, erste 200 Clips (`de_de_0000`..`de_de_0199`), 4.471 Ref-Wörter, 2.817,9 s Audio, `sherpa-onnx` 2.0.4, 2 Threads, greedy; Normalisierung wie in `eval_wer.py`.

| Modell | Edits/Ref-Wörter | Mikro-WER | Makro-WER | Clip-WER Median |
|---|---:|---:|---:|---:|
| **`fluid_dyn`** | 196 / 4471 | **4,3838 %** | 4,6648 % | 0,00 % |
| **Stock Parakeet TDT 0.6B v3 int8** (`stock_int8`) | 221 / 4471 | 4,9430 % | 5,1801 % | 3,67 % |

Delta **−0,56 pp** (95 %-KI [−1,15; 0,00] pp, paired Bootstrap 1000×, Seed 123), Clips besser/gleich/schlechter **45/131/24** (Edits), fehlerfreie Clips 104 vs. 92. Vollständige Tabelle, Top-5-Fehlerclips, Längen-Buckets, Transkripte, Manifest und Rohdaten: [`german-eval/README.md`](german-eval/README.md). Grafik: [`../docs/fluid-dyn-german-wer.svg`](../docs/fluid-dyn-german-wer.svg).

## Reproduktion

Layout in diesem Ordner: Modell (Release `v1.1.0`) als `encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt` direkt in `dynamic-onnx/`; optionale Vergleichsmodelle unter `dynamic-onnx/models/<name>/` (`stock_int8`, `fluid_wo`, `fluid_fp32`). Python-Umgebung mit `sherpa-onnx==2.0.4`, `numpy`, `soundfile` (im Arbeits-Repo `onnx/.venv/`).

Audio: `fleurs/<lang>/<id>.wav` (~74 MB) ist **nicht** im Repo; Download-URL-Template und Auswahl stehen in [`manifest.md`](manifest.md), die Clip-/Ref-Liste in [`manifest.jsonl`](manifest.jsonl) (Audio-Pfade relativ zu diesem Ordner). FLEURS-Quelle: HF `FluidInference/fleurs`.

```sh
cd dynamic-onnx
# WER-Eval (fluid_dyn + stock_int8; Ergebnis ueberschreibt results_wer_*)
OMP_NUM_THREADS=2 python eval_wer.py --model fluid_dyn stock_int8 \
  --manifest manifest.jsonl --outdir . --num-threads 2
# Selbsttest mit den 4 verify-Clips (Audio liegt unter ../verify/audio/)
OMP_NUM_THREADS=2 python eval_wer.py --model fluid_dyn stock_int8 \
  --manifest test_manifest.jsonl --outdir selftest \
  --summary-json selftest/summary.json --summary-md selftest/table.md
# Tempo-Bench (verify/audio, 2 Threads, interleaved)
OMP_NUM_THREADS=2 python bench_dyn.py --models fluid_dyn stock_int8 fluid_int8 \
  --clips de_de_1 de_de_2 en_us_1 en_us_2 --threads 2 --runs 3 --out results_dyn_t2.json
```

Optionen `eval_wer.py`: `--model {fluid_dyn,stock_int8,fluid_wo,all}` (auch mehrere), `--limit N` (pro Sprache), `--out PATH`. Ausgabe: `transcripts_<model>.jsonl`, `results_wer_summary.json` (Mikro-/Makro-WER, leere Hyps, paired Bootstrap), `results_wer_table.md`.

## Dateien in diesem Ordner

| Datei | Inhalt |
|---|---|
| [`SHA256SUMS`](SHA256SUMS) | SHA-256 der 4 Release-Dateien |
| [`eval_wer.py`](eval_wer.py) | WER-Eval (FLEURS + Selbsttest, paired Bootstrap) |
| [`results_wer_table.md`](results_wer_table.md) | Mikro-WER gesamt + 25 Sprachen |
| [`results_wer_summary.json`](results_wer_summary.json) | Roh-Summary (Sprachen, Paarvergleich) |
| [`transcripts_fluid_dyn.jsonl`](transcripts_fluid_dyn.jsonl), [`transcripts_stock_int8.jsonl`](transcripts_stock_int8.jsonl) | Referenzen + Hypothesen je Clip |
| [`manifest.md`](manifest.md), [`manifest.jsonl`](manifest.jsonl), [`test_manifest.jsonl`](test_manifest.jsonl) | Korpusbeschreibung, Clip-/Ref-Liste, 4-Clip-Selbsttest |
| [`bench_dyn.py`](bench_dyn.py), [`results_dyn_t2.json`](results_dyn_t2.json) | Tempo-Benchmark + Rohdaten |
| [`german-eval/`](german-eval/README.md) | Deutsch-Test FLEURS `de_de` (200 Clips): Summary, Tabelle, Transkripte, Manifest |

## Lizenz und Attribution

- Modell: **CC BY 4.0** — Fluid Speech Pro von FluidVoice, basierend auf NVIDIA Parakeet TDT 0.6B v3 (NVIDIA Corporation, CC BY 4.0) und Moondream Parakeet Ultra (Moondream, CC BY 4.0). Siehe `LICENSE`/`NOTICE` im Repo-Root.
- Pflicht-Attribution: **„Fluid Speech Pro by FluidVoice. Built on NVIDIA Parakeet TDT 0.6B v3 and Moondream Parakeet Ultra.“**
- Eval-Skripte und Messdaten in diesem Ordner: Teil dieses Repos (siehe Root-`LICENSE`).
