# Fluid Speech Pro (Parakeet TDT) – LiteRT-LM und ONNX

Zwei Exporte des ASR-Modells **FluidVoice-Labs/fluid-speech-pro** (Revision `46027a3bffc5817ce8f9b29add0a062610134a90`), eines Transformers-`ParakeetForTDT`-Checkpoints (FastConformer-Encoder 24 Layer/1024, TDT-Decoder, 8193 Vokabular, 128 Mel-Bins, 25 europäische Sprachen):

| Export | Release | Format | Ziel |
|---|---|---|---|
| **A – LiteRT-LM** | [`v1.0.0`](https://github.com/steimerbyte/fluid-speech-pro-litertlm/releases/tag/v1.0.0) | `fluid-speech-pro_int8_8s.litertlm` (615.506.288 B) | Android `omni_runner`, 8-s-Fenster |
| **B – ONNX dynamisch int8** | [`v1.1.0`](https://github.com/steimerbyte/fluid-speech-pro-litertlm/releases/tag/v1.1.0) | 4-Dateien-Ordner: `encoder/decoder/joiner.int8.onnx` + `tokens.txt` | `sherpa-onnx` / Anti-Vocale |

---

# Teil A: LiteRT-LM (v1.0.0)

LiteRT-LM-Bundle des ASR-Modells **FluidVoice-Labs/fluid-speech-pro** (Revision `46027a3bffc5817ce8f9b29add0a062610134a90`), eines Transformers-`ParakeetForTDT`-Checkpoints (FastConformer-Encoder 24 Layer/1024, TDT-Decoder, 8193 Vokabular, 128 Mel-Bins, 25 europäische Sprachen).

## Lizenz und Attribution

- Modell-Lizenz: **CC BY 4.0** (`LICENSE` und `NOTICE` im Root; HF-Snapshot unter `work/snapshot/`).
- `omni_runner` (Android-Runner, Release-Asset): **Apache-2.0** (`LICENSE-LiteRT-LM`).
- Attribution: **„Fluid Speech Pro by FluidVoice. Built on NVIDIA Parakeet TDT 0.6B v3 and Moondream Parakeet Ultra.“** (siehe `NOTICE`).
- Das Modell basiert auf NVIDIA Parakeet TDT 0.6B v3 (NVIDIA Corporation, CC BY 4.0) und Moondream Parakeet Ultra (Moondream, CC BY 4.0).

## Datei

| Eigenschaft | Wert |
|---|---|
| Datei | `fluid-speech-pro_int8_8s.litertlm` |
| Größe | 615.506.288 Bytes |
| SHA-256 | `1c6f35c10949bef4dfb691712fe9dee8f18b335f2ec42af35723ecf559f697e6` |
| Format | LiteRT-LM-Bundle: Speech2TextMetadata (`parakeet`, 8000 ms, 800 Frames, n_fft 400, fft_length 512, decode_statefully_after 4), HF-Tokenizer (`tokenizer.json`), int8-TFLite (`encode`, `decode`, `decode_1`) |

## Download / GitHub Release

Die Binärdateien liegen als Release-Assets unter [`v1.0.0`](https://github.com/steimerbyte/fluid-speech-pro-litertlm/releases/tag/v1.0.0):

| Asset | Inhalt |
|---|---|
| [`fluid-speech-pro_int8_8s.litertlm`](https://github.com/steimerbyte/fluid-speech-pro-litertlm/releases/latest/download/fluid-speech-pro_int8_8s.litertlm) | LiteRT-LM-Bundle (615.506.288 B) |
| [`omni_runner`](https://github.com/steimerbyte/fluid-speech-pro-litertlm/releases/latest/download/omni_runner) | Android-arm64-Runner (LiteRT-LM `omni_runner` v0.19.0) |
| [`libwebgpu_dawn.so`](https://github.com/steimerbyte/fluid-speech-pro-litertlm/releases/latest/download/libwebgpu_dawn.so) | Dawn-Bibliothek aus LiteRT-LM `prebuilt/android_arm64/` |
| [`sha256sums.txt`](https://github.com/steimerbyte/fluid-speech-pro-litertlm/releases/latest/download/sha256sums.txt) | SHA-256-Prüfsumme des Modells (`sha256sum -c sha256sums.txt`) |

Nutzung:
- **Desktop:** Verifikations-Harness siehe [`verify/README.md`](verify/README.md).
- **Android:** `omni_runner`, `libwebgpu_dawn.so` und `fluid-speech-pro_int8_8s.litertlm` nach `android/` legen, dann `./push_and_test.sh` (siehe [`android/README.md`](android/README.md)).

## Konversionsweg

- Werkzeug: `john-rocky/hf-to-litertlm`, HEAD `16e048eef467d41b85b63224b52a93385ec0816a` (enthält Padding-Commit `5276047`).
- Export (Root-Env, unter globalem Build-Lock, 2 Threads): `asr/export_parakeet_tdt.py work/snapshot work/export --recipe int8 --input-sec 8 --stateful-after 4 --infer-padding --threads 2`
- Pack (ASR-Env): `asr/pack_speech2text.py work/export/asr_model_int8.tflite work/snapshot/tokenizer.json work/export/speech2text_metadata.json fluid-speech-pro_int8_8s.litertlm`
- Toolchain: Python 3.12.16, torch 2.13.0, transformers 5.14.1, litert-torch 0.11.1, ai-edge-litert 2.4.1, litert-lm-builder 0.19.0 (ASR-Env); Quantisierung `dynamic_wi8_afp32`.
- Export-Checks: `ok=true`; PyTorch-/TFLite-Vergleich fp32 max |d| 7,17e-7 (Encoder) / 4,35e-4 (Decoder); Greedy-Tokens gleich.

## Tests und Android

- Verifikation (Referenz, WER/Gate, Bundle-Inspektion): siehe [`verify/README.md`](verify/README.md).
- Android-Runner: siehe [`android/README.md`](android/README.md).

## Grenzen

- **8-s-Fenster** (`input_milliseconds: 8000`, 800 Mel-Frames, 100 Encoder-Frames); Padding am Fensterende wird per Null-Suffix erkannt.
- **Kein `clean_mode`** (editierter Text ohne Wiederholungen/Füllwörter) und keine Timestamps — beides bietet nur der NeMo-Checkpoint über `fluid_speech.py`.
- Es liegen die **Transformers-Gewichte** zugrunde; der kleine Zusatzblock des NeMo-Modells ist nicht enthalten. Dekodiert wird greedy (TDT), nicht mit Beam Search.

---

# Teil B: ONNX dynamisch int8 (v1.1.0)

Fluid Speech Pro als **dynamisch int8-quantisierter ONNX-Ordner** (`fluid_dyn`) für `sherpa-onnx` / Anti-Vocale. Quelle: HF `FluidVoice-Labs/fluid-speech-pro-onnx` (Rev. `fa588e9f…`, CC BY 4.0). Quantisierung mit `onnxruntime.quantization.quantize_dynamic` (`QuantType.QUInt8`, `MatMul`+`Conv`): Encoder 196× `DynamicQuantizeLinear` + 219× `MatMulInteger` + 48× `ConvInteger` (nur Pointwise-Convs; 30 Depthwise-/Subsampling-Convs bleiben fp32), 0× `MatMulNBits`; Decoder 2× `DynamicQuantizedLSTM`; Joiner 3× `DynamicQuantizeLinear`/`MatMulInteger`. Encoder-Metadaten: `model_type=nemo_transducer`, `feat_dim=128`, `vocab_size=8192`, `subsampling_factor=8`, `pred_hidden=640`, `pred_rnn_layers=2`, `normalize_type=per_feature`.

![Ergebnisübersicht: fluid_dyn vs. Stock Parakeet TDT 0.6B v3 int8](docs/fluid-dyn-results-overview.svg)

## Download / GitHub Release `v1.1.0`

Release: [`v1.1.0`](https://github.com/steimerbyte/fluid-speech-pro-litertlm/releases/tag/v1.1.0). Die 4 Modelldateien bilden einen self-contained Ordner (externe Gewichte eingebettet, `onnx.checker` OK):

| Asset | Größe (Bytes) | SHA-256 | Download |
|---|---:|---|---|
| `encoder.int8.onnx` | 655.505.348 | `23166fa896eaae2d35f9ef07ffd7ceb557d7da34b3d5ab07820faac3aaf4b530` | [encoder.int8.onnx](https://github.com/steimerbyte/fluid-speech-pro-litertlm/releases/download/v1.1.0/encoder.int8.onnx) |
| `decoder.int8.onnx` | 11.845.274 | `09e73f5ef2f6e7829972e8a6ad16f64133eec22fb4130be92df4830921188967` | [decoder.int8.onnx](https://github.com/steimerbyte/fluid-speech-pro-litertlm/releases/download/v1.1.0/decoder.int8.onnx) |
| `joiner.int8.onnx` | 6.355.280 | `577cd3b4cc5257dcbc7b1c6645b896dfaba54ea7df429d76a954366c3dd3f411` | [joiner.int8.onnx](https://github.com/steimerbyte/fluid-speech-pro-litertlm/releases/download/v1.1.0/joiner.int8.onnx) |
| `tokens.txt` | 93.939 | `d58544679ea4bc6ac563d1f545eb7d474bd6cfa467f0a6e2c1dc1c7d37e3c35d` | [tokens.txt](https://github.com/steimerbyte/fluid-speech-pro-litertlm/releases/download/v1.1.0/tokens.txt) |
| `sha256sums-dyn.txt` | 328 | `80d9d09c2783df63ac65e16e9332e626f2503450be10b3c4ca8274eb2ef333ae` | [sha256sums-dyn.txt](https://github.com/steimerbyte/fluid-speech-pro-litertlm/releases/download/v1.1.0/sha256sums-dyn.txt) (Prüfsummen der 4 Dateien; `sha256sum -c sha256sums-dyn.txt`) |

Einbau in Anti-Vocale: die 4 Dateien in einen Ordner legen und per SAF importieren (Familie **Transducer**) — dasselbe Schema wie beim bisherigen ONNX-Ordner, nur Ordner austauschen. Details: [`dynamic-onnx/README.md`](dynamic-onnx/README.md).

## Speed (Laptop i5-1335U, `sherpa-onnx` 2.0.4, 2 Threads, interleaved, Median)

| Modell | Mittel (4 Clips) | RTF | Relativ |
|---|---:|---:|---|
| **`fluid_dyn`** (dieser Export) | **2,113 s** | 0,137 | **0,92×** vs. `stock_int8` (≈ 8 % schneller), **0,475×** vs. weight-only (≈ 2,11× schneller) |
| `stock_int8` | 2,293 s | 0,148 | 1,00× |
| `fluid_int8` (weight-only, Quelle) | 4,452 s | 0,292 | 1,94× |

Messung: `taskset -c 0,2`, 1 Warmup + 3 Läufe; Per-Clip-Werte und Rohdaten in [`dynamic-onnx/README.md`](dynamic-onnx/README.md) und [`dynamic-onnx/results_dyn_t2.json`](dynamic-onnx/results_dyn_t2.json).

## WER-Präzision (FLEURS, 200 Clips, 25 Sprachen, 2297 s Audio, 2 Threads, greedy)

| Modell | Ref-Wörter | Edits | Mikro-WER | Leere Hyps | Decode |
|---|---:|---:|---:|---:|---:|
| **`fluid_dyn`** | 4237 | 507 | **11,97 %** | 0 | 270,9 s |
| **Stock Parakeet TDT 0.6B v3 int8** (`stock_int8`) | 4237 | 555 | 13,10 % | 0 | 269,6 s |

Delta **−1,13 pp** (95 %-KI [−2,22; −0,09] pp, paired Bootstrap 1000×, Seed 123), Clips besser/gleich/schlechter **62/98/40**; größte Sprachdeltas `sl_si` −10,29 pp, `el_gr` +8,29 pp, `et_ee` −8,00 pp. **Kurz-Fazit:** `fluid_dyn` ist über alle 25 Sprachen etwas genauer als Stock-int8 und ~8 % schneller; einzelne Sprachen kippen in beide Richtungen. Selbsttest 4 `verify/`-Clips: 3,26 % (fluid_dyn) vs. 8,70 % (stock_int8) vs. 2,17 % (fluid_wo), 92 Ref-Wörter.

Vollständige 25-Sprachen-Tabelle: [`dynamic-onnx/results_wer_table.md`](dynamic-onnx/results_wer_table.md). Eval-Skript, Manifeste, Transkripte und Reproduktionsbefehle: [`dynamic-onnx/README.md`](dynamic-onnx/README.md).

## Deutsch-Test (FLEURS de_de, 200 Clips)

FLEURS `de_de` test, erste 200 Clips, 4.471 Ref-Wörter, 2.817,9 s Audio, `sherpa-onnx` 2.0.4, 2 Threads, greedy; Normalisierung wie oben. 200-Clip-Test zur Absicherung der 8 de_de-Clips aus dem 25-Sprachen-Set.

![Deutsch-Test WER: fluid_dyn vs. Stock Parakeet TDT 0.6B v3 int8](docs/fluid-dyn-german-wer.svg)

| Modell | Edits/Ref-Wörter | Mikro-WER | Makro-WER | Clip-WER Median |
|---|---:|---:|---:|---:|
| **`fluid_dyn`** | 196 / 4471 | **4,3838 %** | 4,6648 % | 0,00 % |
| **Stock Parakeet TDT 0.6B v3 int8** (`stock_int8`) | 221 / 4471 | 4,9430 % | 5,1801 % | 3,67 % |

Delta **−0,56 pp** (95 %-KI [−1,15; 0,00] pp, paired Bootstrap 1000×, Seed 123), Clips besser/gleich/schlechter **45/131/24** (Edits); `fluid_dyn` 104/200 fehlerfreie Clips, `stock_int8` 92/200. Details, Top-5-Fehlerclips, Längen-Buckets, Transkripte und Rohdaten: [`dynamic-onnx/german-eval/README.md`](dynamic-onnx/german-eval/README.md).

## Lizenz und Attribution (beide Exporte)

- Modell-Lizenz: **CC BY 4.0** (`LICENSE` und `NOTICE` im Root).
- Attribution: **„Fluid Speech Pro by FluidVoice. Built on NVIDIA Parakeet TDT 0.6B v3 and Moondream Parakeet Ultra.“** (Parakeet TDT 0.6B v3: NVIDIA Corporation, CC BY 4.0; Moondream Parakeet Ultra: Moondream, CC BY 4.0).
