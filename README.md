# Fluid Speech Pro (Parakeet TDT) für LiteRT-LM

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
