# FLEURS test subset for Fluid Speech Pro ONNX vs Parakeet TDT 0.6B v3 WER eval

- Created: 2026-12-31
- Source: Hugging Face `FluidInference/fleurs` (reorganized FLEURS `test`, 16 kHz mono WAV, transcriptions + durations)
- Per-language metadata: `https://huggingface.co/datasets/FluidInference/fleurs/resolve/main/<locale>/<locale>.csv`
- Audio URL template: `https://huggingface.co/datasets/FluidInference/fleurs/resolve/main/<locale>/<id>.wav` (e.g. `https://huggingface.co/datasets/FluidInference/fleurs/resolve/main/de_de/de_de_0000.wav`)
- Selection: first 8 rows (offset 0..7) of each language's test split
- `ref` = original cased/punctuated FLEURS transcription (`raw_transcription`); `ref_norm` = lowercased, punctuation-stripped (`transcription`)
- Languages: 25 | Clips: 200 | Skipped: none

| Language | Clips | Size (bytes) | Size |
|:---|---:|---:|---:|
| bg_bg | 8 | 3189472 | 3.19 MB |
| hr_hr | 8 | 2799712 | 2.80 MB |
| cs_cz | 8 | 3327712 | 3.33 MB |
| da_dk | 8 | 3097312 | 3.10 MB |
| nl_nl | 8 | 2400352 | 2.40 MB |
| en_us | 8 | 2241632 | 2.24 MB |
| et_ee | 8 | 3168352 | 3.17 MB |
| fi_fi | 8 | 3848032 | 3.85 MB |
| fr_fr | 8 | 2805472 | 2.81 MB |
| de_de | 8 | 3300832 | 3.30 MB |
| el_gr | 8 | 2678752 | 2.68 MB |
| hu_hu | 8 | 3204832 | 3.20 MB |
| it_it | 8 | 3250912 | 3.25 MB |
| lv_lv | 8 | 3321952 | 3.32 MB |
| lt_lt | 8 | 2360032 | 2.36 MB |
| mt_mt | 8 | 3264352 | 3.26 MB |
| pl_pl | 8 | 2304352 | 2.30 MB |
| pt_br | 8 | 3383392 | 3.38 MB |
| ro_ro | 8 | 2845792 | 2.85 MB |
| sk_sk | 8 | 2820832 | 2.82 MB |
| sl_si | 8 | 2037472 | 2.04 MB |
| es_419 | 8 | 2841952 | 2.84 MB |
| sv_se | 8 | 3070432 | 3.07 MB |
| ru_ru | 8 | 3490912 | 3.49 MB |
| uk_ua | 8 | 2461792 | 2.46 MB |
| **Total** | **200** | **73516640** | **73.52 MB** |
