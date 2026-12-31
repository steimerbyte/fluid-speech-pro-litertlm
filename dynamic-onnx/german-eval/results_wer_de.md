# FLEURS de_de – WER-Vergleich: `fluid_dyn` vs. Stock Parakeet TDT 0.6B v3 int8

- **Datum:** 2026-12-31
- **Korpus:** FLEURS `de_de` test, erste 200 Clips (`de_de_0000`..`de_de_0199`), 4.471 Referenzwörter, 2.817,9 s Audio (Ø 14,09 s, Median 12,27 s, min 4,44 s, max 46,50 s); Quelle: HF `FluidInference/fleurs` (16 kHz mono WAV)
- **Modelle:** `fluid_dyn` = Fluid Speech Pro ONNX dynamisch int8 (Release `v1.1.0`, `onnx/antivokal-dyn/`) vs. **Stock Parakeet TDT 0.6B v3 int8** (`stock_int8`, `onnx/bench-why/stock/`)
- **Lauf:** `sherpa-onnx` 2.0.4, `OfflineRecognizer.from_transducer`, `model_type=nemo_transducer`, `feature_dim=128`, `greedy_search`, 2 Threads
- **Normalisierung:** NFKC, lowercase, Apostroph-Vereinheitlichung, Bindestriche→Space, Satzzeichen→Space, Tausendertrenner entfernt, Dezimalkomma→Punkt, Whitespace kollabiert; Akzente/Umlaute bleiben erhalten; Edits = Levenshtein über Wort-Tokens (`normalize_text`/`word_tokens`/`edit_distance` aus `onnx/eval-fluiddyn/eval_wer.py`)
- **Edits nachgerechnet:** Alle 200 Clips je Modell aus `ref`/`hyp` neu ausgewertet → 0 Abweichungen zu den JSONL-`edits`; Summen exakt 196 (fluid_dyn) und 221 (stock_int8), 4.471 Ref-Wörter

## Ergebnis

| Modell | Clips | Ref-Wörter | Edits | Mikro-WER | Makro-WER (Clip-Mittel) | Clip-WER Median | Fehlerfreie Clips | Leere Hyps | Decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`fluid_dyn`** | 200 | 4.471 | 196 | **4,3838 %** | 4,6648 % | 0,00 % | 104 | 0 | 533,2 s |
| **Stock Parakeet TDT 0.6B v3 int8** (`stock_int8`) | 200 | 4.471 | 221 | 4,9430 % | 5,1801 % | 3,67 % | 92 | 0 | 525,2 s |

- **Delta (fluid_dyn − stock_int8):** Mikro-WER **−0,56 pp** (−0,0056 absolut); Makro-WER −0,52 pp; 25 Edits weniger bei identischen 4.471 Ref-Wörtern.
- **Paired Bootstrap** (1.000 Resamples à 200 Clips mit Zurücklegen, dieselben Indizes für beide Modelle, Seed 123, Statistik = Mikro-WER-Delta): 95 %-KI **[−1,153; 0,000] pp** (Perzentil-Indizes 24/974 wie in `eval_wer.py`; lineare Interpolation [−1,149; +0,001] pp); Bootstrap-Mittel −0,5650 pp, Median −0,5637 pp, Spannweite [−1,411; +0,309] pp; 96,80 % der Resamples favorisieren `fluid_dyn`.
- **Clipweise (Edits fluid_dyn vs. stock_int8):** besser **45**, gleich **131**, schlechter **24** (Summe ΔEdits −25; Ø −0,125 Edits/Clip).
- **Median-Clip-WER:** `fluid_dyn` 0,00 % (104/200 Clips fehlerfrei), `stock_int8` 3,67 % (92/200 fehlerfrei).
- **Hinweis Decode-Zeit:** 533,2 s vs. 525,2 s in diesem seriellen Lauf (kein Tempo-Benchmark; RTF 0,189 vs. 0,186 – Tempo siehe `results_dyn_t2.json`).

## WER nach Audiolänge (Mikro-WER)

| Audiolänge | Clips | Ref-Wörter | Edits fluid_dyn | Edits stock_int8 | `fluid_dyn` | Stock `int8` | Delta (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| <8 s | 30 | 473 | 19 | 17 | 4,017 % | 3,594 % | +0,423 |
| 8–12 s | 69 | 1459 | 53 | 79 | 3,633 % | 5,415 % | −1,782 |
| 12–16 s | 40 | 930 | 48 | 50 | 5,161 % | 5,376 % | −0,215 |
| 16–20 s | 31 | 700 | 48 | 46 | 6,857 % | 6,571 % | +0,286 |
| ≥20 s | 30 | 909 | 28 | 29 | 3,080 % | 3,190 % | −0,110 |

## Top-5 schlechteste Clips

### `fluid_dyn`

| id | Edits / Ref-Wörter | Clip-WER | Dauer | ref | hyp |
|---|---:|---:|---:|---|---|
| de_de_0021 | 4 / 12 | 33,33 % | 13,80 s | Der Scotturb-Bus 403 fährt regelmäßig über Cabo da Roca nach Sintra. | Der Scotap Bus vierhundert drei fährt regelmäßig über Cabo da Rocca nach Sintra. |
| de_de_0019 | 4 / 14 | 28,57 % | 8,82 s | Lakkha Singh präsentierte den Chhappan Bhog Bhajan ebenfalls. Der Sänger Raju Khandelwal begleitete ihn. | Laka Singh präsentierte den Chapan Bog Bhayan ebenfalls, der Sänger Raju Khandelwal begleitete ihn. |
| de_de_0187 | 3 / 11 | 27,27 % | 5,40 s | Die Korrelation zwischen Gehirnpathologie und Verhalten stützt Wissenschaftler in ihrer Forschung. | Die Korrelation zwischen Gehirnpathologie und Verhalten stützt Wissenschaftlern ihre Forschung. |
| de_de_0050 | 4 / 17 | 23,53 % | 6,12 s | Deshalb rauchen die Darsteller auf der Bühne Cannabisjoints und das Theater selbst ermutigt das Publikum zum Mitmachen. | Deshalb brauchen die Darsteller auf der Bühne Cannabis-Joints und das Theater selbst ermutigt, das Publikum zu mitmachen. |
| de_de_0138 | 4 / 17 | 23,53 % | 9,96 s | Der Mosasaurus war das größte Raubtier seiner Zeit, somit fürchtete er sich vor nichts außer anderen Mosasauriern. | Der Mossasaurus war der größte Raubtier seiner Zeit, somit fürchtete er sich von nichts außer anderen Mossasauriern. |

### Stock Parakeet TDT 0.6B v3 int8 (`stock_int8`)

| id | Edits / Ref-Wörter | Clip-WER | Dauer | ref | hyp |
|---|---:|---:|---:|---|---|
| de_de_0019 | 5 / 14 | 35,71 % | 8,82 s | Lakkha Singh präsentierte den Chhappan Bhog Bhajan ebenfalls. Der Sänger Raju Khandelwal begleitete ihn. | Lakas Singh präsentierte den Japan Bobyan ebenfalls, der Sänger Raju Kanal begleitete ihn. |
| de_de_0047 | 4 / 12 | 33,33 % | 9,78 s | Der Scotturb-Bus 403 fährt regelmäßig über Cabo da Roca nach Sintra. | Der Scota-Bus 403 fährt regelmäßig über Cabo Doka nach Zintra. |
| de_de_0130 | 6 / 20 | 30,00 % | 16,56 s | Die Schlagmänner der mittleren Reihe, Sachin Tendulkar und Rahul Dravid, zeigten gute Leistungen und erzielten eine Partnerschaft mit 100 Runs. | Die Schlagmänner der mittleren Reihe Sahin Tendulkar und Ragul Drawid zeigten gute Leistungen und erhielten eine Partnerschaft mit Hund Trans. |
| de_de_0188 | 5 / 17 | 29,41 % | 14,64 s | Die regierende Partei, die South West Africa People's Organisation (SWAPO), behielt bei den Parlamentswahlen desgleichen eine Stimmenmehrheit. | Die regierende Partei die Southwest Africa Peoples Organization kurz SWAPO behielt bei den Parlamentswahlen desgleichen eine Stimmenmehrheit. |
| de_de_0050 | 4 / 17 | 23,53 % | 6,12 s | Deshalb rauchen die Darsteller auf der Bühne Cannabisjoints und das Theater selbst ermutigt das Publikum zum Mitmachen. | Deshalb brauchen die Darsteller auf der Bühne Cannabis-Joints und das Theater selbst ermutigt, das Publikum zu mitmachen. |

## Reproduktion

```sh
cd onnx/eval-de-de
OMP_NUM_THREADS=2 ../.venv/bin/python ../eval-fluiddyn/eval_wer.py \
  --model fluid_dyn --manifest manifest.jsonl --outdir run_fluid_dyn --num-threads 2
OMP_NUM_THREADS=2 ../.venv/bin/python ../eval-fluiddyn/eval_wer.py \
  --model stock_int8 --manifest manifest.jsonl --outdir run_stock_int8 --num-threads 2
```

Rohdaten: [`summary_de.json`](summary_de.json) (inkl. Bootstrap-Resample-Array und Per-Clip-Werten), [`transcripts_fluid_dyn.jsonl`](transcripts_fluid_dyn.jsonl), [`transcripts_stock_int8.jsonl`](transcripts_stock_int8.jsonl), [`manifest.jsonl`](manifest.jsonl).
