# WER-Eval Fluid Speech Pro ONNX vs. Stock Parakeet int8

## Gesamt

| Modell | Clips | Ref-Wörter | Edits | Mikro-WER | Makro-WER (Sprachen) | Leere Hyps | Audio-Sek | Decode-Sek |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fluid_dyn | 200 | 4237 | 507 | 11.97% | 12.00% | 0 | 2297.1 | 270.9 |
| stock_int8 | 200 | 4237 | 555 | 13.10% | 13.25% | 0 | 2297.1 | 269.6 |

## Paarvergleich: fluid_dyn_vs_stock_int8 (Delta = WER_a - WER_b)

- Mikro-WER-Delta: -1.13 pp (95%-KI [-2.22, -0.09] pp, paired Bootstrap 1000×, seed 123)
- Clips besser/gleich/schlechter (a vs b): 62/98/40
- Größte Sprachunterschiede: sl_si -10.29 pp, el_gr +8.29 pp, et_ee -8.00 pp

## Pro Sprache (Mikro-WER)

| Sprache | Clips fluid_dyn | stock_int8 |
|---|---:|---:|
| bg_bg | 8 | 8.18% | 12.27% |
| cs_cz | 8 | 10.47% | 9.88% |
| da_dk | 8 | 16.67% | 16.67% |
| de_de | 8 | 1.65% | 2.20% |
| el_gr | 8 | 43.90% | 35.61% |
| en_us | 8 | 3.87% | 2.58% |
| es_419 | 8 | 3.74% | 3.21% |
| et_ee | 8 | 12.00% | 20.00% |
| fi_fi | 8 | 6.29% | 6.99% |
| fr_fr | 8 | 6.70% | 6.70% |
| hr_hr | 8 | 10.33% | 15.22% |
| hu_hu | 8 | 13.51% | 15.54% |
| it_it | 8 | 5.98% | 1.63% |
| lt_lt | 8 | 21.60% | 20.80% |
| lv_lv | 8 | 23.24% | 27.57% |
| mt_mt | 8 | 22.36% | 24.22% |
| nl_nl | 8 | 9.26% | 8.64% |
| pl_pl | 8 | 7.91% | 8.63% |
| pt_br | 8 | 5.29% | 5.77% |
| ro_ro | 8 | 9.60% | 14.65% |
| ru_ru | 8 | 1.90% | 4.43% |
| sk_sk | 8 | 10.00% | 9.38% |
| sl_si | 8 | 16.18% | 26.47% |
| sv_se | 8 | 25.71% | 26.43% |
| uk_ua | 8 | 3.65% | 5.84% |
