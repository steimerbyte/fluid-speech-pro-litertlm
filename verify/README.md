# Desktop verification harness (MediaPipe AudioTranscriber)

Status: Etappe 1 (Audio, Referenzen, Skript, Baseline-Modell) fertig; Smoke-Test
mit dem Baseline-Modell bestanden (siehe unten). Installbefehl (fuer die
Reproduktion aus dem uv-Cache):

## Runner

- Runner: MediaPipe 1.2.0 `AudioTranscriber` (CPU delegate)
  (`mediapipe.tasks.python.audio.audio_transcriber`)
- Alternative geprueft: `uvx litert-lm@0.20.1` ist ein LLM-CLI (`litert-lm run`,
  Chat/Attachments) und bietet keinen Speech2Text/ASR-Befehl fuer Parakeet.
- Modell: `litert-community/parakeet-tdt-0.6b-v3`
  `parakeet_tdt_0.6b_v3_5s_i8_stateful.litertlm`
  (614.588.752 B, sha256 `66c5a74cf6c2c1d2b990901f6cece5bb53e3214dbceafa0989900a6f0eeb3504`)

## Install

```sh
uv venv verify/.venv
flock -w 3600 /tmp/omp-global-build.lock -c \
  'UV_THREADPOOL_SIZE=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 \
   uv pip install --python verify/.venv/bin/python \
     verify/.cache/wheels/opencv_contrib_python-5.1.0.95-cp37-abi3-manylinux_2_28_x86_64.whl \
     mediapipe==1.2.0 numpy soundfile huggingface_hub'
```

Hinweis: PyPI-CDN war extrem langsam; das 89-MB-OpenCV-Wheel wurde per
Parallel-Range-Download geholt (sha256 `7f1167...e513a5`) und lokal installiert.
Der Offline-Install nutzt `--offline` aus dem uv-Cache.

## Aufruf

```sh
verify/.venv/bin/python verify/transcribe.py \
  verify/models/parakeet_tdt_0.6b_v3_5s_i8_stateful.litertlm \
  verify/audio/de_de_1.wav
```

Exit 0 nur bei nicht-leerem Transkript; Transkript auf stdout.

## Testdaten

`verify/audio/*.wav`: 16 kHz mono PCM16 WAV, Ausschnitte aus FLEURS-Test
(`google/fleurs`, `data/{de_de,en_us}/audio/test.tar.gz`, TSV-Zeilen 1 und 20).
Referenztexte in `verify/reference.json`.

| Datei | Sprache | Dauer | Referenz |
|---|---|---|---|
| `de_de_1.wav` | de | 25.86 s | Löwenrudel agieren ähnlich wie Wolfs- oder Hunderudel, … |
| `de_de_2.wav` | de | 12.84 s | Da Kometen vor langer Zeit mit der Erde zusammenprallten, … |
| `en_us_1.wav` | en | 12.64 s | Unfortunately, studying traffic flow is difficult because driver behavior cannot … |
| `en_us_2.wav` | en | 12.12 s | Current senator and Argentine First Lady Cristina Fernandez de Kirchner … |

## Smoke-Test (Baseline, bestanden)

Runner: MediaPipe 1.2.0 (`AudioTranscriber`, CPU), numpy 2.6.0, soundfile 0.14.0.
Aufruf: `verify/.venv/bin/python verify/transcribe.py verify/models/parakeet_tdt_0.6b_v3_5s_i8_stateful.litertlm <wav>`
(Log-Zeilen gehen auf stderr, Transkript auf stdout).

| Clip | Exit | Laufzeit | Transkript vs. Referenz |
|---|---|---|---|
| `de_de_1.wav` | 0 | 6.02 s | inhaltlich korrekt: „Löwenrudel agieren ähnlich wie Wolfs- oder Hunderudel, Tiere, die den Löwen … überraschend [ä]hneln und ebenso tödlich gegenüber ihrer Beute sind.“ (kleinere ASR-Fehler: „Лювенрудель“, „enel“) |
| `en_us_1.wav` | 0 | 4.26 s | inhaltlich korrekt: „Unfortunately, [st]udying traffic flow is difficult because driver behavior cannot be predicted with[out one-hundred per]cent certainty.“ |

Beide Läufe liefern nicht-leeren Text (203 bzw. 115 Zeichen), Exit 0.

## Fluid Speech Pro (finales .litertlm)

Datei: `../fluid-speech-pro_int8_8s.litertlm`, 615.506.288 B, sha256
`1c6f35c10949bef4dfb691712fe9dee8f18b335f2ec42af35723ecf559f697e6`
(`sha256sum -c sha256sums.txt`: OK). Geladen mit MediaPipe 1.2.0
`AudioTranscriber` (CPU), Aufruf wie oben, keine Clean-Mode/Timestamps erwartet.

| Clip | Exit | Zeit | Transkript-Auszug | Bewertung |
|---|---|---|---|---|
| `de_de_1.wav` | 0 | 6.43 s | „Löwenrudel agieren ähnlich wie Wolfs oder Hunderudel. Tiere, die den Löwen aber nicht anderen Großkatzen im Verhalten überraschend enel, und ebenso tödlich gegenüber ihrer Beute sind.“ | inhaltlich korrekt; ein Wortfehler („enel“ statt „ähneln“), Interpunktion leicht abweichend |
| `de_de_2.wav` | 0 | 3.07 s | „Da Kometen vor langer Zeit mit der Erde zusammenbreiten, versprechen sich die Wissenschaftler Einblicke, wie Planeten, insbesondere die Erde, entstehen.“ | korrekt; ein Wortfehler („zusammenbreiten“ statt „zusammenprallten“) |
| `en_us_1.wav` | 0 | 2.84 s | „Unfortunately, studying traffic flow is difficult because driver behavior cannot be predicted with 100% certainty.“ | korrekt („100%“ statt „one-hundred percent“) |
| `en_us_2.wav` | 0 | 2.39 s | „Current Senator and Argentine First Lady Cristina Fernandez de Kirchner announced her presidential candidacy yesterday evening in La Plata, a city 50 kilometers 31 miles away from Buenos Aires.“ | korrekt; Zahlangabe leicht umformuliert („50 kilometers 31 miles“) |

Alle 4 Clips: Exit 0, nicht-leere Ausgabe, keine Sprachmischung/Artefakte,
deutlich schneller als Echtzeit; Inhalt deckt sich mit FLEURS-Referenz.
Gesamturteil: brauchbar.
