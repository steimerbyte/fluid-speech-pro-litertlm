# FLEURS test subset (de_de) für Fluid Speech Pro ONNX WER-Eval

- Erstellt: 2026-12-31
- Quelle: Hugging Face `FluidInference/fleurs` (reorganisiertes FLEURS `test`, 16 kHz mono WAV, Transkripte + Dauern)
- Metadaten: `https://huggingface.co/datasets/FluidInference/fleurs/resolve/main/de_de/de_de.csv`
- Audio-URL-Template: `https://huggingface.co/datasets/FluidInference/fleurs/resolve/main/de_de/<id>.wav` (z. B. `https://huggingface.co/datasets/FluidInference/fleurs/resolve/main/de_de/de_de_0000.wav`)
- Auswahl: erste 200 Zeilen (Zeilen 0..199) des `de_de`-Test-Splits in CSV-Reihenfolge
- `ref` = rohe FLEURS-Transkription (`raw_transcription`, mit Satzzeichen/Groß-/Kleinschreibung); `ref_norm` = NFKC, lowercase, Satzzeichen→Space, Whitespace kollabiert
- Audio **nicht im Repo**: in [`manifest.jsonl`](manifest.jsonl) und den Transkripten relativ zu diesem Ordner als `fleurs/de_de/<id>.wav` (Download per URL-Template oben)
- Sprachen: 1 (de_de) | Clips: 200 | Ref-Wörter: 4.471 | Audio: 2.817,9 s | Fehlende Clips: keine

| Language | Clips | Dauer (s) | Größe (bytes) | Größe |
|:---|---:|---:|---:|---:|
| de_de | 200 | 2817.90 | 90181600 | 86.00 MB |
| **Total** | **200** | **2817.90** | **90181600** | **86.00 MB** |
