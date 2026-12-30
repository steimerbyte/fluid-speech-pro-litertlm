# Android arm64 Runner für Fluid Speech Pro (LiteRT-LM `omni_runner`)

Stand: 2026-12-30 · Build erfolgreich (NDK r27c), Smoke-Tests Baseline + Fluid Speech Pro auf A059P bestanden

## Status

| Punkt | Ergebnis |
|---|---|
| Release-Assets (v1.0.0) | `omni_runner`, `libwebgpu_dawn.so` und `fluid-speech-pro_int8_8s.litertlm` liegen als GitHub-Release-Assets `v1.0.0` (Links siehe Root-README); `android/LiteRT-LM/` und `android/tools/` werden lokal nachgebaut (siehe Bau-Abschnitt). |
| ADB-Gerät | **ja** – `<device-ip>:5555` (adb `-s <device-ip>:5555`), Modell **A059P** (Hersteller Nothing, `AsteroidsProEEA`), ABI **arm64-v8a**, **Android 17**, 8 Kerne, ~11 GB RAM, 89 GB frei auf `/data` |
| Prebuilt `omni_runner` | **nicht verfügbar** → Bau nötig |
| Runner | **`android/omni_runner` gebaut** – `//omni:omni_runner` aus LiteRT-LM v0.19.0, Bazel 7.6.1, `-c opt --config=android_arm64 --jobs=2`, NDK **r27c** (`27.2.12479018`) funktioniert. Build: 2.790 s (46,5 min), 4.476 Aktionen, `INFO: Build completed successfully`. ELF 64-bit LSB pie, ARM aarch64, 37.021.384 B, SHA256 `ea2e02d4…c27ac3`; auf Gerät unter `/data/local/tmp/fluid-speech-pro/omni_runner` |
| Smoke-Test | **bestanden** (Exit 0, `--backend=cpu --model_name=parakeet-tdt`, siehe Ergebnisse) |
| Bazelisk | `tools/bazelisk` v1.31.0 (7.823.520 B, SHA256 `37c6c243…393a4ce1` geprüft, `chmod +x`) |
| LiteRT-LM-Quellen | **`LiteRT-LM/` vorhanden** – v0.19.0-Tarball von codeload (tatsächlich 414.368.634 B, 128 s bei ~3,2 MB/s), entpackt nach `android/LiteRT-LM/` (910 MB, kein `.git`, `.bazelversion`=7.6.1). `omni/BUILD` enthält `cc_binary name = "omni_runner"` (Z. 217); `omni/` vollständig (Header, `omni_runner.cc`, `speech2text/parakeet_tdt.cc`); `prebuilt/android_arm64/` enthält echte Binaries (`libwebgpu_dawn.so` = unsere Datei, SHA256 `bfaa7e59…`; dazu `libLiteRtGpuAccelerator.so`, `libLiteRtOpenClAccelerator.so`, `libLiteRtWebGpuAccelerator.so`, `libGemmaModelConstraintProvider.so`). |
| NDK | `~/Android/Sdk/ndk/27.2.12479018` (**r27c**, `Pkg.Revision = 27.2.12479018`) – **Build damit erfolgreich**, r28b nicht nötig. |
| Baseline-Modell | `models/parakeet_tdt_0.6b_v3_5s_i8_stateful.litertlm` (614.588.752 B, SHA256 `66c5a74c…eeb3504` = HF-LFS-OID) |
| `libwebgpu_dawn.so` | `libwebgpu_dawn.so` (19.747.368 B, SHA256 `bfaa7e59…4a7290bb9`), aus LiteRT-LM `v0.19.0` `prebuilt/android_arm64/` (LFS via media.githubusercontent.com) – identisch mit der Datei im v0.19.0-Tarball |
| Testaudio | `testaudio/de_de_fleurs.wav`, `testaudio/en_us_fleurs.wav` (16 kHz mono PCM16), `testaudio/reference.json` |
| Testskript | `push_and_test.sh` (ausführbar, `bash -n` OK) |
| Fluid-Speech-Pro-Modell | `../fluid-speech-pro_int8_8s.litertlm` (615.506.288 B, vorhanden) – Default im Skript, per `--model PATH` oder 1. Positionsargument überschreibbar |

## Prebuilt-Prüfung (negativ)

- GitHub-Releases `google-ai-edge/LiteRT-LM`:
  - `v0.19.0`: `CLiteRTLM.xcframework.zip`, `CLiteRTLM_mac.xcframework.zip`, `libGemmaModelConstraintProvider.dylib`, `litert_lm_macos_arm64.tar.gz`, `litert_lm_main.macos_arm64`
  - `v0.19.1`: + `litert_lm_c_api-1.0.0.zip` (kein Android-arm64)
  - `v0.20.0/0.20.1`: nur macOS/XCFramework/C-API
  - `v0.20.2`: `litert_lm_main.android_x86_64` (x86_64, nicht arm64, und `litert_lm_main` ≠ `omni_runner`)
  - `v0.21.0`: `litert_lm_main.android_x86_64`, `litert_lm_main.linux_x86_64`, XCFramework, C-API
- Repo-Baum `prebuilt/android_arm64/` (v0.19.0, v0.21.0) enthält nur Shared Libs/BUILD, kein Binary. `v0.11.0` hatte `litert_lm_main.android_arm64` – alter LLM-Main-Runner, nicht `omni_runner`.
- CI (`.github/workflows/ml-ci-build-android.yml`) lädt bei Tags nur `litert_lm_main.android_x86_64` hoch, nie `omni_runner`.

## Bau (Etappe 2) – verifizierte Build-Sektion

Quelle: LiteRT-LM **v0.19.0**, Tag `v0.19.0` (wie im polnischen Referenz-Bundle `mlboydaisuke/parakeet-tdt-0.6b-pl-LiteRT`; dort auf Pixel 8a mit `--model_name=parakeet-tdt --backend=cpu` verifiziert). Geprüft per GitHub-raw: `.bazelrc`, `.bazelversion`, `.bazeliskrc`, `WORKSPACE`, `android_ndk_env.bzl`, `omni/BUILD`, `omni/README.md`, `docs/getting-started/build-and-run.md`.

### Verifizierte Fakten

- **Ziel:** `//omni:omni_runner` existiert in `omni/BUILD` (Z. 217, `cc_binary` mit `//omni/speech2text:parakeet_tdt` u. a.).
- **Config:** `.bazelrc` definiert `build:android_arm64` (→ `--config=android`, `--cpu=arm64-v8a`, `--fat_apk_cpu=arm64-v8a`, `--platforms=@org_tensorflow//...:arm64-v8a`); `build:android` setzt `--dynamic_mode=off`, `-ULITERT_DISABLE_OPENCL_SUPPORT`, `--define=xnn_enable_avxvnniint8=false`. Keine NDK-Version in `.bazelrc`/`WORKSPACE`.
- **NDK:** `WORKSPACE` nutzt `android_ndk_repository(name = "androidndk")` (aus `rules_android_ndk`, Kommentar „NDK 26+“) und registriert die Toolchain nur, wenn `ANDROID_NDK_HOME` gesetzt ist (`android_ndk_env.bzl` prüft exakt `ANDROID_NDK_HOME`). `ANDROID_NDK_ROOT` allein reicht nicht. Doku + CI verwenden `r28b` (`nttld/setup-ndk` → `ANDROID_NDK_HOME`); **r27c (27.2.12479018) wird vermutlich akzeptiert** (NDK ≥26), ist aber ungetestet → erst r27c probieren, bei Toolchain-/Linker-Fehlern r28b holen: `https://dl.google.com/android/repository/android-ndk-r28b-linux.zip` (722.264.879 B), entpacken nach `~/Android/Sdk/ndk/`.
- **SDK:** `~/Android/Sdk` (platform-tools, build-tools 34.0.0/35.0.0, platforms) vorhanden; `ANDROID_HOME`/`ANDROID_SDK_ROOT` sind in der Shell **nicht** gesetzt → im Build-Befehl exportieren. `cmake/ninja/java` fehlen (nicht nötig).
- **Bazel:** `.bazelversion` = `7.6.1`; `.bazeliskrc` setzt `BAZELISK_BASE_URL=https://github.com/bazelbuild/bazel/releases/download` (Bazelisk lädt Bazel 7.6.1 beim ersten Lauf aus GitHub ~50–60 MB – langsames Netz einplanen). `tools/bazelisk` muss im Repo-Root (`LiteRT-LM/`) laufen, sonst gilt `.bazelversion` nicht (Bazelisk nimmt sonst 9.4.0).
- **Build-Zeile:** `bazel build -c opt --config=android_arm64 //omni:omni_runner` (offizielle Android-Zeile in `omni/README.md` bzw. Parakeet-README; CI baut nur `//...` für x86_64).
- **`libwebgpu_dawn.so`:** wird nicht gebaut, sondern aus `prebuilt/android_arm64/` neben das Binary aufs Gerät gepusht (`omni/README.md`: `adb push bazel-bin/omni/omni_runner prebuilt/android_arm64/*.so …`). Unsere Datei ist die exakte v0.19.0-LFS-Datei (SHA256 geprüft) → passt. Weitere `.so`s dort (`libLiteRt*Accelerator.so`, `libGemmaModelConstraintProvider.so`) sind LFS-Pointer; für `--backend=cpu` laut polnischem Referenz-Bundle nicht nötig (nur `libwebgpu_dawn.so`), bei Bedarf via `https://media.githubusercontent.com/media/google-ai-edge/LiteRT-LM/v0.19.0/prebuilt/android_arm64/<name>` nachladen.
- **Output-Root:** Bazel-Standard ist `~/.cache/bazel` (auf /home); trotzdem explizit `--output_user_root="$HOME/.cache/bazel-out"` setzen. Nichts Großes in `/tmp` (12G tmpfs).

### Offene Downloads (vor Lock-Start, reine Downloads ohne Lock)

```bash
cd android  # vom Repository-Root
# 1) Quellen (~26,9 MB, codeload ~35 KB/s aktuell, kein Range/Resume → in einem Rutsch; 3–15 min je nach Netz)
curl -sL --retry 5 --retry-all-errors --max-time 1800 -o LiteRT-LM-v0.19.0.tar.gz \
  "https://codeload.github.com/google-ai-edge/LiteRT-LM/tar.gz/refs/tags/v0.19.0" \
  && tar -xzf LiteRT-LM-v0.19.0.tar.gz && mv LiteRT-LM-0.19.0 LiteRT-LM && rm LiteRT-LM-v0.19.0.tar.gz
# 2) optional nur falls r27c scheitert: NDK r28b (722 MB) nach ~/Android/Sdk/ndk/ entpacken
```

### Bau unter globalem Lock (2 Jobs/Threads)

```bash
cd android  # vom Repository-Root
export ANDROID_HOME="$HOME/Android/Sdk" ANDROID_SDK_ROOT="$HOME/Android/Sdk"
export ANDROID_NDK_HOME="$HOME/Android/Sdk/ndk/27.2.12479018"   # oder .../android-ndk-r28b
flock -w 3600 /tmp/omp-global-build.lock -c '
  cd LiteRT-LM &&
  CARGO_BUILD_JOBS=2 OMP_NUM_THREADS=2 RAYON_NUM_THREADS=2 MAKEFLAGS=-j2 \
  ../tools/bazelisk --output_user_root="$HOME/.cache/bazel-out" \
    build -c opt --config=android_arm64 --jobs=2 --local_cpu_resources=2 \
    //omni:omni_runner'
# Ergebnis holen/prüfen
cp LiteRT-LM/bazel-bin/omni/omni_runner omni_runner && chmod +x omni_runner && file omni_runner
```
- **Dauer:** nicht aus CI-Logs abschätzbar (Logs nicht öffentlich ohne Auth; CI baut x86_64 auf 16-Core mit sccache); realistisch **20–45 min** auf 2 Jobs inkl. Bazel-7.6.1-Download, External-Repo-Fetches (LiteRT/XNNPACK/protobuf/Rust) und C++-Kompilierung; Bazel-Cache mehrere GB auf /home (343 GB frei).
- Laufzeit-Optionen aus `omni/omni_runner.cc` (v0.19.0): `--model_name`, `--model_path`, `--backend` (Default `cpu`), `--cache_dir`, `--audio_path`, `--output_path`, `--num_threads` (Default 4), `--overlap_ratio` (0.4), `--text_merger_type` (`timestamp`). `--model_name=parakeet-tdt` ist Alias für `parakeet-tdt-0.6b-v3`.

## Push-/Testbefehl

```bash
cd android  # vom Repository-Root
# Fluid Speech Pro (Default-Modellpfad):
./push_and_test.sh
# Baseline-Modell jetzt testen (sobald android/omni_runner gebaut ist):
./push_and_test.sh --model models/parakeet_tdt_0.6b_v3_5s_i8_stateful.litertlm
# gezielt DE+EN + Aufräumen auf dem Gerät:
./push_and_test.sh --model models/parakeet_tdt_0.6b_v3_5s_i8_stateful.litertlm testaudio/de_de_fleurs.wav testaudio/en_us_fleurs.wav --clean
```
Ablauf: prüft `adb devices`, pusht `omni_runner`, `libwebgpu_dawn.so`, Modell (skip wenn Remote-Größe gleich) und WAVs nach `/data/local/tmp/fluid-speech-pro/`, `chmod 755`, ruft je WAV:
```
cd /data/local/tmp/fluid-speech-pro && LD_LIBRARY_PATH=. ./omni_runner \
  --backend=cpu --model_name=parakeet-tdt --model_path=<model>.litertlm \
  --cache_dir=. --audio_path=<clip>.wav --output_path=<clip>.txt && cat <clip>.txt
```

## Testaudio (FLEURS test, google/fleurs)

- `de_de_fleurs.wav` (17,94 s): „Für die besten Aussichten auf Hongkong sollten Sie die Insel verlassen und zum gegenüberliegenden Ufer von Kowloon fahren.“ (`10004059102127011984.wav`)
- `en_us_fleurs.wav` (10,56 s): „However, due to the slow communication channels, styles in the west could lag behind by 25 to 30 year.“ (`1003119935936341070.wav`)
- Quelle: `data/<cfg>/audio/test.tar.gz` (erster WAV-Eintrag gestreamt) + `data/<cfg>/test.tsv`; Original war `pcm_f32le`, mit ffmpeg auf 16 kHz mono `pcm_s16le` konvertiert. Referenzen in `reference.json`.
- Hinweis: Clips sind 10–18 s lang (> 8-s-Fenster von Fluid Speech Pro); `omni_runner` streamt beliebig lange Dateien in Chunks (`--overlap_ratio=0.4`).

## Ergebnisse / offene Punkte

### Build-Log

- `android/build.log`: `INFO: Elapsed time: 2790.054s, Critical Path: 119.90s`, `4476 processes`, `Build completed successfully`. Bazel-Output-Root `~/.cache/bazel-out` (9,3 GB auf /home), Lock `/tmp/omp-global-build.lock` nach Build-Ende **frei**, Bazel-Server heruntergefahren.
- Build-Befehl (Service `bazel-omni`, Env wie oben): `flock -w 3600 /tmp/omp-global-build.lock -c 'cd .../android/LiteRT-LM && ../tools/bazelisk --output_user_root="$HOME/.cache/bazel-out" build -c opt --config=android_arm64 --jobs=2 --local_cpu_resources=2 //omni:omni_runner'`.

### Smoke-Test auf A059P (16:36–16:37, CPU-Backend, 16-kHz-mono-WAVs)

| Modell | Clip | Transkript (Gerät) | Loaded / Completed | Exit |
|---|---|---|---|---|
| Baseline `parakeet_tdt_0.6b_v3_5s_i8_stateful.litertlm` (615 MB) | DE 17,9 s | „Für die besten Aussichten auf Hongkong Kong sollten sie die Insel verlassen und zum Gegenüberliegenden Ufer von Kowlun fahren.“ | 1,490 s / 1,855 s | 0 |
| Baseline | EN 10,6 s | „However, due to the slow communication channels, styles lag behind by twenty-five to thirty years.“ | 0,121 s / 1,153 s | 0 |
| Fluid `fluid-speech-pro_int8_8s.litertlm` (615,5 MB) | DE 17,9 s | „Für die besten Aussichten auf Hongkong sollten sie die Insel verlassen und zum gegenüberliegenden Ufer von Kovlun fahren.“ | 1,491 s / 2,347 s | 0 |
| Fluid | EN 10,6 s | „However, due to the slow communication channels, styles in the West could lag behind by 25 to 30 years.“ | 0,105 s / 1,949 s | 0 |

- Referenzen: DE „…Ufer von Kowloon…“, EN „…styles in the west could lag behind by 25 to 30 year.“ → Fluid trifft EN vollständig (inkl. „in the West could“), DE bis auf „Kovlun/Kowloon“; Baseline lässt EN „in the west could“ weg und verdoppelt DE „Kong Kong“.
- Gesamtlaufzeit je `push_and_test.sh` ~33–34 s (davon ~25–27 s Modell-Push per adb über WLAN 21–23 MB/s); Inferenz ~1–2,3 s pro Clip; XNNPACK-Weight-Cache (~573 MB) auf dem Gerät unter `/data/local/tmp/fluid-speech-pro/`, Modell-Dateien bleiben dort (Aufräumen: `adb shell rm -rf /data/local/tmp/fluid-speech-pro`).
- Offene Punkte: keine kritischen; GPU-Backend (`--backend=gpu`) nicht getestet (laut Referenz-Bundle liefert es leeres Transkript, CPU empfohlen); weitere `prebuilt/android_arm64/*.so` (GPU/OpenCL/WebGPU/Gemma) liegen im Tarball, wurden aber nicht gepusht/getestet, da CPU-Only funktioniert.
