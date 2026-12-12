# Simple Diffusion GGUF (macOS)

**An offline macOS desktop studio for Stable Diffusion models** — inspect, safety-screen, quantize to GGUF, safely convert pickle files to `.safetensors`, merge checkpoints and LoRAs, compare renders side by side on Apple Silicon GPU (with runtime LoRA/LyCORIS and family-matched negative embeddings), batch-upscale images with Real-ESRGAN, craft deterministic prompts with 427 built-in profiles, and organize everything in a living local model registry.

- **100% offline & self-contained** — no Python environment, no Homebrew packages, no accounts, no cloud, and no telemetry.
- **Native Apple Silicon GPU acceleration** for test rendering and tiled image upscaling (conversion and merging run locally on CPU).
- **Zero-code-execution safety** — static pickle scanning on `.ckpt`, `.pt`, `.pth`, and `.bin` archives, explicit risk confirmation gates, and pure-native Pickle → `.safetensors` conversion without invoking Python.

> **Downloads:** Grab the latest macOS installer (`.dmg`) from the [Releases page](https://github.com/MushroomFleet/sd-2-gguf-macos/releases).

---

## Installation (macOS)

### System Requirements
- **macOS** on **Apple Silicon** (`M1` / `M2` / `M3` / `M4` / `M5`, `arm64`)
- Enough RAM/disk space for the checkpoints you choose to convert, merge, or render (models and upscalers are supplied by you; none are bundled in the installer)

### Installing from the `.dmg`
1. Download the latest `Simple Diffusion GGUF_<version>_aarch64.dmg` from [Releases](https://github.com/MushroomFleet/sd-2-gguf-macos/releases).
2. Double-click the `.dmg` to mount it.
3. Drag **Simple Diffusion GGUF.app** into your **Applications** folder.
4. Eject the disk image and launch **Simple Diffusion GGUF** from Applications.

Release `.dmg` installers are **Developer ID signed, Apple-notarized, and stapled**, so they open directly under macOS Gatekeeper without extra security overrides.

---

## The Seven Tabs at a Glance

| Tab | What It Does |
| --- | --- |
| **Convert** | Quantize `.ckpt` / `.safetensors` checkpoints into `.gguf` (`Q8_0`–`Q4_0`), or batch-convert `.ckpt` / `.pt` / `.pth` / `.bin` pickle files into clean `.safetensors` without running Python. |
| **Merge** | Transfer UNet weight differences (**Add difference**), bake 1–16 LoRAs into a checkpoint (**Merge LoRAs**), or extract a kohya `.safetensors` LoRA from two checkpoints (**Extract LoRA**). |
| **Test & compare** | Render multiple checkpoints, merged models, and quantized GGUFs side by side on GPU with identical seeds, presets, schedulers, and family-matched negative embeddings (including baseline A/B). |
| **LoRA Test & Compare** | Test runtime LoRA and LyCORIS adapters (**Stacked**, **Individual A/B**, or **Weight sweep**) directly on GGUF and FP16 checkpoints without modifying weights on disk. |
| **Upscale** | Batch-upscale single images, multi-selected images, or whole folders on GPU using your own Real-ESRGAN, ESRGAN, or MoSR upscaler models. |
| **Prompt Playground** | Explore deterministic **ZeroPrompt** + **ZeroENH** prompt generation across **427 built-in profiles**, edit profiles inline, preview batches, Quick Render on GPU, and lock active profiles for all render tabs. |
| **MODELS** | Your living local model registry — explicitly register Checkpoints, LoRAs/LyCORIS, Negative Embeddings, and Upscalers by parent model family; missing/moved paths are silently pruned on startup. |

---

## Features

### 1. Convert — GGUF Quantization & Safe Pickle → `.safetensors`
- **Drag-and-drop or native file browser:** Load single or multiple `.ckpt` and `.safetensors` checkpoints (or pick directly from **MODELS**). Already-loaded paths are silently deduplicated.
- **Non-blocking checkpoint inspection:** Inspects files asynchronously without freezing the UI — displaying file size, container format, detected model family (`SD 1.x`, `SD 2.x`, `SDXL`, or `Unknown`), numeric precision (`f16`, `f32`, `bf16`, `mixed`), parameter count, structural health/prediction advisories, and live estimated output sizes per quantization tier.
- **Five GGUF quantization tiers:** Select any combination of `Q8_0`, `Q5_1`, `Q5_0`, `Q4_1`, and `Q4_0` (with **All** / **None** toggles and `Q8_0` selected by default).
- **Sequential batch queue:** Runs jobs strictly one at a time to prevent memory spikes, writes atomically via temporary files so cancelled or failed jobs never leave corrupt outputs, tracks live monotonic progress and elapsed time, offers per-job expandable logs, individual/full queue cancellation, custom output folders, collision-safe naming (`<name>.<quant>.gguf` with `-1`, `-2` suffixing or optional overwrite), and **Reveal in Finder**.
- **Pickle → SafeTensors batch mode:** Switch to **Pickle → SafeTensors** at the top of the Convert tab to drag-and-drop or pick `.ckpt`, `.pt`, `.pth`, and `.bin` archives (checkpoints, LoRAs, upscalers, or negative embeddings) and extract their raw tensors into safe `.safetensors` files with **zero Python execution**. Choose **Preserve original** (lossless, recommended), **FP16**, or **FP32** precision. Original files are never deleted, and outputs are never auto-registered into **MODELS**.

### 2. Static Pickle Safety Screening
- **Non-executing archive scanner:** Inspects `.ckpt`, `.pt`, `.pth`, and `.bin` archives (both modern zip-backed and legacy PyTorch pickle formats) without executing embedded code, classifying each file as **clean**, **unusual**, **unreadable**, or **dangerous** (while marking `.safetensors` and `.gguf` as non-executing).
- **Explicit trust gate:** Displays flagged imports directly on the card and blocks conversion, merging, or rendering of dangerous or unreadable pickle files unless you explicitly tick the confirmation checkbox (re-verified by the backend before execution).

### 3. Merge — Model Merging & LoRA Tooling
- **Add difference (Delta merge):** Transfers UNet weight differences from a donor `.safetensors` model onto a target checkpoint relative to a base checkpoint (supporting both diffusers and LDM UNet layouts), automatically folds guidance embeddings when present, exports FP16 or source precision, and supports multi-value **strength × guidance** sweeps (up to 12 combinations per run).
- **Merge LoRAs:** Bakes 1–16 `.safetensors` LoRA adapters (kohya, diffusers, PEFT, and full/bias delta keys) into a target checkpoint at individual per-LoRA scales across UNet and text-encoder layers, with family-matched registered LoRAs ready to pick.
- **Extract LoRA:** Factors `(tuned − original)` across multiple CPU cores into a deterministic kohya `.safetensors` LoRA with configurable linear and convolutional ranks, outlier clamping, optional bias/norm preservation, optional text-encoder inclusion, and energy-retention diagnostics.
- **Automatic `.ckpt` normalization & diagnostics:** Normalizes legacy `.ckpt` merge inputs once into a user-clearable FP16 `.safetensors` cache (behind the same safety gate), writes outputs atomically with mid-run cancellation, and provides expandable per-result diagnostic reports and Finder reveal.

### 4. Test & compare — Side-by-Side GPU Visual Comparison
- **Unified candidate selector:** Compare loaded original checkpoints, merged checkpoints, completed GGUF conversions, registered `MODELS`, and ad-hoc `.gguf`/`.safetensors`/`.ckpt` files side by side under identical parameters.
- **Full render controls & presets:** Configure prompt, negative prompt, steps (`1–150`), CFG (`1–30`), fixed or random seed, `12` samplers, `7` noise schedulers, width/height (`256–1536`, multiples of `8`), and prediction type (`auto`, `eps`, `v`). Includes one-click presets for baseline and few-step sampling (LCM, AYS, DPM++ 2M Karras, iPNDM), smart family defaults, and LCM CFG warnings.
- **Family-matched Negative Embeddings + A/B baseline:** Toggle registered Textual Inversion negative embeddings matching the selected checkpoint's parent model with per-embedding attention weights (`0.1–2.0`), injected cleanly at render time without cluttering your `Negative prompt` text box. Enable **Include baseline (no negative embeddings)** for instant side-by-side before/after comparison cards.
- **Mid-batch stop:** Cancel an in-progress comparison grid at any time; completed cards remain visible with seed, render duration, dimensions, and GPU acceleration badge.

### 5. LoRA Test & Compare — Runtime LoRA & LyCORIS Testing
- **Three comparison modes:**
  - **Stacked:** Apply all checked adapters together on each selected checkpoint.
  - **Individual A/B:** Render each checked adapter separately side by side.
  - **Weight sweep:** Sweep a single adapter across up to 12 custom weights (`-4` to `4`).
  - Optional un-LoRA'd baseline card per checkpoint.
- **Multi-format adapter inspection & runtime execution:** Inspects `.safetensors`, `.gguf`, `.ckpt`, and `.pt` adapters without executing code — classifying **LoRA**, **LoCon**, **LyCORIS LoHa**, **LyCORIS LoKr**, **Diff**, and **LyCORIS (mixed)** along with family, rank, module count, DoRA advisories, and pickle safety status. Runs directly on GGUF and FP16 checkpoints at render time (`auto`, `immediately`, or `at_runtime`) without altering files on disk.
- **Strict family filtering & extracted LoRA shortcut:** Automatically filters registered LoRAs (and negative embeddings) to the selected checkpoint(s)' parent model family, warns if mixed checkpoint families are selected, and offers **Add last extracted** for immediate testing after a Merge extraction.

### 6. Upscale — GPU Batch Image Upscaling
- **Bring your own upscaler:** Load local Real-ESRGAN / RRDBNet, ESRGAN, or MoSR models (`.safetensors`, `.pth`, `.ckpt`, `.pt`, `.gguf`) directly or from **MODELS** — displays architecture, inferred scale factor (`1×`, `2×`, `4×`), RRDB block count, precision, tensor count, and pickle safety status.
- **Flexible intake:** Upscale single images, multi-selected images, drag-and-drop batches, or entire folders (with optional **Include subfolders** recursive scan, up to 5,000 images) across `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, and `.tga`, with projected output resolution previews.
- **Tiled Metal batch execution:** Configure tile size (`32–1024` with quick presets), pass count (`1×` or `2×`), output format (`PNG`, `Same as input`, `JPEG`, or `WebP`), filename suffix, output folder, and overwrite toggle. Tracks live per-image and per-tile progress, supports mid-batch stop, promotes outputs atomically, and shows before/after dimensions, elapsed time, and Finder reveal.

### 7. Prompt Playground — ZeroPrompt & ZeroENH (427 Built-In Profiles)
- **Deterministic O(1) prompt explorer (ZeroPrompt):** Reproducibly compute prompts directly from `(profile, seed, prompt_index)` coordinates with **214 built-in profiles**, prefix/suffix wrapping, steppers, editable output, clipboard copy, and an expandable template/pool breakdown.
- **Deterministic prompt enhancer (ZeroENH):** Enhance ZeroPrompt outputs (via auto-chain) or any hand-typed prompt with **213 built-in profiles** (`427` total, supporting `extends` inheritance) across four intensities (`minimal`, `light`, `moderate`, `full`), multi-category keyword/regex classification, anti-pair conflict avoidance, LoRA/trigger preservation, semantic deduplication, configurable word limits, one-click **Revert**, and an expandable enhancement audit.
- **Search, mix, edit & share:** Live search across all profiles, one-click **Match paired ENH** or opt-in **Link paired ENH** (off by default to encourage creative mixing), opt-in **Show profile negative additions** disclosure (hidden by default with Copy/Append), lossless inline V2 JSON editing, external `.json` import, delete/restore built-ins, and Finder reveal for profile folders.
- **Batch preview & Quick Render:** Preview pages of `5`, `10`, `20`, or `50` prompts with independent `fixed` / `increment` / `random` stepping for both ZeroPrompt index and ZeroENH seed, send any prompt straight to **Test & compare** or **LoRA Test & Compare**, or **Quick Render** single prompts or `2–12` prompt batches directly on GPU with family-matched negative embeddings.
- **Cross-tab profile lock:** Lock active ZeroPrompt and ZeroENH configurations in Prompt Playground to unlock a compact bar (**Fill**, **Next (+1)**, **Reroll**, **Enhance**, non-compounding **Reroll ENH**, **Revert**) directly above the `Prompt` box in **Test & compare** and **LoRA Test & Compare**.

### 8. MODELS — Living Local Model Registry
- **Self-pruning startup scan:** Saves registered paths in a local JSON registry and verifies every entry at launch (and on-demand via **Rescan**). Moved, renamed, or deleted files are silently dropped without popups or errors.
- **Explicit operator registration:** Register **Checkpoints** (`.gguf`, `.safetensors`, `.ckpt`), **LoRAs / LyCORIS** (`.safetensors`, `.gguf`, `.ckpt`, `.pt`), **Negative Embeddings** (`.safetensors`, `.pt`, `.ckpt`, `.bin`, `.gguf`), and **Upscalers** (`.safetensors`, `.pth`, `.ckpt`, `.pt`, `.gguf`). Conversion and merge outputs are **never** auto-registered — you stay in full control of what enters your catalog.
- **Mandatory parent-model tagging with non-forcing hints:** Checkpoints, LoRAs, and Negative Embeddings require an explicit parent model family (curated presets including `SD 1.5`, `SD 2.1`, `SD 2.1 768-v`, `SDXL`, `Pony`, `Illustrious`, `Flux`, `SD 3.5`, previously saved custom names, or custom text). Files are probed non-destructively — including CLIP hidden dimensions (`768` / `1024` / `1280`) and token counts on `.safetensors` embeddings — to show an informational hint badge without auto-filling the tag.
- **Inline Pickle → `.safetensors` upgrade:** Convert `.pt`, `.ckpt`, `.pth`, or `.bin` files to safe `.safetensors` right inside the registration preview (which automatically re-probes the new file before you click Register) or on any registered card (with an explicit **Use .safetensors in this entry** button that preserves your label, parent model, and notes while keeping the original file on disk).
- **Strict family-matched filtering across tabs:** Registered Checkpoints and Upscalers appear across every relevant tab; registered LoRAs and Negative Embeddings only appear when matching the active checkpoint(s)' exact parent model, automatically hiding with a clear warning if mixed checkpoint families are selected.

---

## Supported Formats & Bounds

| Area | Supported Formats / Bounds |
| --- | --- |
| **GGUF Quantization Inputs** | Single-file LDM-style `.ckpt`, `.safetensors` checkpoints |
| **GGUF Quantization Outputs** | `Q8_0`, `Q5_1`, `Q5_0`, `Q4_1`, `Q4_0` (`.gguf`) |
| **Pickle → SafeTensors Inputs** | `.ckpt`, `.pt`, `.pth`, `.bin` (`Preserve original`, `FP16`, `FP32` → `.safetensors`) |
| **Merge Inputs & Outputs** | Checkpoints (`.ckpt`, `.safetensors`); UNet donors & baked LoRAs (`.safetensors`); outputs FP16/source `.safetensors` checkpoints or kohya FP16 `.safetensors` LoRAs |
| **Render Checkpoints** | `.gguf`, `.safetensors`, `.ckpt` |
| **Runtime LoRA / LyCORIS** | `.safetensors`, `.gguf`, `.ckpt`, `.pt` (`LoRA`, `LoCon`, `LoHa`, `LoKr`, `Diff`; up to 16 active; weights `-4` to `4`; up to 12 sweep steps) |
| **Negative Embeddings** | `.safetensors`, `.pt`, `.ckpt`, `.bin`, `.gguf` on SD 1.x (`768`-dim), SD 2.x / 2.1 768-v (`1024`-dim), SDXL (`768 + 1280`-dim); up to 16 active; weights `0.1` to `2.0` |
| **Render Samplers** | `euler_a`, `euler`, `heun`, `dpm2`, `dpm++2s_a`, `dpm++2m`, `dpm++2mv2`, `ipndm`, `ipndm_v`, `lcm`, `tcd`, `ddim_trailing` |
| **Render Schedulers** | `default`, `discrete`, `karras`, `exponential`, `ays`, `gits`, `lcm` |
| **Render Bounds** | Steps `1–150`, CFG `1–30`, Width/Height `256–1536` (multiples of `8`), Seed integer (`-1` = random) |
| **Upscalers & Images** | Models: `.safetensors`, `.pth`, `.ckpt`, `.pt`, `.gguf` (Real-ESRGAN / ESRGAN / MoSR); Inputs: `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.tga` (up to 5,000 per folder); Tiles `32–1024`, `1–2` passes; Output cap `16,384` px/axis & `64` MP |
| **ZeroPrompt & ZeroENH** | 214 built-in ZeroPrompt + 213 built-in ZeroENH V2 JSON profiles + unlimited user `.json` imports; 32-bit seeds; batch preview up to `100`; Quick Render batch `2–12` |

---

## Privacy & Local Storage

- **No network calls, no accounts, no telemetry.** Everything runs locally on your Mac.
- **No external models or upscalers are downloaded or bundled.** You bring your own local model files.
- **Local app data:** Editable ZeroPrompt and ZeroENH V2 JSON profiles and your living `MODELS` registry (`models/registry.json`) are stored locally in your macOS Application Support directory (accessible via the **Folder** buttons in-app). Temporary render images and adapter staging links are cleaned up automatically, and the `.ckpt` merge normalization cache can be cleared in one click.

---

## Current Scope & Limitations

The following are intentionally outside the current release:
- Built-in model downloading
- Diffusers directory-layout checkpoint conversion
- SDXL model merging/tuning
- Static LyCORIS (`LoHa`/`LoKr`/`LoCon`) baking in the Merge tab *(runtime LoRA Test & Compare supports them)*
- DoRA magnitude rescaling
- Positive Textual Inversion trigger pickers
- Standalone VAE or ControlNet overrides
- Saving/exporting comparison render PNGs directly from the compare grid
- Block-weighted or DARE/TIES merging
- Windows/Linux installers and automatic in-app updates

---

## Glossary

- **Checkpoint:** A single-file Stable Diffusion model (`.ckpt`, `.safetensors`, or `.gguf`) containing neural network weights.
- **GGUF:** A compact binary container format supporting block-based weight quantization (`Q8_0` down to `Q4_0`) to shrink model size and memory usage.
- **Pickle scan:** Non-executing static inspection of Python pickle streams inside `.ckpt`/`.pt`/`.pth`/`.bin` archives to flag potentially hazardous imports before loading or converting.
- **LoRA / LyCORIS:** Compact adapter files (`LoRA`, `LoCon`, `LoHa`, `LoKr`, `Diff`) storing low-rank or structured weight deltas applied at render time, baked into a checkpoint, or extracted from two checkpoints.
- **Negative Embedding (Textual Inversion):** Learned CLIP token vectors matched to a model's text-encoder dimension (`768` for SD 1.x, `1024` for SD 2.x / 2.1 768-v, `768 + 1280` for SDXL) injected into the negative prompt to steer generation away from unwanted artifacts.
- **Prediction type (`eps` / `v`):** The noise-prediction parameterization used during inference (`eps` for SD 1.x and SD 2.x 512-base; `v` for SD 2.x 768-v). Does not affect GGUF conversion.
- **ZeroPrompt / ZeroENH:** Position-is-seed O(1) deterministic procedural prompt generation and enhancement using editable V2 JSON profile libraries — instant, reproducible, and completely LLM-free.
