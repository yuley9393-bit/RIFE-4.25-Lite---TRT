# RIFE 4.25 Lite — Anime 2x Interpolation (VapourSynth + TensorRT)

Real-time **2x (`24 → 48 fps`)** anime frame interpolation powered by **RIFE 4.25 Lite (`ModelID = 4251`)** on **mpv + VapourSynth + TensorRT**, tuned for **0 dropped frames** on laptop GPUs (verified on **MSI GF76 11UE**: i7-11800H 8P/16T + 75W 6 GB RTX 3060 Laptop with `vo=gpu-next`, `hwdec=no`, and `Anime4K`).

---

## Features

- **Zero-GIL `akarin` Pipeline:** All cadence detection, timestep selection, and frame muxing run natively via `akarin.PropExpr` + `akarin.Select`—zero Python `FrameEval` callbacks.
- **Dual-Lane Inference (`1080p` + `896p`):**
  - **`1s` / Fast Action (`Main`):** Native `1080p` (`1920×1080` → `1920×1088` mod64, `Spline36`).
  - **`2s` / `3s` / `4s` Holds & Pans (`Static`):** Arbitrary-timestep `vsmlrt.RIFEMerge(_implementation=2)` at `896p` (`1600×896`, `CatmullRom` + `0.08` clamped 5-tap luma recovery), while true `>=4s` holds are skipped (`SkipStaticRife = True`).
- **Fused 1-Pass `StaticLock`:**
  - Single-pass 9-tap `akarin.Expr` luma lock (`StaticLockMode = "both"`) restores full `1080p` sharpness on stationary ink lines and text across both `1s` and `896p` `2s`/`3s` frames, eliminating `4.25 Lite` ink shimmer.
- **128×72 Dual-Metric Cadence Detector (`BMax` + `RMax` + `PanCov` + `SCDetect`):**
  - Combines box-blurred `BMax` with unblurred `RMax` (`CloseupRawThresh`, `ActiveStaticThresh = 0.0048`) to catch subtle eye, lip, and hand motion without reacting to encode noise.
  - Combines `misc.SCDetect` with bidirectional motion inertia (`PanInertiaThresh`) so whip-pans are not mistaken for scene cuts.
- **Tsuke-Pan Mixed-Cadence Engine (`TsukePanCadence`):**
  - Detects uneven `2+1+3` / `1+2` anime pans and applies constant-velocity interpolation (`TsukeDensity = "balanced"` → `S(4)` `[0.2, 0.4, 0.6, 0.8]` with `TsukeParallax`).
- **Fused Timestep `LimbRestrain` (`0.85`):**
  - Smoothly scales `t` back toward `0` on high-displacement limbs (automatically bypassed on full-frame pans via `RestrainPanCoverage`), preventing double-exposure ghosting without `Merge` patch dissolves.
- **75W GPU Budget Governor (`Budget3sGuard` / `Budget2sGuard`):**
  - Protects frame pacing against exceeding `GpuBudgetMPs * BudgetHeadroom` (`68.6 MP/s`) and includes automatic `vsmlrt.inference` / `RIFE 4.26` (`FallbackModelID = 426`) fallback.

---

## Requirements

- **Player:** `mpv` (`vo=gpu-next`, `gpu-api=d3d11`, **`hwdec=no`** software decode to avoid `qsv-copy` video bugs, optional `Anime4K` shaders)
- **VapourSynth:** R73+ (API R4+), Python 64-bit
- **VapourSynth Plugins:**
  - `akarin` *(required)*
  - `vstrt` / `vsmlrt` (`BackendV2.TRT` with CUDA Graph support) *(required)*
  - `misc` (`misc.SCDetect` — optional, falls back to built-in `akarin` cut guard)
- **Model (`vs-plugins/models/`):**
  - `rife_v2/rife_v4.25_lite.onnx` (`ModelID = 4251`, FP16)
  - `rife_v2/rife_v4.26.onnx` *(optional automatic fallback)*

---

## Modes & Configuration

### `StaticProfile`
- **`"smooth"` *(default)*:** `2s = full` (`F(3)`: `[0, 0.25, 0.5, 0.75]`), `3s = full` (`F(5)`: `[0, 1/6, 2/6, 0.5, 4/6, 5/6]` on plain pans).
- **`"balanced"`:** `2s = full`, `3s = balanced` (`R(4)` steady on static `3s`, `S(4)` on tsuke-pans, `F(5)` on `Pan3` when `Adaptive3s = True`).
- **`"subtle"`:** `2s = balanced`, `3s = half` (lowest GPU load).
- **`"custom"`:** Manual `Smooth2sMode` and `Repair3sMode` (`"full"`, `"balanced"`, `"half"`, `"off"`).

### Key Toggles
- **`TsukeDensity`:** `"balanced"` *(verified 0-drop sweet spot: `S(4)` on `2+1+3` bursts, `F(5)` kept on plain `Pan3` pans)* or `"smooth"` (`F(5)` on tsuke runs).
- **`StaticLockMode`:** `"both"` *(locks stationary `1080p` ink on `1s` + `896p` `2s`/`3s`)*, `"main"` (`1s` only), or `"off"`.
- **`LimbRestrain`:** `0.85` *(anti-morphing limb restraint)* or `1.0` *(off)*.
- **`MainLaneImpl`:** `"merge"` (`RIFEMerge(t=0.5)`) or `"rife"` (`RIFE(multi=2)`).

---

## Verified 0-Drop Baseline (GF76 11UE — RTX 3060 75W / i7-11800H)

| Setting | Value | Purpose |
| :--- | :--- | :--- |
| `ModelID` / `FallbackModelID` | `4251` / `426` | Native FP16 RIFE 4.25 Lite (~20% faster than 4.26) |
| `RifeMaxH` / `StaticRifeMaxH` | `1080` / `896` | Native `1080p` `1s` + `1600×896` `2s`/`3s` (`57.3 MP/s` `F(5)`) |
| `StaticProfile` / `Adaptive3s` | `"smooth"` / `False` | Uncapped `F(5)` on plain `3s` pans + `F(3)` on `2s` |
| `TsukeDensity` | `"balanced"` | Eliminates `2+1+3` burst drops via `S(4)` |
| `StaticLockMode` / `StaticEdgeSharpen` | `"both"` / `0.08` | Restores native `1080p` stationary ink across both lanes |
| `LimbRestrain` / `ActiveStaticThresh` | `0.85` / `0.0048` | Prevents limb morphing while catching subtle closeups |
| `GpuBudgetMPs` × `BudgetHeadroom` | `70.0 × 0.98` | `68.6 MP/s` ceiling (`F(5)` fits at `896p`) |
| `VSThreads` / `VSCacheMB` | `10` / `1536` | Matches `concurrent-frames=10` alongside `hwdec=no` decode |
| `NumStreams` / `CudaGraph` | `1` / `True` | Prevents 75W TDP thrashing and cuts kernel launch overhead |
| `WorkspaceMB` / `MaxAuxStreams` | `256` / `0` | Keeps dual TRT engines + `Anime4K` inside 6 GB VRAM |

---

## Setup (`mpv`)

1. Place `RIFE-v4.25-lite-7ch-NeoRTX.vpy` in `portable_config/vs/NeoRTX/` and ensure `vs-plugins/models/rife_v2/rife_v4.25_lite.onnx` exists.
2. Pair with `hwdec=no` and `mpv` filter buffering matching `VSThreads = 10`:
   ```text
   hwdec=no
   vf=vapoursynth="~~/vs/NeoRTX/RIFE-v4.25-lite-7ch-NeoRTX.vpy":buffered-frames=12:concurrent-frames=10
