# onca-engine

**Run the native macOS Roblox client directly on Linux — Mach-O execution + Metal-to-Vulkan translation with no Wine, no Waydroid/Android container, and no VM overhead.**

**`onca-engine`** is the custom Vulkan graphics, spatial upscaling, and low-latency fork of [QuadraHQ/rosemary-fork](https://github.com/QuadraHQ/rosemary-fork) and upstream [microlift/rosemary](https://github.com/microlift/rosemary), built to power the [Onca](https://github.com/SilverJagHQ/onca) Linux Roblox launcher (`main` / `rtx-ultra`).

All upstream macOS compatibility layer, Mach-O loader, AppKit, and Metal-to-Vulkan code remains licensed under **GPL-3.0** ([LICENSE](LICENSE)).

---

## Vulkan Pipeline Additions (`crates/metal` & `crates/appkit`)

- **Spatial Upscaling (`0.50×`–`0.99×`), Supersampling (`1.01×`–`2.00×`) & Native AA (`1.00×`) (`crates/metal/src/swapchain/postprocess.rs`, `swapchain/shaders/post_resolve.comp`, `post_rcas.comp`):**
  - Unified single-pass linear-light resolve into FP16 feeding directly into luma-preserving **AMD FidelityFX RCAS** (with `18×10` LDS tiling, 2D UI step-edge guard, triangular IGN dithering, and optional **Film Grain & Deband**) with zero extra full-screen passes.
  - **Upscalers:** 12-tap **AMD FidelityFX FSR 1 (EASU)** in linear light, fast 5-texture-op (`4× textureGather` + `1× bilinear`) **Qualcomm SGSR 1**, and 16-tap anti-ringing **Catmull-Rom** cubic.
  - **Supersampling Downsamplers:** Separable anti-ringing **Lanczos-2** and zero-trig **Mitchell-Netravali** (`B=1/3, C=1/3`).
  - **Native `1.00×` Spatial AA:** Upgraded **FXAA 3.11** with high-contrast 1px text/glyph preservation guard.
  - **Dynamic Resolution Scaling (DRS):** Rolling frametime telemetry (`rtx.rs`) with asymmetric cooldowns (`1.5s` down / `3.0s` up) and deadband hysteresis (`>1.08×` / `<0.85×` target frametime).
  - Per-slot descriptor-view caching in `PostProcessor` eliminates redundant `vkUpdateDescriptorSets` calls on steady-state frames.
- **Texture Filtering (`crates/metal/src/resource/sampler.rs`):** Configurable up to **16× Anisotropic Filtering**, dynamic negative **Mipmap LOD Bias** (deepening during SSAA and safely clamping during upscaling to prevent shimmer), trilinear mip upgrade, and per-sampler effective-parameter key caching to skip redundant `vkCreateSampler` calls.
- **3D Scene Post-Processing (`crates/metal/src/scene_post.rs`, `crates/metal/src/shaders/`):**
  - Hooks render pass completion strictly before 2D CoreGui/HUD passes (down to `0.50×` render scale) using depth-active draw tracking (`encoder/bind.rs`), temporal hysteresis, and a zero-stall 32-byte GPU depth-distribution guard (`scene_depth_prefilter.comp`).
  - **Zero-Write `STATS_ONLY` Depth Probing:** When VBAO is disabled (AgX / Vibrance only), `scene_depth_prefilter.comp` skips full/half R32F depth allocations and writes completely, cutting depth reads by 32×.
  - **Visibility-Bitmask GTAO (`scene_gtao.comp`):** `16×8` shared-memory depth tile, smooth 4th-order edge-weighted normal reconstruction, adaptive full/half depth sampling, and polynomial `fast_acos()`.
  - **Fused Denoise, AgX & 3D Vibrance (`scene_combine_agx.comp`):** `20×12` LDS 5×5 bilateral denoise, Jimenez multi-bounce AO with emissive protection, dual HDR/LDR calibrated **AgX** / **AgX Punchy** with glare hue-anchoring, and skin-tone / highlight-safe 3D **Vibrance** (zero-cost bypass at `0.0`).
- **3-Tab Frosted-Glass `Insert` Overlay (`crates/metal/src/swapchain/ui_overlay.rs`, `post_overlay.comp`):** Lock-free bypass when closed, 8 one-click presets, full `0.50×–2.00×` scale + 8 quick ticks, upscaler/downsampler/DRS/vibrance/grain controls, live mode badges, real-time frametime graph, and interactive Before/After split-screen compare.
- **Low Latency & Queue Submission (`crates/metal/src/rtx.rs`, `gpu/submit.rs`, `present.rs`):** Full **`VK_NV_low_latency2`** (NVIDIA Reflex) markers and sleep pacing, dynamic-cap-safe fallback frame pacing, stack-allocated command/wait arrays on the queue-submit hot paths, and crisp edge-to-edge 90° window presentation (`window_corners` opt-in).

---

## Configuration

Settings load from `~/.config/onca/rtx_ultra.toml` (shared with the Onca launcher and `Insert` overlay) and can be overridden via environment variables:

| Variable | Example | Purpose |
| :--- | :--- | :--- |
| `ONCA_PRESET` | `fsr_quality` | Apply any of the 8 built-in presets (`cinema_ssaa`, `ultra_quality`, `balanced_visuals`, `competitive_low_latency`, `fsr_quality`, `sgsr_performance`, `handheld_60hz`, `ultra_performance`) |
| `ROSEMARY_RTX_SCALE` / `ONCA_RENDER_SCALE` | `0.67` | Internal render scale (`0.50`–`2.00`) |
| `ROSEMARY_RTX_UPSCALER` / `ONCA_UPSCALER` | `fsr1` | Spatial upscaler below `1.00×`: `fsr1`, `sgsr1`, `catmull_rom` |
| `ROSEMARY_RTX_DOWNSAMPLER` / `ONCA_DOWNSAMPLER` | `lanczos2` | Downsampler above `1.00×`: `lanczos2`, `mitchell` |
| `ROSEMARY_RTX_AUTO_SCALE` / `ONCA_AUTO_SCALE` | `1` | Enable Dynamic Resolution Scaling (DRS) |
| `ROSEMARY_RTX_DRS_FPS` / `ONCA_DRS_FPS` | `120` | DRS target frame rate (`30`–`360`) |
| `ROSEMARY_RTX_RCAS` | `0.35` | RCAS sharpening strength (`0.0`–`1.0`, or `off`) |
| `ROSEMARY_RTX_AA` | `0` / `1` | Text-safe FXAA 3.11 at native `1.00×` scale |
| `ROSEMARY_RTX_AF` | `16` | Anisotropic filtering (`0`–`16`) |
| `ROSEMARY_RTX_LOD_BIAS` | `-0.75` | Negative mipmap LOD bias (clamped when upscaling) |
| `ROSEMARY_RTX_GTAO` | `1` | Enable 3D-only VBAO |
| `ROSEMARY_RTX_TONEMAP` | `agx_punchy` | `off`, `agx`, or `agx_punchy` |
| `ROSEMARY_RTX_VIBRANCE` / `ONCA_VIBRANCE` | `0.20` | Skin-safe 3D vibrance (`-0.50`–`1.00`) |
| `ROSEMARY_RTX_DEBAND_GRAIN` / `ONCA_DEBAND_GRAIN` | `0.15` | Gradient-aware deband + fine film grain (`0.0`–`1.0`) |
| `ROSEMARY_RTX_REFLEX` | `boost` | `off`, `on`, or `boost` (`VK_NV_low_latency2`) |
| `ROSEMARY_RTX_FPS_LIMIT` | `165` | Frame cap (`0` = uncapped) |
| `ROSEMARY_RTX_PRESENT_MODE` | `mailbox` | `auto`, `mailbox`, `immediate`, `fifo` |
| `ROSEMARY_RTX_WINDOW_CORNERS` | `0` | Opt-in rounded macOS corner mask (default `0`) |
| `ONCA_TRACE_PASSES` | `1` | Log 3D render-pass classifier decisions |

---

## Building

Requires **Rust 1.99+** (2024 edition), **SDL 3.4+**, `pkg-config`, `libcurl`, `zlib`, and Vulkan loader/headers.

```sh
cargo build --release --locked --package rosemary --bin rosemary
```

The compiled binary is written to `target/release/rosemary`.

### Recompiling Shaders (optional)

Pre-compiled, `spirv-val`-verified `.spv` binaries are checked into the repository. If you modify any `.comp` shader, recompile with `glslc -O` and validate with `spirv-val`:

```sh
cd crates/metal/src/shaders
glslc -O -fshader-stage=compute scene_depth_prefilter.comp -o scene_depth_prefilter.spv
glslc -O -fshader-stage=compute -DDEPTH_MS scene_depth_prefilter.comp -o scene_depth_prefilter_ms.spv
glslc -O -fshader-stage=compute scene_gtao.comp -o scene_gtao.spv
glslc -O -fshader-stage=compute scene_combine_agx.comp -o scene_combine_rgba8.spv
glslc -O -fshader-stage=compute -DOUT_FP16 scene_combine_agx.comp -o scene_combine_fp16.spv

cd ../swapchain/shaders
glslc -O -fshader-stage=compute post_resolve.comp -o post_resolve.spv
glslc -O -fshader-stage=compute post_rcas.comp -o post_rcas.spv
glslc -O -fshader-stage=compute post_overlay.comp -o post_overlay.spv

spirv-val ../shaders/*.spv *.spv
```

---

## License & Attribution

Licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see [LICENSE](LICENSE).  
Upstream runtime by [microlift/rosemary](https://github.com/microlift/rosemary) and [QuadraHQ/rosemary-fork](https://github.com/QuadraHQ/rosemary-fork).
