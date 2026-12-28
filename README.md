# onca-engine

**Run the native macOS Roblox client directly on Linux — Mach-O execution + Metal-to-Vulkan translation with no Wine, no Waydroid/Android container, and no VM overhead.**

**`onca-engine`** is the custom Vulkan graphics and low-latency fork of [QuadraHQ/rosemary-fork](https://github.com/QuadraHQ/rosemary-fork) and upstream [microlift/rosemary](https://github.com/microlift/rosemary), built to power the [Onca](https://github.com/SilverJagHQ/onca) Linux Roblox launcher (`main` / `rtx-ultra`).

All upstream macOS compatibility layer, Mach-O loader, AppKit, and Metal-to-Vulkan code remains licensed under **GPL-3.0** ([LICENSE](LICENSE)).

---

## Vulkan Pipeline Additions (`crates/metal` & `crates/appkit`)

- **Texture Filtering (`crates/metal/src/resource/sampler.rs`):** Configurable up to **16× Anisotropic Filtering**, dynamic negative **Mipmap LOD Bias** (scaling automatically with active supersampling), and trilinear mip upgrade, guarded cleanly to avoid shadow maps, depth compares, and 2D UI samplers.
- **3D Scene Post-Processing (`crates/metal/src/scene_post.rs`, `crates/metal/src/shaders/`):**
  - Hooks render pass completion strictly before 2D CoreGui/HUD passes using depth-active draw tracking (`encoder/bind.rs`), temporal hysteresis, and a zero-stall 32-byte GPU depth-distribution guard (`scene_depth_prefilter.comp`).
  - **Visibility-Bitmask GTAO (`scene_gtao.comp`):** `16×8` shared-memory depth tile, smooth 4th-order edge-weighted normal reconstruction, adaptive full/half depth sampling, and polynomial `fast_acos()`.
  - **Fused Denoise & AgX (`scene_combine_agx.comp`):** `20×12` LDS 5×5 bilateral denoise, Jimenez multi-bounce AO with emissive protection, and dual HDR/LDR calibrated **AgX** / **AgX Punchy** with ratio-preserving LDR expansion, pre-inset C¹ highlight shoulder, and GPU temporal glare hue-anchoring.
- **Supersampling, Downsample, Sharpening & Overlay (`crates/metal/src/swapchain/postprocess.rs`, `ui_overlay.rs`, `crates/metal/src/swapchain/shaders/`):**
  - `1.00×`–`2.00×` internal supersampling via AppKit backing scale (`crates/appkit/src/rtx_bridge.rs`) with accurate pointer coordinate mapping.
  - Linear-light separable anti-ringing **Lanczos-2** downsample into FP16 (`post_resolve.comp`), optional **FXAA 3.11** at native `1.00×`, and luma-preserving **AMD FidelityFX RCAS** (`post_rcas.comp`) with `18×10` LDS tiling, 2D UI/text step-edge protection, and triangular IGN dithering.
  - Frosted-glass **`Insert`** tuning overlay (`post_overlay.comp`, `ui_overlay.rs`) with lock-free bypass when closed, real-time frametime/FPS telemetry, and live Before/After split-screen compare.
  - Crisp edge-to-edge 90° window presentation by default (`swapchain/corners.rs`, `swapchain/mod.rs`), unlocking direct Wayland presentation with opt-in `window_corners`.
- **Low Latency & Sync (`crates/metal/src/rtx.rs`, `gpu/submit.rs`, `present.rs`):** Full **`VK_NV_low_latency2`** (NVIDIA Reflex) markers and sleep pacing with automatic fallback frame pacing on AMD/Intel GPUs and live present-mode overrides (`Auto`, `Mailbox`, `Immediate`, `FIFO`).

---

## Configuration

Settings load from `~/.config/onca/rtx_ultra.toml` (shared with the Onca launcher and `Insert` overlay) and can be overridden via environment variables:

| Variable | Example | Purpose |
| :--- | :--- | :--- |
| `ROSEMARY_RTX_SCALE` | `1.5` | Internal supersampling scale (`1.0`–`2.0`) |
| `ROSEMARY_RTX_RCAS` | `0.35` | RCAS sharpening strength (`0.0`–`1.0`, or `off`) |
| `ROSEMARY_RTX_AA` | `0` / `1` | FXAA 3.11 at native `1.0x` scale |
| `ROSEMARY_RTX_AF` | `16` | Anisotropic filtering (`0`–`16`) |
| `ROSEMARY_RTX_LOD_BIAS` | `-0.75` | Negative mipmap LOD bias |
| `ROSEMARY_RTX_GTAO` | `1` | Enable 3D-only VBAO |
| `ROSEMARY_RTX_TONEMAP` | `agx_punchy` | `off`, `agx`, or `agx_punchy` |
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
