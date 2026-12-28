use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use ash::vk;
use vk::Handle;

use crate::encoder::CommandBuffer;
use crate::gpu::{self, Fill, Gpu, GpuBuffer, GpuImage, ImageDescription};
use crate::rtx::ToneMapMode;

const GROUP_X: u32 = 16;
const GROUP_Y: u32 = 8;

const DEPTH_PREFILTER_SPV: &[u8] = include_bytes!("shaders/scene_depth_prefilter.spv");
const DEPTH_PREFILTER_MS_SPV: &[u8] = include_bytes!("shaders/scene_depth_prefilter_ms.spv");
const GTAO_SPV: &[u8] = include_bytes!("shaders/scene_gtao.spv");
const COMBINE_RGBA8_SPV: &[u8] = include_bytes!("shaders/scene_combine_rgba8.spv");
const COMBINE_FP16_SPV: &[u8] = include_bytes!("shaders/scene_combine_fp16.spv");

const FLAG_DEPTH_REVERSE_Z: u32 = 1;
const FLAG_DEPTH_STATS_ONLY: u32 = 2;
const FLAG_GTAO_SPLIT: u32 = 1;

const FLAG_COMBINE_AO: u32 = 1;
const FLAG_COMBINE_AGX: u32 = 2;
const FLAG_COMBINE_PUNCHY: u32 = 4;
const FLAG_COMBINE_SRC_SRGB_HW: u32 = 8;
const FLAG_COMBINE_SRC_HDR: u32 = 16;
const FLAG_COMBINE_DST_SRGB: u32 = 32;
const FLAG_COMBINE_SWAP_RB: u32 = 64;
const FLAG_COMBINE_SPLIT: u32 = 128;
const FLAG_COMBINE_STEADY_3D: u32 = 256;
const FLAG_COMBINE_VIBRANCE: u32 = 512;

const MIN_3D_SCENE_DRAWS: u32 = 8;
const MIN_3D_DEPTH_DRAWS: u32 = 4;
const HYSTERESIS_ENTER_FRAMES: u32 = 4;
const HYSTERESIS_STEADY_FRAMES: u32 = 16;
const SCENE_STATS_BYTES: u64 = 32;

// Roblox default camera vertical FOV is 70 degrees (tan(35 deg) = 0.7002075).
const ROBLOX_TAN_HALF_FOV_Y: f32 = 0.700_207_5;
const DEFAULT_NEAR_PLANE: f32 = 0.5;
const DEFAULT_FAR_PLANE: f32 = 10_000.0;

#[repr(C)]
#[derive(Clone, Copy)]
struct DepthPrefilterPush {
    size: [u32; 2],
    near_plane: f32,
    far_plane: f32,
    flags: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GtaoPush {
    size: [u32; 2],
    inv_size: [f32; 2],
    tan_half_fov: [f32; 2],
    radius: f32,
    intensity: f32,
    split_x: f32,
    flags: u32,
    frame_index: u32,
    pad0: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CombinePush {
    size: [u32; 2],
    ao_intensity: f32,
    exposure: f32,
    contrast: f32,
    split_x: f32,
    flags: u32,
    frame_index: u32,
    vibrance: f32,
    pad0: f32,
    pad1: f32,
    pad2: f32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ScenePassInfo {
    pub color_image: vk::Image,
    pub color_view: vk::ImageView,
    pub color_format: vk::Format,
    pub color_level: u32,
    pub color_slice: u32,
    pub color_sampled: bool,
    pub color_count: usize,
    pub depth_image: vk::Image,
    pub depth_view: vk::ImageView,
    pub depth_format: vk::Format,
    pub depth_samples: vk::SampleCountFlags,
    pub depth_sampled: bool,
    pub depth_level: u32,
    pub depth_slice: u32,
    pub depth_clear: f32,
    pub depth_load_clear: bool,
    pub width: u32,
    pub height: u32,
    pub samples: vk::SampleCountFlags,
}

pub(crate) fn trace_passes_enabled() -> bool {
    #[static_init::dynamic]
    static ENABLED: bool = ["ROSEMARY_TRACE_PASSES", "ONCA_TRACE_PASSES"]
        .iter()
        .any(|var| std::env::var(var).is_ok_and(|v| !v.is_empty() && v != "0"));
    *ENABLED
}

fn trace_pass_decision(info: &ScenePassInfo, draw_count: u32, depth_draw_count: u32, status: &str) {
    if !trace_passes_enabled() {
        return;
    }
    static SEEN: Mutex<Option<HashSet<String>>> = Mutex::new(None);
    let line = format!(
        "onca 3d hook: {}x{} samples={:?} colors={}({:?}, lvl={} slc={}) depth={:?}(ms={:?}, clr={:.2}, load_clr={}) draws={}/depth={} -> {status}",
        info.width,
        info.height,
        info.samples,
        info.color_count,
        info.color_format,
        info.color_level,
        info.color_slice,
        info.depth_format,
        info.depth_samples,
        info.depth_clear,
        info.depth_load_clear,
        draw_count,
        depth_draw_count,
    );
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let set = seen.get_or_insert_with(HashSet::new);
    if set.insert(line.clone()) {
        gpu::trace(line);
    }
}

/// Decide whether a finished render pass is the primary 3D scene pass.
/// Rejects shadow maps, reflection probes, cubemaps, avatar thumbnails,
/// ViewportFrames, fullscreen quads, loading-screen transitions, and 2D
/// CoreGui/HUD passes (even when a depth buffer remains bound).
pub(crate) fn classify_scene_pass(
    info: &ScenePassInfo,
    draw_count: u32,
    depth_draw_count: u32,
    dst_extent: (u32, u32),
) -> Result<(), &'static str> {
    if draw_count < MIN_3D_SCENE_DRAWS {
        return Err("skip: low draw count for 3D scene");
    }
    if depth_draw_count < MIN_3D_DEPTH_DRAWS {
        return Err("skip: insufficient depth-active draws (2D HUD/UI pass)");
    }
    if info.color_count == 0 || info.color_count > 2 {
        return Err("skip: color attachment count outside 1..=2");
    }
    if info.color_image == vk::Image::null()
        || info.color_view == vk::ImageView::null()
        || info.depth_image == vk::Image::null()
        || info.depth_view == vk::ImageView::null()
    {
        return Err("skip: missing color or depth target");
    }
    if info.color_level != 0
        || info.color_slice != 0
        || info.depth_level != 0
        || info.depth_slice != 0
    {
        return Err("skip: non-zero mip level or array slice");
    }
    if !info.color_sampled {
        return Err("skip: color target lacks SAMPLED usage");
    }
    if !info.depth_sampled {
        return Err("skip: depth target lacks SAMPLED usage");
    }
    if gpu::is_integer(info.color_format) {
        return Err("skip: integer color format");
    }
    if info.width < 480 || info.height < 270 {
        return Err("skip: below minimum 3D viewport dimensions");
    }
    let (dst_w, dst_h) = dst_extent;
    if dst_w >= 320 && dst_h >= 200 {
        let dst_ar = dst_w as f32 / dst_h as f32;
        if info.width == info.height && dst_ar > 1.15 {
            return Err("skip: square probe on non-square display");
        }
        // Allow down to 0.50x spatial upscaling (45% floor) while rejecting
        // small ViewportFrames and avatar thumbnails.
        if info.width < (dst_w * 45) / 100 || info.height < (dst_h * 45) / 100 {
            return Err("skip: smaller than primary viewport");
        }
        let src_ar = info.width as f32 / info.height as f32;
        if (src_ar / dst_ar - 1.0).abs() > 0.18 {
            return Err("skip: aspect ratio differs from primary viewport");
        }
    } else if info.width == info.height {
        return Err("skip: square offscreen render target");
    }
    Ok(())
}

fn is_hdr_format(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::R16G16B16A16_SFLOAT
            | vk::Format::B10G11R11_UFLOAT_PACK32
            | vk::Format::R32G32B32A32_SFLOAT
    )
}

fn push_bytes<T: Copy>(value: &T) -> &[u8] {
    // SAFETY: `T` is a plain `#[repr(C)]` numeric struct without padding holes.
    unsafe { std::slice::from_raw_parts(std::ptr::from_ref(value).cast::<u8>(), size_of::<T>()) }
}

fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&chunk| u32::from_le_bytes(chunk))
        .collect()
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SceneHysteresis {
    last_frame_gen: u64,
    last_extent: (u32, u32),
    streak: u32,
    engaged: bool,
}

impl SceneHysteresis {
    /// Advance temporal hysteresis for a classified 3D pass on `frame_gen`.
    /// Requires `HYSTERESIS_ENTER_FRAMES` consecutive matching frames before
    /// engaging so transient loading-screen / HUD passes never flicker.
    /// Returns `(engaged, steady)`.
    pub(crate) fn observe(&mut self, frame_gen: u64, extent: (u32, u32)) -> (bool, bool) {
        if self.streak > 0 && self.last_frame_gen == frame_gen && self.last_extent == extent {
            return (
                self.engaged,
                self.engaged && self.streak >= HYSTERESIS_STEADY_FRAMES,
            );
        }
        let delta = frame_gen.saturating_sub(self.last_frame_gen);
        let max_gap = if self.engaged { 2 } else { 1 };
        if self.streak > 0 && self.last_extent == extent && delta <= max_gap {
            self.streak = self.streak.saturating_add(1);
        } else {
            self.streak = 1;
            self.engaged = false;
        }
        self.last_frame_gen = frame_gen;
        self.last_extent = extent;
        if self.streak >= HYSTERESIS_ENTER_FRAMES {
            self.engaged = true;
        }
        (
            self.engaged,
            self.engaged && self.streak >= HYSTERESIS_STEADY_FRAMES,
        )
    }
}

pub(crate) struct SceneProcessor {
    gpu: &'static Gpu,
    point_sampler: vk::Sampler,
    stats_buf: GpuBuffer,
    dummy_r32f: GpuImage,
    depth_set_layout: vk::DescriptorSetLayout,
    depth_layout: vk::PipelineLayout,
    depth_pipeline: vk::Pipeline,
    depth_ms_pipeline: vk::Pipeline,
    gtao_set_layout: vk::DescriptorSetLayout,
    gtao_layout: vk::PipelineLayout,
    gtao_pipeline: vk::Pipeline,
    combine_set_layout: vk::DescriptorSetLayout,
    combine_layout: vk::PipelineLayout,
    combine_rgba8_pipeline: vk::Pipeline,
    combine_fp16_pipeline: vk::Pipeline,
    view_z: Option<GpuImage>,
    view_z_half: Option<GpuImage>,
    ao_raw: Option<GpuImage>,
    out_rgba8: Option<GpuImage>,
    out_fp16: Option<GpuImage>,
    depth_reverse_z: HashMap<u64, bool>,
    hysteresis: SceneHysteresis,
    last_frame_gen: u64,
    enhanced_this_frame: HashSet<u64>,
    frame_counter: u32,
}

impl SceneProcessor {
    fn new(gpu: &'static Gpu) -> Result<Self, String> {
        let device = &gpu.device;
        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::NEAREST)
            .min_filter(vk::Filter::NEAREST)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        // SAFETY: well-formed sampler info on this live device.
        let point_sampler = unsafe { device.create_sampler(&sampler_info, None) }
            .map_err(|error| format!("scene_post vkCreateSampler failed: {error:?}"))?;
        let point_sampler = gpu::Guard::new(point_sampler, |s| unsafe {
            device.destroy_sampler(s, None)
        });

        let stats_buf = gpu.create_private_buffer(SCENE_STATS_BYTES, Fill::Zero)?;
        let stats_buf = gpu::Guard::new(stats_buf, |buf| gpu.destroy_buffer(buf));
        let dummy_r32f = gpu.create_image(&ImageDescription {
            image_type: vk::ImageType::TYPE_2D,
            view_type: vk::ImageViewType::TYPE_2D,
            format: vk::Format::R32_SFLOAT,
            width: 1,
            height: 1,
            depth: 1,
            levels: 1,
            layers: 1,
            samples: 1,
            usage: gpu::USAGE_SHADER_WRITE | gpu::USAGE_SHADER_READ,
            cube: false,
            components: vk::ComponentMapping::default(),
        })?;
        let dummy_r32f = gpu::Guard::new(dummy_r32f, |img| gpu.destroy_image(img));

        let depth_set_layout = gpu.descriptor_set_layout(
            &[
                (0, vk::DescriptorType::SAMPLED_IMAGE),
                (1, vk::DescriptorType::STORAGE_IMAGE),
                (2, vk::DescriptorType::STORAGE_IMAGE),
                (3, vk::DescriptorType::STORAGE_BUFFER),
            ],
            vk::ShaderStageFlags::COMPUTE,
            false,
        )?;
        let gtao_set_layout = gpu.descriptor_set_layout(
            &[
                (0, vk::DescriptorType::SAMPLED_IMAGE),
                (1, vk::DescriptorType::SAMPLED_IMAGE),
                (2, vk::DescriptorType::SAMPLER),
                (3, vk::DescriptorType::STORAGE_IMAGE),
            ],
            vk::ShaderStageFlags::COMPUTE,
            false,
        )?;
        let combine_set_layout = gpu.descriptor_set_layout(
            &[
                (0, vk::DescriptorType::SAMPLED_IMAGE),
                (1, vk::DescriptorType::SAMPLED_IMAGE),
                (2, vk::DescriptorType::SAMPLED_IMAGE),
                (3, vk::DescriptorType::SAMPLER),
                (4, vk::DescriptorType::STORAGE_IMAGE),
                (5, vk::DescriptorType::STORAGE_BUFFER),
            ],
            vk::ShaderStageFlags::COMPUTE,
            false,
        )?;

        let depth_layout = create_pipeline_layout(
            gpu,
            depth_set_layout,
            size_of::<DepthPrefilterPush>() as u32,
            "onca_scene_depth",
        )?;
        let depth_layout = gpu::Guard::new(depth_layout, |l| unsafe {
            device.destroy_pipeline_layout(l, None)
        });
        let depth_pipeline = create_compute_pipeline(
            gpu,
            *depth_layout,
            DEPTH_PREFILTER_SPV,
            "onca_scene_depth_prefilter",
        )?;
        let depth_pipeline = gpu::Guard::new(depth_pipeline, |p| unsafe {
            device.destroy_pipeline(p, None)
        });
        let depth_ms_pipeline = create_compute_pipeline(
            gpu,
            *depth_layout,
            DEPTH_PREFILTER_MS_SPV,
            "onca_scene_depth_prefilter_ms",
        )?;
        let depth_ms_pipeline = gpu::Guard::new(depth_ms_pipeline, |p| unsafe {
            device.destroy_pipeline(p, None)
        });

        let gtao_layout = create_pipeline_layout(
            gpu,
            gtao_set_layout,
            size_of::<GtaoPush>() as u32,
            "onca_scene_gtao",
        )?;
        let gtao_layout = gpu::Guard::new(gtao_layout, |l| unsafe {
            device.destroy_pipeline_layout(l, None)
        });
        let gtao_pipeline =
            create_compute_pipeline(gpu, *gtao_layout, GTAO_SPV, "onca_scene_gtao")?;
        let gtao_pipeline = gpu::Guard::new(gtao_pipeline, |p| unsafe {
            device.destroy_pipeline(p, None)
        });

        let combine_layout = create_pipeline_layout(
            gpu,
            combine_set_layout,
            size_of::<CombinePush>() as u32,
            "onca_scene_combine",
        )?;
        let combine_layout = gpu::Guard::new(combine_layout, |l| unsafe {
            device.destroy_pipeline_layout(l, None)
        });
        let combine_rgba8_pipeline = create_compute_pipeline(
            gpu,
            *combine_layout,
            COMBINE_RGBA8_SPV,
            "onca_scene_combine_rgba8",
        )?;
        let combine_rgba8_pipeline = gpu::Guard::new(combine_rgba8_pipeline, |p| unsafe {
            device.destroy_pipeline(p, None)
        });
        let combine_fp16_pipeline = create_compute_pipeline(
            gpu,
            *combine_layout,
            COMBINE_FP16_SPV,
            "onca_scene_combine_fp16",
        )?;
        let combine_fp16_pipeline = gpu::Guard::new(combine_fp16_pipeline, |p| unsafe {
            device.destroy_pipeline(p, None)
        });

        Ok(Self {
            gpu,
            point_sampler: point_sampler.take(),
            stats_buf: stats_buf.take(),
            dummy_r32f: dummy_r32f.take(),
            depth_set_layout,
            depth_layout: depth_layout.take(),
            depth_pipeline: depth_pipeline.take(),
            depth_ms_pipeline: depth_ms_pipeline.take(),
            gtao_set_layout,
            gtao_layout: gtao_layout.take(),
            gtao_pipeline: gtao_pipeline.take(),
            combine_set_layout,
            combine_layout: combine_layout.take(),
            combine_rgba8_pipeline: combine_rgba8_pipeline.take(),
            combine_fp16_pipeline: combine_fp16_pipeline.take(),
            view_z: None,
            view_z_half: None,
            ao_raw: None,
            out_rgba8: None,
            out_fp16: None,
            depth_reverse_z: HashMap::new(),
            hysteresis: SceneHysteresis::default(),
            last_frame_gen: 0,
            enhanced_this_frame: HashSet::new(),
            frame_counter: 0,
        })
    }

    fn note_depth_clear(&mut self, depth_image: vk::Image, clear_depth: f32) {
        if self.depth_reverse_z.len() > 128 {
            self.depth_reverse_z.clear();
        }
        self.depth_reverse_z
            .insert(depth_image.as_raw(), clear_depth < 0.5);
    }

    fn is_reverse_z(&self, info: &ScenePassInfo) -> bool {
        if info.depth_load_clear {
            return info.depth_clear < 0.5;
        }
        self.depth_reverse_z
            .get(&info.depth_image.as_raw())
            .copied()
            .unwrap_or(true)
    }

    fn ensure_image(
        gpu: &'static Gpu,
        slot: &mut Option<GpuImage>,
        retired: &mut Vec<GpuImage>,
        width: u32,
        height: u32,
        format: vk::Format,
    ) -> Result<(), String> {
        let w = width.max(1);
        let h = height.max(1);
        if slot
            .as_ref()
            .is_some_and(|img| (img.width, img.height, img.format) != (w, h, format))
            && let Some(old) = slot.take()
        {
            retired.push(old);
        }
        if slot.is_none() {
            *slot = Some(gpu.create_image(&ImageDescription {
                image_type: vk::ImageType::TYPE_2D,
                view_type: vk::ImageViewType::TYPE_2D,
                format,
                width: w,
                height: h,
                depth: 1,
                levels: 1,
                layers: 1,
                samples: 1,
                usage: gpu::USAGE_SHADER_WRITE | gpu::USAGE_SHADER_READ,
                cube: false,
                components: vk::ComponentMapping::default(),
            })?);
        }
        Ok(())
    }

    fn record(
        &mut self,
        command: &mut CommandBuffer,
        info: &ScenePassInfo,
    ) -> Result<bool, String> {
        let cfg = crate::rtx::config();
        let ao_enabled = cfg.gtao_enabled() && cfg.gtao_intensity() > 0.001;
        let tonemap_mode = cfg.tonemap_mode();
        let vibrance = cfg.vibrance();
        let vibrance_on = vibrance.abs() > 0.001;
        if !ao_enabled && tonemap_mode == ToneMapMode::Off && !vibrance_on {
            return Ok(false);
        }

        let frame_gen = crate::rtx::telemetry().frame_generation();
        if frame_gen != self.last_frame_gen {
            self.last_frame_gen = frame_gen;
            self.enhanced_this_frame.clear();
        }
        // Avoid double-applying AO + AgX when a game splits opaque and
        // transparent 3D draws across two render passes on the same target.
        if !self.enhanced_this_frame.insert(info.color_image.as_raw()) {
            return Ok(false);
        }

        let (engaged, steady_3d) = self
            .hysteresis
            .observe(frame_gen, (info.width, info.height));
        if !engaged {
            return Ok(false);
        }

        let w = info.width;
        let h = info.height;
        let half_w = w.div_ceil(2);
        let half_h = h.div_ceil(2);

        let use_fp16_out = !matches!(
            info.color_format,
            vk::Format::B8G8R8A8_UNORM
                | vk::Format::B8G8R8A8_SRGB
                | vk::Format::R8G8B8A8_UNORM
                | vk::Format::R8G8B8A8_SRGB
        );
        let direct_copy = !use_fp16_out || info.color_format == vk::Format::R16G16B16A16_SFLOAT;
        let swap_rb = matches!(
            info.color_format,
            vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
        );

        // Allocate full/half view_z and ao_raw only when VBAO is active; when
        // AO is off (AgX/Vibrance only), depth prefilter runs in STATS_ONLY
        // mode with zero R32F image writes or full-screen depth buffer VRAM.
        if ao_enabled {
            Self::ensure_image(
                self.gpu,
                &mut self.view_z,
                &mut command.retired_images,
                w,
                h,
                vk::Format::R32_SFLOAT,
            )?;
            Self::ensure_image(
                self.gpu,
                &mut self.view_z_half,
                &mut command.retired_images,
                half_w,
                half_h,
                vk::Format::R32_SFLOAT,
            )?;
            Self::ensure_image(
                self.gpu,
                &mut self.ao_raw,
                &mut command.retired_images,
                w,
                h,
                vk::Format::R8_UNORM,
            )?;
        }
        if use_fp16_out {
            Self::ensure_image(
                self.gpu,
                &mut self.out_fp16,
                &mut command.retired_images,
                w,
                h,
                vk::Format::R16G16B16A16_SFLOAT,
            )?;
        } else {
            Self::ensure_image(
                self.gpu,
                &mut self.out_rgba8,
                &mut command.retired_images,
                w,
                h,
                vk::Format::R8G8B8A8_UNORM,
            )?;
        }

        let device = &self.gpu.device;
        let cb = command.command_buffer;
        let gx = w.div_ceil(GROUP_X);
        let gy = h.div_ceil(GROUP_Y);
        let split_on = cfg.split_compare();
        let split_x = cfg.split_position() * w as f32;
        let depth_aspect = gpu::aspect_of(info.depth_format);

        // Pass 1: Linearize depth + compute GPU depth-distribution mask &
        // update temporal luminance spike EMA in `stats_buf`.
        let Some(depth_set) = command.allocate_set(self.depth_set_layout) else {
            return Ok(false);
        };
        let (vz_image, vz_view, vz_half_image, vz_half_view) = if ao_enabled {
            let vz = self.view_z.as_ref().expect("view_z target");
            let vzh = self.view_z_half.as_ref().expect("view_z_half target");
            (vz.image, vz.view, vzh.image, vzh.view)
        } else {
            (
                self.dummy_r32f.image,
                self.dummy_r32f.view,
                self.dummy_r32f.image,
                self.dummy_r32f.view,
            )
        };
        let stats_info = [vk::DescriptorBufferInfo::default()
            .buffer(self.stats_buf.buffer)
            .offset(0)
            .range(SCENE_STATS_BYTES)];
        let depth_src_info = [vk::DescriptorImageInfo::default()
            .image_view(info.depth_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let vz_info = [vk::DescriptorImageInfo::default()
            .image_view(vz_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let vz_half_info = [vk::DescriptorImageInfo::default()
            .image_view(vz_half_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let depth_writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(depth_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&depth_src_info),
            vk::WriteDescriptorSet::default()
                .dst_set(depth_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&vz_info),
            vk::WriteDescriptorSet::default()
                .dst_set(depth_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&vz_half_info),
            vk::WriteDescriptorSet::default()
                .dst_set(depth_set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&stats_info),
        ];
        let reverse_z = self.is_reverse_z(info);
        let depth_push = DepthPrefilterPush {
            size: [w, h],
            near_plane: DEFAULT_NEAR_PLANE,
            far_plane: DEFAULT_FAR_PLANE,
            flags: (if reverse_z { FLAG_DEPTH_REVERSE_Z } else { 0 })
                | (if !ao_enabled {
                    FLAG_DEPTH_STATS_ONLY
                } else {
                    0
                }),
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };
        let depth_pipe = if info.depth_samples != vk::SampleCountFlags::TYPE_1 {
            self.depth_ms_pipeline
        } else {
            self.depth_pipeline
        };

        // SAFETY: recording into `cb` outside any render pass; all images
        // remain in GENERAL layout and live through submission retirement.
        unsafe {
            device.update_descriptor_sets(&depth_writes, &[]);

            // Reset depth_bins + geom_samples (bytes 0..8) while keeping
            // previous frame's luma counters & persistent EMA intact.
            buffer_barrier(
                device,
                cb,
                self.stats_buf.buffer,
                0,
                8,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::TRANSFER_WRITE,
            );
            device.cmd_fill_buffer(cb, self.stats_buf.buffer, 0, 8, 0);
            buffer_barrier(
                device,
                cb,
                self.stats_buf.buffer,
                0,
                SCENE_STATS_BYTES,
                vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            );

            if ao_enabled {
                barriers(
                    device,
                    cb,
                    vk::PipelineStageFlags::LATE_FRAGMENT_TESTS | vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    &[
                        (
                            info.depth_image,
                            depth_aspect,
                            vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                                | vk::AccessFlags::TRANSFER_WRITE,
                            vk::AccessFlags::SHADER_READ,
                        ),
                        (
                            vz_image,
                            vk::ImageAspectFlags::COLOR,
                            vk::AccessFlags::empty(),
                            vk::AccessFlags::SHADER_WRITE,
                        ),
                        (
                            vz_half_image,
                            vk::ImageAspectFlags::COLOR,
                            vk::AccessFlags::empty(),
                            vk::AccessFlags::SHADER_WRITE,
                        ),
                    ],
                );
            } else {
                barriers(
                    device,
                    cb,
                    vk::PipelineStageFlags::LATE_FRAGMENT_TESTS | vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    &[(
                        info.depth_image,
                        depth_aspect,
                        vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                            | vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    )],
                );
            }
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, depth_pipe);
            device.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.depth_layout,
                0,
                &[depth_set],
                &[],
            );
            device.cmd_push_constants(
                cb,
                self.depth_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push_bytes(&depth_push),
            );
            device.cmd_dispatch(cb, gx, gy, 1);
        }

        // Pass 2: Visibility-Bitmask GTAO (only when AO is active).
        if ao_enabled {
            let Some(gtao_set) = command.allocate_set(self.gtao_set_layout) else {
                return Ok(false);
            };
            let view_z = self.view_z.as_ref().expect("view_z target");
            let view_z_half = self.view_z_half.as_ref().expect("view_z_half target");
            let ao_raw = self.ao_raw.as_ref().expect("ao_raw target");

            let vz_info = [vk::DescriptorImageInfo::default()
                .image_view(view_z.view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let vz_half_info = [vk::DescriptorImageInfo::default()
                .image_view(view_z_half.view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let sampler_info = [vk::DescriptorImageInfo::default().sampler(self.point_sampler)];
            let ao_info = [vk::DescriptorImageInfo::default()
                .image_view(ao_raw.view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let gtao_writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(gtao_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&vz_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(gtao_set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&vz_half_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(gtao_set)
                    .dst_binding(2)
                    .descriptor_type(vk::DescriptorType::SAMPLER)
                    .image_info(&sampler_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(gtao_set)
                    .dst_binding(3)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&ao_info),
            ];
            let aspect = w as f32 / h.max(1) as f32;
            let gtao_push = GtaoPush {
                size: [w, h],
                inv_size: [1.0 / w as f32, 1.0 / h as f32],
                tan_half_fov: [ROBLOX_TAN_HALF_FOV_Y * aspect, ROBLOX_TAN_HALF_FOV_Y],
                radius: cfg.gtao_radius(),
                intensity: cfg.gtao_intensity(),
                split_x,
                flags: if split_on { FLAG_GTAO_SPLIT } else { 0 },
                frame_index: self.frame_counter,
                pad0: 0.0,
            };

            // SAFETY: recording into `cb` outside any render pass.
            unsafe {
                device.update_descriptor_sets(&gtao_writes, &[]);
                barriers(
                    device,
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    &[
                        (
                            view_z.image,
                            vk::ImageAspectFlags::COLOR,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::SHADER_READ,
                        ),
                        (
                            view_z_half.image,
                            vk::ImageAspectFlags::COLOR,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::SHADER_READ,
                        ),
                        (
                            ao_raw.image,
                            vk::ImageAspectFlags::COLOR,
                            vk::AccessFlags::empty(),
                            vk::AccessFlags::SHADER_WRITE,
                        ),
                    ],
                );
                device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.gtao_pipeline);
                device.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    self.gtao_layout,
                    0,
                    &[gtao_set],
                    &[],
                );
                device.cmd_push_constants(
                    cb,
                    self.gtao_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_bytes(&gtao_push),
                );
                device.cmd_dispatch(cb, gx, gy, 1);
            }
        }

        // Pass 3: Fused 5x5 Depth-Aware Bilateral AO Denoise + Multi-Bounce AO + AgX.
        let Some(combine_set) = command.allocate_set(self.combine_set_layout) else {
            return Ok(false);
        };
        let out_img = if use_fp16_out {
            self.out_fp16.as_ref().expect("out_fp16 target")
        } else {
            self.out_rgba8.as_ref().expect("out_rgba8 target")
        };
        let (vz_view, ao_view) = if ao_enabled {
            (
                self.view_z.as_ref().expect("view_z").view,
                self.ao_raw.as_ref().expect("ao_raw").view,
            )
        } else {
            // Bind valid dummy views when AO is off; shader guards access with FLAG_COMBINE_AO.
            (info.color_view, info.color_view)
        };

        let color_info = [vk::DescriptorImageInfo::default()
            .image_view(info.color_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let vz_info = [vk::DescriptorImageInfo::default()
            .image_view(vz_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let ao_info = [vk::DescriptorImageInfo::default()
            .image_view(ao_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let sampler_info = [vk::DescriptorImageInfo::default().sampler(self.point_sampler)];
        let dst_info = [vk::DescriptorImageInfo::default()
            .image_view(out_img.view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let combine_writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(combine_set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&color_info),
            vk::WriteDescriptorSet::default()
                .dst_set(combine_set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&vz_info),
            vk::WriteDescriptorSet::default()
                .dst_set(combine_set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(&ao_info),
            vk::WriteDescriptorSet::default()
                .dst_set(combine_set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&sampler_info),
            vk::WriteDescriptorSet::default()
                .dst_set(combine_set)
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&dst_info),
            vk::WriteDescriptorSet::default()
                .dst_set(combine_set)
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&stats_info),
        ];

        let mut combine_flags = 0u32;
        if ao_enabled {
            combine_flags |= FLAG_COMBINE_AO;
        }
        if tonemap_mode != ToneMapMode::Off {
            combine_flags |= FLAG_COMBINE_AGX;
            if tonemap_mode == ToneMapMode::AgxPunchy {
                combine_flags |= FLAG_COMBINE_PUNCHY;
            }
        }
        if gpu::is_srgb(info.color_format) {
            combine_flags |= FLAG_COMBINE_SRC_SRGB_HW;
        }
        if is_hdr_format(info.color_format) {
            combine_flags |= FLAG_COMBINE_SRC_HDR;
        }
        if !is_hdr_format(info.color_format) {
            combine_flags |= FLAG_COMBINE_DST_SRGB;
        }
        if swap_rb {
            combine_flags |= FLAG_COMBINE_SWAP_RB;
        }
        if split_on {
            combine_flags |= FLAG_COMBINE_SPLIT;
        }
        if steady_3d {
            combine_flags |= FLAG_COMBINE_STEADY_3D;
        }
        if vibrance_on {
            combine_flags |= FLAG_COMBINE_VIBRANCE;
        }

        let combine_push = CombinePush {
            size: [w, h],
            ao_intensity: cfg.gtao_intensity(),
            exposure: cfg.exposure(),
            contrast: cfg.contrast(),
            split_x,
            flags: combine_flags,
            frame_index: self.frame_counter,
            vibrance,
            pad0: 0.0,
            pad1: 0.0,
            pad2: 0.0,
        };
        self.frame_counter = self.frame_counter.wrapping_add(1);
        let combine_pipe = if use_fp16_out {
            self.combine_fp16_pipeline
        } else {
            self.combine_rgba8_pipeline
        };

        // SAFETY: recording into `cb` outside any render pass; all images
        // remain in GENERAL layout and live through submission retirement.
        unsafe {
            device.update_descriptor_sets(&combine_writes, &[]);

            buffer_barrier(
                device,
                cb,
                self.stats_buf.buffer,
                0,
                SCENE_STATS_BYTES,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            );

            let color_barrier = (
                info.color_image,
                vk::ImageAspectFlags::COLOR,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ,
            );
            let out_barrier = (
                out_img.image,
                vk::ImageAspectFlags::COLOR,
                vk::AccessFlags::empty(),
                vk::AccessFlags::SHADER_WRITE,
            );
            if ao_enabled {
                let ao_raw = self.ao_raw.as_ref().expect("ao_raw");
                barriers(
                    device,
                    cb,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::TRANSFER
                        | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    &[
                        color_barrier,
                        out_barrier,
                        (
                            ao_raw.image,
                            vk::ImageAspectFlags::COLOR,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::SHADER_READ,
                        ),
                    ],
                );
            } else {
                barriers(
                    device,
                    cb,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                        | vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    &[color_barrier, out_barrier],
                );
            }

            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, combine_pipe);
            device.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.combine_layout,
                0,
                &[combine_set],
                &[],
            );
            device.cmd_push_constants(
                cb,
                self.combine_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push_bytes(&combine_push),
            );
            device.cmd_dispatch(cb, gx, gy, 1);

            // Copy or blit enhanced 3D result back into the scene color target
            // before Roblox's subsequent 2D CoreGui/HUD pass runs on top.
            barriers(
                device,
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                &[
                    (
                        out_img.image,
                        vk::ImageAspectFlags::COLOR,
                        vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                    ),
                    (
                        info.color_image,
                        vk::ImageAspectFlags::COLOR,
                        vk::AccessFlags::SHADER_READ,
                        vk::AccessFlags::TRANSFER_WRITE,
                    ),
                ],
            );

            let sub = vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            };
            if direct_copy {
                let region = vk::ImageCopy::default()
                    .src_subresource(sub)
                    .dst_subresource(sub)
                    .extent(vk::Extent3D {
                        width: w,
                        height: h,
                        depth: 1,
                    });
                device.cmd_copy_image(
                    cb,
                    out_img.image,
                    vk::ImageLayout::GENERAL,
                    info.color_image,
                    vk::ImageLayout::GENERAL,
                    &[region],
                );
            } else {
                let bounds = [
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: w as i32,
                        y: h as i32,
                        z: 1,
                    },
                ];
                let region = vk::ImageBlit::default()
                    .src_subresource(sub)
                    .src_offsets(bounds)
                    .dst_subresource(sub)
                    .dst_offsets(bounds);
                device.cmd_blit_image(
                    cb,
                    out_img.image,
                    vk::ImageLayout::GENERAL,
                    info.color_image,
                    vk::ImageLayout::GENERAL,
                    &[region],
                    vk::Filter::NEAREST,
                );
            }

            barriers(
                device,
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::FRAGMENT_SHADER
                    | vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::TRANSFER,
                &[(
                    info.color_image,
                    vk::ImageAspectFlags::COLOR,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::TRANSFER_READ,
                )],
            );
        }

        crate::rtx::telemetry().note_scene_3d_enhanced();
        Ok(true)
    }
}

/// Remember whether a depth attachment was cleared to Reverse-Z (< 0.5) or
/// Standard-Z (>= 0.5), even when the clear happens in an earlier Z-prepass.
pub(crate) fn note_depth_clear(gpu: &'static Gpu, depth_image: vk::Image, clear_depth: f32) {
    if cfg!(test) || depth_image == vk::Image::null() {
        return;
    }
    let mut slot = gpu
        .scene_processor()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(proc) = slot.as_mut() {
        proc.note_depth_clear(depth_image, clear_depth);
    }
}

/// Hook called from `Encoder::end()` immediately after a render pass (and any
/// resolve copy) completes. Returns `true` if 3D AO/AgX commands were recorded.
pub(crate) fn maybe_apply(
    command: &mut CommandBuffer,
    info: &ScenePassInfo,
    draw_count: u32,
    depth_draw_count: u32,
    recorded: bool,
) -> bool {
    if cfg!(test) || !recorded {
        return false;
    }
    let cfg = crate::rtx::config();
    let active = cfg.scene_3d_active();
    let tracing = trace_passes_enabled();
    if !active && !tracing {
        return false;
    }

    let dst_extent = crate::rtx::telemetry().dst_extent();
    match classify_scene_pass(info, draw_count, depth_draw_count, dst_extent) {
        Ok(()) => {
            if tracing {
                trace_pass_decision(
                    info,
                    draw_count,
                    depth_draw_count,
                    if active {
                        "ONCA 3D MATCH (applying AO/AgX)"
                    } else {
                        "ONCA 3D MATCH (bypassed: effects off)"
                    },
                );
            }
            if !active {
                return false;
            }
        }
        Err(reason) => {
            if tracing {
                trace_pass_decision(info, draw_count, depth_draw_count, reason);
            }
            return false;
        }
    }

    let gpu = command.gpu;
    let mut slot = gpu
        .scene_processor()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if slot.is_none() {
        match SceneProcessor::new(gpu) {
            Ok(proc) => *slot = Some(proc),
            Err(reason) => {
                gpu::trace_once(format!("Onca 3D scene processor unavailable: {reason}"));
                return false;
            }
        }
    }
    let Some(proc) = slot.as_mut() else {
        return false;
    };
    if info.depth_load_clear {
        proc.note_depth_clear(info.depth_image, info.depth_clear);
    }
    match proc.record(command, info) {
        Ok(ran) => ran,
        Err(reason) => {
            gpu::trace_once(format!("Onca 3D scene pass skipped: {reason}"));
            false
        }
    }
}

fn create_pipeline_layout(
    gpu: &Gpu,
    set_layout: vk::DescriptorSetLayout,
    push_size: u32,
    name: &str,
) -> Result<vk::PipelineLayout, String> {
    let push = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .size(push_size)];
    let set_layouts = [set_layout];
    let info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&push);
    // SAFETY: well-formed create info on this live device.
    unsafe { gpu.device.create_pipeline_layout(&info, None) }
        .map_err(|error| format!("{name} vkCreatePipelineLayout failed: {error:?}"))
}

fn create_compute_pipeline(
    gpu: &Gpu,
    layout: vk::PipelineLayout,
    spv_bytes: &[u8],
    name: &str,
) -> Result<vk::Pipeline, String> {
    let words = spv_words(spv_bytes);
    let module = gpu.create_shader_module(&words, name)?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    // SAFETY: borrowed structs live across the call.
    let created = unsafe {
        gpu.device
            .create_compute_pipelines(gpu.pipeline_cache(), &[info], None)
    };
    // SAFETY: pipeline no longer references the shader module.
    unsafe { gpu.device.destroy_shader_module(module, None) };
    let pipeline = created
        .map_err(|(_, error)| format!("{name} vkCreateComputePipelines failed: {error:?}"))?[0];
    Ok(pipeline)
}

#[allow(clippy::too_many_arguments)]
unsafe fn buffer_barrier(
    device: &ash::Device,
    cb: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: u64,
    size: u64,
    from: vk::PipelineStageFlags,
    to: vk::PipelineStageFlags,
    src_access: vk::AccessFlags,
    dst_access: vk::AccessFlags,
) {
    let barrier = [vk::BufferMemoryBarrier::default()
        .src_access_mask(src_access)
        .dst_access_mask(dst_access)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .buffer(buffer)
        .offset(offset)
        .size(size)];
    // SAFETY: caller guarantees valid recording command buffer and live buffer.
    unsafe {
        device.cmd_pipeline_barrier(
            cb,
            from,
            to,
            vk::DependencyFlags::empty(),
            &[],
            &barrier,
            &[],
        );
    }
}

unsafe fn barriers<const N: usize>(
    device: &ash::Device,
    cb: vk::CommandBuffer,
    from: vk::PipelineStageFlags,
    to: vk::PipelineStageFlags,
    images: &[(
        vk::Image,
        vk::ImageAspectFlags,
        vk::AccessFlags,
        vk::AccessFlags,
    ); N],
) {
    let list = images.map(|(image, aspect_mask, src_access, dst_access)| {
        vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(src_access)
            .dst_access_mask(dst_access)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
    });
    // SAFETY: caller guarantees valid recording command buffer and GENERAL images.
    unsafe {
        device.cmd_pipeline_barrier(cb, from, to, vk::DependencyFlags::empty(), &[], &[], &list);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_info(width: u32, height: u32) -> ScenePassInfo {
        ScenePassInfo {
            color_image: vk::Image::from_raw(1),
            color_view: vk::ImageView::from_raw(2),
            color_format: vk::Format::B8G8R8A8_UNORM,
            color_level: 0,
            color_slice: 0,
            color_sampled: true,
            color_count: 1,
            depth_image: vk::Image::from_raw(3),
            depth_view: vk::ImageView::from_raw(4),
            depth_format: vk::Format::D32_SFLOAT,
            depth_samples: vk::SampleCountFlags::TYPE_1,
            depth_sampled: true,
            depth_level: 0,
            depth_slice: 0,
            depth_clear: 0.0,
            depth_load_clear: true,
            width,
            height,
            samples: vk::SampleCountFlags::TYPE_1,
        }
    }

    #[test]
    fn classifies_primary_3d_scene_and_rejects_probes_ui_and_thumbnails() {
        let swapchain = (1920, 1080);
        // Native 16:9 / 16:10, upscaled 0.50x / 0.67x, and supersampled 1.5x / 2.0x match cleanly.
        assert!(classify_scene_pass(&sample_info(960, 540), 48, 36, swapchain).is_ok());
        assert!(classify_scene_pass(&sample_info(1286, 724), 48, 36, swapchain).is_ok());
        assert!(classify_scene_pass(&sample_info(1920, 1080), 48, 36, swapchain).is_ok());
        assert!(classify_scene_pass(&sample_info(2880, 1620), 64, 48, swapchain).is_ok());
        assert!(classify_scene_pass(&sample_info(3840, 2160), 120, 90, swapchain).is_ok());
        assert!(classify_scene_pass(&sample_info(2560, 1600), 64, 48, (1920, 1200)).is_ok());

        // Single fullscreen quad, clear-only, and low-draw transition passes rejected.
        assert!(classify_scene_pass(&sample_info(1920, 1080), 1, 1, swapchain).is_err());
        assert!(classify_scene_pass(&sample_info(1920, 1080), 0, 0, swapchain).is_err());
        assert!(classify_scene_pass(&sample_info(1920, 1080), 5, 5, swapchain).is_err());

        // Depth-backed 2D HUD / score-bar passes without depth testing/writing rejected.
        assert!(classify_scene_pass(&sample_info(1920, 1080), 32, 0, swapchain).is_err());
        assert!(classify_scene_pass(&sample_info(1920, 1080), 16, 2, swapchain).is_err());

        // Square reflection probes / shadow maps rejected on non-square display.
        assert!(classify_scene_pass(&sample_info(1024, 1024), 40, 30, swapchain).is_err());
        assert!(classify_scene_pass(&sample_info(2048, 2048), 40, 30, swapchain).is_err());

        // Small ViewportFrames / avatar thumbnails rejected.
        assert!(classify_scene_pass(&sample_info(480, 300), 40, 30, swapchain).is_err());
        assert!(classify_scene_pass(&sample_info(800, 500), 40, 30, swapchain).is_err());

        // Non-zero slice (cubemap face) or mip level rejected.
        let mut cube = sample_info(1920, 1080);
        cube.color_slice = 2;
        assert!(classify_scene_pass(&cube, 40, 30, swapchain).is_err());

        // Integer picking/ID attachment rejected.
        let mut int_target = sample_info(1920, 1080);
        int_target.color_format = vk::Format::R32_UINT;
        assert!(classify_scene_pass(&int_target, 40, 30, swapchain).is_err());

        // Missing depth attachment (2D CoreGui / HUD) rejected.
        let mut hud = sample_info(1920, 1080);
        hud.depth_image = vk::Image::null();
        assert!(classify_scene_pass(&hud, 40, 30, swapchain).is_err());
    }

    #[test]
    fn temporal_hysteresis_suppresses_loading_flicker_and_engages_steady_3d() {
        let mut h = SceneHysteresis::default();
        let ext = (1920, 1080);

        // Intermittent 1-2 frame matches during map load must never engage.
        assert_eq!(h.observe(10, ext), (false, false));
        assert_eq!(h.observe(11, ext), (false, false));
        assert_eq!(h.observe(13, ext), (false, false)); // gap resets streak
        assert_eq!(h.observe(14, ext), (false, false));
        assert_eq!(h.observe(16, ext), (false, false));

        // 4 consecutive frames of real 3D geometry engage cleanly.
        assert_eq!(h.observe(20, ext), (false, false));
        assert_eq!(h.observe(21, ext), (false, false));
        assert_eq!(h.observe(22, ext), (false, false));
        assert_eq!(h.observe(23, ext), (true, false));

        // Same-frame idempotent re-check preserves state.
        assert_eq!(h.observe(23, ext), (true, false));

        // 1-frame micro-stutter grace keeps active 3D gameplay engaged.
        assert_eq!(h.observe(25, ext), (true, false));

        // Sustained gameplay reaches steady state.
        for f in 26..40 {
            h.observe(f, ext);
        }
        assert_eq!(h.observe(40, ext), (true, true));

        // Loading screen dropout (>2 frame gap) disengages cleanly.
        assert_eq!(h.observe(45, ext), (false, false));
        assert_eq!(h.observe(46, ext), (false, false));
        assert_eq!(h.observe(47, ext), (false, false));
        assert_eq!(h.observe(48, ext), (true, false));

        // Viewport resolution change resets streak until stable again.
        assert_eq!(h.observe(49, (2560, 1440)), (false, false));
    }
}
