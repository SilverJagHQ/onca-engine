use ash::vk;

use super::FRAMES_IN_FLIGHT;
use super::ui_overlay::{self, PANEL_CORNER_RADIUS, PANEL_H, PANEL_W};
use crate::gpu::{self, Gpu, GpuBuffer, GpuImage, ImageDescription};
use crate::rtx::{DownsampleMode, UpscalerMode};

const GROUP_X: u32 = 16;
const GROUP_Y: u32 = 8;

const RESOLVE_SPV: &[u8] = include_bytes!("shaders/post_resolve.spv");
const RCAS_SPV: &[u8] = include_bytes!("shaders/post_rcas.spv");
const OVERLAY_SPV: &[u8] = include_bytes!("shaders/post_overlay.spv");

const FLAG_RESOLVE_SRC_SRGB_HW: u32 = 1;
const FLAG_RESOLVE_SPLIT: u32 = 8;
const FLAG_RESOLVE_PRESERVE_ALPHA: u32 = 16;

const RESOLVE_MODE_SHIFT: u32 = 5;
const RESOLVE_MODE_PASSTHROUGH: u32 = 0;
const RESOLVE_MODE_LANCZOS2: u32 = 1;
const RESOLVE_MODE_MITCHELL: u32 = 2;
const RESOLVE_MODE_FXAA: u32 = 3;
const RESOLVE_MODE_FSR1: u32 = 4;
const RESOLVE_MODE_SGSR1: u32 = 5;
const RESOLVE_MODE_CATMULL_ROM: u32 = 6;

const FLAG_RCAS_SPLIT: u32 = 1;
const FLAG_RCAS_SWAP_RB: u32 = 2;
const FLAG_RCAS_OVERLAY_ACTIVE: u32 = 4;
const FLAG_RCAS_PRESERVE_ALPHA: u32 = 8;

const FLAG_OVERLAY_SWAP_RB: u32 = 1;
const FLAG_OVERLAY_PRESERVE_ALPHA: u32 = 2;

#[repr(C)]
#[derive(Clone, Copy)]
struct ResolvePush {
    src_origin: [f32; 2],
    src_size: [f32; 2],
    tex_inv_size: [f32; 2],
    dst_size: [u32; 2],
    split_x: f32,
    flags: u32,
    pad0: f32,
    pad1: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RcasPush {
    dst_size: [u32; 2],
    sharpness: f32,
    split_x: f32,
    flags: u32,
    frame_index: u32,
    deband_grain: f32,
    pad1: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct OverlayPush {
    frame_size: [u32; 2],
    panel_origin: [f32; 2],
    panel_size: [f32; 2],
    alpha: f32,
    corner_radius: f32,
    flags: u32,
    inv_tex_w: f32,
    inv_tex_h: f32,
    pad2: f32,
}

fn push_bytes<T: Copy>(value: &T) -> &[u8] {
    // SAFETY: `T` is a plain `#[repr(C)]` numeric struct with no padding holes.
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

pub(super) struct PostProcessor {
    gpu: &'static Gpu,
    sampler: vk::Sampler,
    resolve_layout: vk::PipelineLayout,
    resolve_pipeline: vk::Pipeline,
    rcas_layout: vk::PipelineLayout,
    rcas_pipeline: vk::Pipeline,
    overlay_layout: vk::PipelineLayout,
    overlay_pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    resolve_sets: Vec<vk::DescriptorSet>,
    rcas_sets: Vec<vk::DescriptorSet>,
    overlay_sets: Vec<vk::DescriptorSet>,
    resolve_bound: Vec<(vk::ImageView, vk::ImageView)>,
    rcas_bound: Vec<(vk::ImageView, vk::ImageView)>,
    overlay_bound: Vec<(vk::ImageView, vk::ImageView, vk::ImageView)>,
    linear_fp16: Option<GpuImage>,
    output_a: Option<GpuImage>,
    output_b: Option<GpuImage>,
    ui_image: Option<GpuImage>,
    ui_staging: Vec<GpuBuffer>,
    uploaded_revision: u64,
    frame_counter: u32,
}

pub(super) struct PostOutput {
    pub image: vk::Image,
    pub format: vk::Format,
    pub direct_copy: bool,
}

impl PostProcessor {
    pub(super) fn new(gpu: &'static Gpu) -> Result<Self, String> {
        ui_overlay::register_input_hook();
        let device = &gpu.device;

        let sampler_info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
        // SAFETY: well-formed create info on this live device.
        let sampler = unsafe { device.create_sampler(&sampler_info, None) }
            .map_err(|error| format!("postprocess vkCreateSampler failed: {error:?}"))?;
        let sampler = gpu::Guard::new(sampler, |s| unsafe { device.destroy_sampler(s, None) });

        let resolve_set_layout = gpu.descriptor_set_layout(
            &[
                (0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
                (1, vk::DescriptorType::STORAGE_IMAGE),
            ],
            vk::ShaderStageFlags::COMPUTE,
            false,
        )?;
        let rcas_set_layout = gpu.descriptor_set_layout(
            &[
                (0, vk::DescriptorType::STORAGE_IMAGE),
                (1, vk::DescriptorType::STORAGE_IMAGE),
            ],
            vk::ShaderStageFlags::COMPUTE,
            false,
        )?;
        let overlay_set_layout = gpu.descriptor_set_layout(
            &[
                (0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
                (1, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
                (2, vk::DescriptorType::STORAGE_IMAGE),
            ],
            vk::ShaderStageFlags::COMPUTE,
            false,
        )?;

        let (resolve_layout, resolve_pipeline) = create_compute_pipeline(
            gpu,
            resolve_set_layout,
            size_of::<ResolvePush>() as u32,
            RESOLVE_SPV,
            "onca_post_resolve",
        )?;
        let resolve_layout = gpu::Guard::new(resolve_layout, |l| unsafe {
            device.destroy_pipeline_layout(l, None)
        });
        let resolve_pipeline = gpu::Guard::new(resolve_pipeline, |p| unsafe {
            device.destroy_pipeline(p, None)
        });

        let (rcas_layout, rcas_pipeline) = create_compute_pipeline(
            gpu,
            rcas_set_layout,
            size_of::<RcasPush>() as u32,
            RCAS_SPV,
            "onca_post_rcas",
        )?;
        let rcas_layout = gpu::Guard::new(rcas_layout, |l| unsafe {
            device.destroy_pipeline_layout(l, None)
        });
        let rcas_pipeline = gpu::Guard::new(rcas_pipeline, |p| unsafe {
            device.destroy_pipeline(p, None)
        });

        let (overlay_layout, overlay_pipeline) = create_compute_pipeline(
            gpu,
            overlay_set_layout,
            size_of::<OverlayPush>() as u32,
            OVERLAY_SPV,
            "onca_post_overlay",
        )?;
        let overlay_layout = gpu::Guard::new(overlay_layout, |l| unsafe {
            device.destroy_pipeline_layout(l, None)
        });
        let overlay_pipeline = gpu::Guard::new(overlay_pipeline, |p| unsafe {
            device.destroy_pipeline(p, None)
        });

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(3 * FRAMES_IN_FLIGHT as u32),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(4 * FRAMES_IN_FLIGHT as u32),
        ];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(3 * FRAMES_IN_FLIGHT as u32)
            .pool_sizes(&pool_sizes);
        // SAFETY: well-formed create info on this live device.
        let pool = unsafe { device.create_descriptor_pool(&pool_info, None) }
            .map_err(|error| format!("postprocess vkCreateDescriptorPool failed: {error:?}"))?;
        let pool = gpu::Guard::new(pool, |p| unsafe { device.destroy_descriptor_pool(p, None) });

        let alloc = |layout: vk::DescriptorSetLayout| -> Result<Vec<vk::DescriptorSet>, String> {
            let layouts = [layout; FRAMES_IN_FLIGHT];
            let info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(*pool)
                .set_layouts(&layouts);
            // SAFETY: pool was sized for exactly these allocations.
            unsafe { device.allocate_descriptor_sets(&info) }
                .map_err(|error| format!("postprocess vkAllocateDescriptorSets failed: {error:?}"))
        };
        let resolve_sets = alloc(resolve_set_layout)?;
        let rcas_sets = alloc(rcas_set_layout)?;
        let overlay_sets = alloc(overlay_set_layout)?;

        Ok(Self {
            gpu,
            sampler: sampler.take(),
            resolve_layout: resolve_layout.take(),
            resolve_pipeline: resolve_pipeline.take(),
            rcas_layout: rcas_layout.take(),
            rcas_pipeline: rcas_pipeline.take(),
            overlay_layout: overlay_layout.take(),
            overlay_pipeline: overlay_pipeline.take(),
            pool: pool.take(),
            resolve_sets,
            rcas_sets,
            overlay_sets,
            resolve_bound: vec![(vk::ImageView::null(), vk::ImageView::null()); FRAMES_IN_FLIGHT],
            rcas_bound: vec![(vk::ImageView::null(), vk::ImageView::null()); FRAMES_IN_FLIGHT],
            overlay_bound: vec![
                (
                    vk::ImageView::null(),
                    vk::ImageView::null(),
                    vk::ImageView::null(),
                );
                FRAMES_IN_FLIGHT
            ],
            linear_fp16: None,
            output_a: None,
            output_b: None,
            ui_image: None,
            ui_staging: Vec::new(),
            uploaded_revision: 0,
            frame_counter: 0,
        })
    }

    pub(super) fn forget_targets(&mut self) {
        if let Some(img) = self.linear_fp16.take() {
            self.gpu.destroy_image(img);
        }
        if let Some(img) = self.output_a.take() {
            self.gpu.destroy_image(img);
        }
        if let Some(img) = self.output_b.take() {
            self.gpu.destroy_image(img);
        }
        self.resolve_bound
            .fill((vk::ImageView::null(), vk::ImageView::null()));
        self.rcas_bound
            .fill((vk::ImageView::null(), vk::ImageView::null()));
        self.overlay_bound.fill((
            vk::ImageView::null(),
            vk::ImageView::null(),
            vk::ImageView::null(),
        ));
    }

    pub(super) fn should_run(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> (bool, bool) {
        let cfg = crate::rtx::config();
        let overlay = ui_overlay::is_visible_or_open();
        let upscaled = (src_w as f32) < dst_w as f32 * 0.99 || (src_h as f32) < dst_h as f32 * 0.99;
        let supersampled =
            (src_w as f32) > dst_w as f32 * 1.01 || (src_h as f32) > dst_h as f32 * 1.01;
        let post = upscaled
            || supersampled
            || cfg.rcas_strength() > 0.001
            || cfg.deband_grain() > 0.001
            || (cfg.post_aa() && !upscaled && !supersampled)
            || cfg.split_compare()
            || overlay;
        (post, overlay)
    }

    /// Allocate swapchain-sized post-processing targets and per-slot UI staging
    /// buffers BEFORE acquire/recording (creating images submits queue work).
    pub(super) fn prepare(
        &mut self,
        width: u32,
        height: u32,
        need_post: bool,
        need_overlay: bool,
    ) -> Result<(), String> {
        if !need_post && !need_overlay {
            return Ok(());
        }
        let w = width.max(1);
        let h = height.max(1);
        if self.linear_fp16.is_none() {
            self.linear_fp16 = Some(self.gpu.create_image(&ImageDescription {
                image_type: vk::ImageType::TYPE_2D,
                view_type: vk::ImageViewType::TYPE_2D,
                format: vk::Format::R16G16B16A16_SFLOAT,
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
        if self.output_a.is_none() {
            self.output_a = Some(self.gpu.create_image(&ImageDescription {
                image_type: vk::ImageType::TYPE_2D,
                view_type: vk::ImageViewType::TYPE_2D,
                format: vk::Format::R8G8B8A8_UNORM,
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
        if need_overlay {
            if self.output_b.is_none() {
                self.output_b = Some(self.gpu.create_image(&ImageDescription {
                    image_type: vk::ImageType::TYPE_2D,
                    view_type: vk::ImageViewType::TYPE_2D,
                    format: vk::Format::R8G8B8A8_UNORM,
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
            if self.ui_image.is_none() {
                self.ui_image = Some(self.gpu.create_image(&ImageDescription {
                    image_type: vk::ImageType::TYPE_2D,
                    view_type: vk::ImageViewType::TYPE_2D,
                    format: vk::Format::R8G8B8A8_UNORM,
                    width: PANEL_W,
                    height: PANEL_H,
                    depth: 1,
                    levels: 1,
                    layers: 1,
                    samples: 1,
                    usage: gpu::USAGE_SHADER_READ,
                    cube: false,
                    components: vk::ComponentMapping::default(),
                })?);
            }
            if self.ui_staging.len() < FRAMES_IN_FLIGHT {
                let bytes = u64::from(PANEL_W) * u64::from(PANEL_H) * 4;
                while self.ui_staging.len() < FRAMES_IN_FLIGHT {
                    self.ui_staging.push(self.gpu.create_staging_buffer(bytes)?);
                }
            }
        }
        Ok(())
    }

    /// Run linear-light Lanczos-2 / FXAA + AMD FidelityFX RCAS + optional
    /// frosted-glass Onca RTX Ultra overlay into a swapchain-matched image.
    /// Returns `None` when every effect and the overlay are off at 1:1 scale.
    ///
    /// # Safety
    /// Recording into `command_buffer`; `src_view` belongs to `src_image` in
    /// `GENERAL` layout and stays alive through submission completion.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn record(
        &mut self,
        command_buffer: vk::CommandBuffer,
        slot: usize,
        src_image: vk::Image,
        src_view: vk::ImageView,
        src_format: vk::Format,
        src_tex_size: (u32, u32),
        src_rect: [vk::Offset3D; 2],
        dst_rect: [vk::Offset3D; 2],
        swapchain_format: vk::Format,
        preserve_alpha: bool,
    ) -> Result<Option<PostOutput>, String> {
        let dst_w = (dst_rect[1].x - dst_rect[0].x).max(0) as u32;
        let dst_h = (dst_rect[1].y - dst_rect[0].y).max(0) as u32;
        let src_w = (src_rect[1].x - src_rect[0].x).max(0) as u32;
        let src_h = (src_rect[1].y - src_rect[0].y).max(0) as u32;
        if dst_w == 0 || dst_h == 0 || src_w == 0 || src_h == 0 || src_view == vk::ImageView::null()
        {
            return Ok(None);
        }

        let cfg = crate::rtx::config();
        let overlay = ui_overlay::is_visible_or_open()
            .then(|| ui_overlay::render_state(dst_h, self.uploaded_revision));
        let overlay_active = overlay.as_ref().is_some_and(|o| o.alpha > 0.001)
            && self
                .output_b
                .as_ref()
                .is_some_and(|img| img.width >= dst_w && img.height >= dst_h)
            && self.ui_image.is_some()
            && self.ui_staging.len() == FRAMES_IN_FLIGHT;
        let upscaled = (src_w as f32) < dst_w as f32 * 0.99 || (src_h as f32) < dst_h as f32 * 0.99;
        let supersampled =
            (src_w as f32) > dst_w as f32 * 1.01 || (src_h as f32) > dst_h as f32 * 1.01;
        let rcas_strength = cfg.rcas_strength();
        let deband_grain = cfg.deband_grain();
        let post_aa = cfg.post_aa() && !upscaled && !supersampled;
        let split_on = cfg.split_compare();

        if !upscaled
            && !supersampled
            && rcas_strength <= 0.001
            && deband_grain <= 0.001
            && !post_aa
            && !split_on
            && !overlay_active
        {
            return Ok(None);
        }

        let (Some(linear), Some(output_a)) = (self.linear_fp16.as_ref(), self.output_a.as_ref())
        else {
            return Ok(None);
        };
        if linear.width < dst_w
            || linear.height < dst_h
            || output_a.width < dst_w
            || output_a.height < dst_h
        {
            return Ok(None);
        }
        let device = &self.gpu.device;

        let swap_rb = matches!(
            swapchain_format,
            vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
        );
        let direct_copy = swap_rb
            || matches!(
                swapchain_format,
                vk::Format::R8G8B8A8_UNORM | vk::Format::R8G8B8A8_SRGB
            );

        let split_x = cfg.split_position() * dst_w as f32;
        let resolve_mode = if upscaled {
            match cfg.upscaler_mode() {
                UpscalerMode::Fsr1 => RESOLVE_MODE_FSR1,
                UpscalerMode::Sgsr1 => RESOLVE_MODE_SGSR1,
                UpscalerMode::CatmullRom => RESOLVE_MODE_CATMULL_ROM,
            }
        } else if supersampled {
            match cfg.downsample_mode() {
                DownsampleMode::Lanczos2 => RESOLVE_MODE_LANCZOS2,
                DownsampleMode::Mitchell => RESOLVE_MODE_MITCHELL,
            }
        } else if post_aa {
            RESOLVE_MODE_FXAA
        } else {
            RESOLVE_MODE_PASSTHROUGH
        };
        let mut resolve_flags = resolve_mode << RESOLVE_MODE_SHIFT;
        if gpu::is_srgb(src_format) {
            resolve_flags |= FLAG_RESOLVE_SRC_SRGB_HW;
        }
        if split_on {
            resolve_flags |= FLAG_RESOLVE_SPLIT;
        }
        if preserve_alpha {
            resolve_flags |= FLAG_RESOLVE_PRESERVE_ALPHA;
        }

        let slot_idx = slot % self.resolve_sets.len();
        let resolve_set = self.resolve_sets[slot_idx];
        let rcas_set = self.rcas_sets[slot_idx];
        let resolve_key = (src_view, linear.view);
        if self.resolve_bound[slot_idx] != resolve_key {
            let src_info = [vk::DescriptorImageInfo::default()
                .sampler(self.sampler)
                .image_view(src_view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let linear_info = [vk::DescriptorImageInfo::default()
                .image_view(linear.view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let resolve_writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(resolve_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&src_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(resolve_set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&linear_info),
            ];
            // SAFETY: slot's fence was waited by the caller before recording.
            unsafe {
                device.update_descriptor_sets(&resolve_writes, &[]);
            }
            self.resolve_bound[slot_idx] = resolve_key;
        }

        let rcas_key = (linear.view, output_a.view);
        if self.rcas_bound[slot_idx] != rcas_key {
            let linear_info = [vk::DescriptorImageInfo::default()
                .image_view(linear.view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let out_a_info = [vk::DescriptorImageInfo::default()
                .image_view(output_a.view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let rcas_writes = [
                vk::WriteDescriptorSet::default()
                    .dst_set(rcas_set)
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&linear_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(rcas_set)
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&out_a_info),
            ];
            // SAFETY: slot's fence was waited by the caller before recording.
            unsafe {
                device.update_descriptor_sets(&rcas_writes, &[]);
            }
            self.rcas_bound[slot_idx] = rcas_key;
        }

        let resolve_push = ResolvePush {
            src_origin: [src_rect[0].x as f32, src_rect[0].y as f32],
            src_size: [src_w as f32, src_h as f32],
            tex_inv_size: [
                1.0 / src_tex_size.0.max(1) as f32,
                1.0 / src_tex_size.1.max(1) as f32,
            ],
            dst_size: [dst_w, dst_h],
            split_x,
            flags: resolve_flags,
            pad0: 0.0,
            pad1: 0.0,
        };

        let mut rcas_flags = 0u32;
        if split_on {
            rcas_flags |= FLAG_RCAS_SPLIT;
        }
        if swap_rb {
            rcas_flags |= FLAG_RCAS_SWAP_RB;
        }
        if overlay_active {
            rcas_flags |= FLAG_RCAS_OVERLAY_ACTIVE;
        }
        if preserve_alpha {
            rcas_flags |= FLAG_RCAS_PRESERVE_ALPHA;
        }
        let rcas_push = RcasPush {
            dst_size: [dst_w, dst_h],
            sharpness: rcas_strength,
            split_x,
            flags: rcas_flags,
            frame_index: self.frame_counter,
            deband_grain,
            pad1: 0.0,
        };
        self.frame_counter = self.frame_counter.wrapping_add(1);

        let gx = dst_w.div_ceil(GROUP_X);
        let gy = dst_h.div_ceil(GROUP_Y);

        // SAFETY: all images live in GENERAL layout on this device.
        unsafe {
            // Pass 1: Linear-light Lanczos-2 downsample or FXAA 3.11 -> FP16.
            image_barriers(
                device,
                command_buffer,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                    | vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                &[
                    (
                        src_image,
                        vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                            | vk::AccessFlags::SHADER_WRITE
                            | vk::AccessFlags::TRANSFER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    ),
                    (
                        linear.image,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::SHADER_WRITE,
                    ),
                ],
            );
            device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.resolve_pipeline,
            );
            device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.resolve_layout,
                0,
                &[resolve_set],
                &[],
            );
            device.cmd_push_constants(
                command_buffer,
                self.resolve_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push_bytes(&resolve_push),
            );
            device.cmd_dispatch(command_buffer, gx, gy, 1);

            // Pass 2: Luma-preserving AMD FidelityFX RCAS + IGN dithering -> RGBA8.
            image_barriers(
                device,
                command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                &[
                    (
                        linear.image,
                        vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    ),
                    (
                        output_a.image,
                        vk::AccessFlags::empty(),
                        vk::AccessFlags::SHADER_WRITE,
                    ),
                ],
            );
            device.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.rcas_pipeline,
            );
            device.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.rcas_layout,
                0,
                &[rcas_set],
                &[],
            );
            device.cmd_push_constants(
                command_buffer,
                self.rcas_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push_bytes(&rcas_push),
            );
            device.cmd_dispatch(command_buffer, gx, gy, 1);
        }

        let final_image = if overlay_active {
            let overlay = overlay.as_ref().expect("overlay render state");
            let output_b = self.output_b.as_ref().expect("output_b target");
            let ui_image = self.ui_image.as_ref().expect("ui_image");
            let ui_staging = &self.ui_staging[slot % self.ui_staging.len()];

            if let Some(pixels) = overlay.pixels.as_ref() {
                let expected = (PANEL_W * PANEL_H * 4) as usize;
                if pixels.len() == expected {
                    // SAFETY: staging buffer was sized for PANEL_W * PANEL_H * 4 bytes.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            pixels.as_ptr(),
                            ui_staging.contents,
                            expected,
                        );
                        image_barriers(
                            device,
                            command_buffer,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::TRANSFER,
                            &[(
                                ui_image.image,
                                vk::AccessFlags::SHADER_READ,
                                vk::AccessFlags::TRANSFER_WRITE,
                            )],
                        );
                        let copy = vk::BufferImageCopy::default()
                            .image_subresource(vk::ImageSubresourceLayers {
                                aspect_mask: vk::ImageAspectFlags::COLOR,
                                mip_level: 0,
                                base_array_layer: 0,
                                layer_count: 1,
                            })
                            .image_extent(vk::Extent3D {
                                width: PANEL_W,
                                height: PANEL_H,
                                depth: 1,
                            });
                        device.cmd_copy_buffer_to_image(
                            command_buffer,
                            ui_staging.buffer,
                            ui_image.image,
                            vk::ImageLayout::GENERAL,
                            &[copy],
                        );
                        image_barriers(
                            device,
                            command_buffer,
                            vk::PipelineStageFlags::TRANSFER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            &[(
                                ui_image.image,
                                vk::AccessFlags::TRANSFER_WRITE,
                                vk::AccessFlags::SHADER_READ,
                            )],
                        );
                    }
                    self.uploaded_revision = overlay.revision;
                }
            }

            let overlay_set = self.overlay_sets[slot_idx];
            let overlay_key = (output_a.view, ui_image.view, output_b.view);
            if self.overlay_bound[slot_idx] != overlay_key {
                let frame_info = [vk::DescriptorImageInfo::default()
                    .sampler(self.sampler)
                    .image_view(output_a.view)
                    .image_layout(vk::ImageLayout::GENERAL)];
                let ui_info = [vk::DescriptorImageInfo::default()
                    .sampler(self.sampler)
                    .image_view(ui_image.view)
                    .image_layout(vk::ImageLayout::GENERAL)];
                let out_b_info = [vk::DescriptorImageInfo::default()
                    .image_view(output_b.view)
                    .image_layout(vk::ImageLayout::GENERAL)];
                let overlay_writes = [
                    vk::WriteDescriptorSet::default()
                        .dst_set(overlay_set)
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&frame_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(overlay_set)
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&ui_info),
                    vk::WriteDescriptorSet::default()
                        .dst_set(overlay_set)
                        .dst_binding(2)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&out_b_info),
                ];
                // SAFETY: slot's fence was waited and all resources stay alive.
                unsafe {
                    device.update_descriptor_sets(&overlay_writes, &[]);
                }
                self.overlay_bound[slot_idx] = overlay_key;
            }
            let overlay_push = OverlayPush {
                frame_size: [dst_w, dst_h],
                panel_origin: [overlay.panel_origin.0, overlay.panel_origin.1],
                panel_size: [PANEL_W as f32, PANEL_H as f32],
                alpha: overlay.alpha,
                corner_radius: PANEL_CORNER_RADIUS,
                flags: (if swap_rb { FLAG_OVERLAY_SWAP_RB } else { 0 })
                    | (if preserve_alpha {
                        FLAG_OVERLAY_PRESERVE_ALPHA
                    } else {
                        0
                    }),
                inv_tex_w: 1.0 / output_a.width.max(1) as f32,
                inv_tex_h: 1.0 / output_a.height.max(1) as f32,
                pad2: 0.0,
            };

            // SAFETY: slot's fence was waited and all resources stay alive.
            unsafe {
                image_barriers(
                    device,
                    command_buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    &[
                        (
                            output_a.image,
                            vk::AccessFlags::SHADER_WRITE,
                            vk::AccessFlags::SHADER_READ,
                        ),
                        (
                            output_b.image,
                            vk::AccessFlags::empty(),
                            vk::AccessFlags::SHADER_WRITE,
                        ),
                    ],
                );
                device.cmd_bind_pipeline(
                    command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    self.overlay_pipeline,
                );
                device.cmd_bind_descriptor_sets(
                    command_buffer,
                    vk::PipelineBindPoint::COMPUTE,
                    self.overlay_layout,
                    0,
                    &[overlay_set],
                    &[],
                );
                device.cmd_push_constants(
                    command_buffer,
                    self.overlay_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_bytes(&overlay_push),
                );
                device.cmd_dispatch(command_buffer, gx, gy, 1);
            }
            output_b.image
        } else {
            output_a.image
        };

        // SAFETY: make compute writes visible to the subsequent swapchain copy/blit.
        unsafe {
            image_barriers(
                device,
                command_buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                &[(
                    final_image,
                    vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                )],
            );
        }

        let format = if direct_copy {
            swapchain_format
        } else {
            vk::Format::R8G8B8A8_UNORM
        };
        Ok(Some(PostOutput {
            image: final_image,
            format,
            direct_copy,
        }))
    }
}

impl Drop for PostProcessor {
    fn drop(&mut self) {
        self.forget_targets();
        if let Some(img) = self.ui_image.take() {
            self.gpu.destroy_image(img);
        }
        for buf in self.ui_staging.drain(..) {
            self.gpu.destroy_buffer(buf);
        }
        let device = &self.gpu.device;
        // SAFETY: owning swapchain has idled before dropping.
        unsafe {
            device.destroy_pipeline(self.resolve_pipeline, None);
            device.destroy_pipeline_layout(self.resolve_layout, None);
            device.destroy_pipeline(self.rcas_pipeline, None);
            device.destroy_pipeline_layout(self.rcas_layout, None);
            device.destroy_pipeline(self.overlay_pipeline, None);
            device.destroy_pipeline_layout(self.overlay_layout, None);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_sampler(self.sampler, None);
        }
    }
}

fn create_compute_pipeline(
    gpu: &Gpu,
    set_layout: vk::DescriptorSetLayout,
    push_size: u32,
    spv_bytes: &[u8],
    name: &str,
) -> Result<(vk::PipelineLayout, vk::Pipeline), String> {
    let device = &gpu.device;
    let push = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .size(push_size)];
    let set_layouts = [set_layout];
    let layout_info = vk::PipelineLayoutCreateInfo::default()
        .set_layouts(&set_layouts)
        .push_constant_ranges(&push);
    // SAFETY: well-formed create info on this live device.
    let layout = unsafe { device.create_pipeline_layout(&layout_info, None) }
        .map_err(|error| format!("{name} vkCreatePipelineLayout failed: {error:?}"))?;
    let layout_guard = gpu::Guard::new(layout, |l| unsafe {
        device.destroy_pipeline_layout(l, None)
    });

    let words = spv_words(spv_bytes);
    let module = gpu.create_shader_module(&words, name)?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(c"main");
    let info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(*layout_guard);
    // SAFETY: borrowed structs live across the call.
    let created = unsafe { device.create_compute_pipelines(gpu.pipeline_cache(), &[info], None) };
    // SAFETY: pipeline no longer references the shader module.
    unsafe { device.destroy_shader_module(module, None) };
    let pipeline = created
        .map_err(|(_, error)| format!("{name} vkCreateComputePipelines failed: {error:?}"))?[0];
    Ok((layout_guard.take(), pipeline))
}

unsafe fn image_barriers<const N: usize>(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    from: vk::PipelineStageFlags,
    to: vk::PipelineStageFlags,
    images: &[(vk::Image, vk::AccessFlags, vk::AccessFlags); N],
) {
    let barriers = images.map(|(image, src_access, dst_access)| {
        vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::GENERAL)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(src_access)
            .dst_access_mask(dst_access)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
    });
    // SAFETY: caller guarantees valid recording command buffer and GENERAL images.
    unsafe {
        device.cmd_pipeline_barrier(
            command_buffer,
            from,
            to,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &barriers,
        );
    }
}
