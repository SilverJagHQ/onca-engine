use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk::Handle;

use super::*;

pub(crate) struct SamplerState {
    pub argument: crate::argument::Token,
    pub gpu: &'static Gpu,
    pub sampler: vk::Sampler,
    active_sampler: AtomicU64,
    rtx_generation: AtomicU64,
    applied_rtx_key: AtomicU64,
    retired_samplers: Mutex<Vec<vk::Sampler>>,
    descriptor: SamplerDescriptor,
    /// This sampler with other LOD clamps, by the clamps' bits: what the
    /// `lodMinClamp:lodMaxClamp:` setters bound it with, each owned.
    clamped: Mutex<Vec<([u32; 2], usize)>>,
}

fn rtx_sampler_key(gpu: &Gpu, descriptor: &SamplerDescriptor) -> u64 {
    let device_max_af = gpu.limits.max_sampler_anisotropy.max(1.0);
    let cfg = crate::rtx::config();
    let forced_af = cfg.anisotropy();
    let af = if gpu.sampler_anisotropy && forced_af >= 2 {
        (descriptor.max_anisotropy.max(u64::from(forced_af)) as f32).min(device_max_af)
    } else {
        (descriptor.max_anisotropy.clamp(1, 16) as f32).min(device_max_af)
    };
    let bias = cfg.effective_lod_bias(gpu.limits.max_sampler_lod_bias);
    let trilinear_upgrade = u64::from(
        forced_af >= 2
            && descriptor.min_filter == 1
            && descriptor.mag_filter == 1
            && descriptor.mip_filter == 1,
    );
    (u64::from(af.to_bits()) << 32) ^ (u64::from(bias.to_bits()) ^ (trilinear_upgrade << 63))
}

impl SamplerState {
    pub(crate) fn current_handle(&self) -> vk::Sampler {
        let current_gen = crate::rtx::config().sampler_generation();
        if self.rtx_generation.load(Ordering::Relaxed) == current_gen {
            return vk::Sampler::from_raw(self.active_sampler.load(Ordering::Relaxed));
        }
        let color_mipmapped = self.descriptor.normalized_coordinates
            && self.descriptor.mip_filter != 0
            && self.descriptor.compare_function == 0;
        if !color_mipmapped {
            self.rtx_generation.store(current_gen, Ordering::Relaxed);
            return vk::Sampler::from_raw(self.active_sampler.load(Ordering::Relaxed));
        }
        let desired_key = rtx_sampler_key(self.gpu, &self.descriptor);
        if self.applied_rtx_key.load(Ordering::Relaxed) == desired_key {
            self.rtx_generation.store(current_gen, Ordering::Relaxed);
            return vk::Sampler::from_raw(self.active_sampler.load(Ordering::Relaxed));
        }
        let mut retired = self
            .retired_samplers
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if self.rtx_generation.load(Ordering::Acquire) == current_gen {
            return vk::Sampler::from_raw(self.active_sampler.load(Ordering::Acquire));
        }
        let desired_key = rtx_sampler_key(self.gpu, &self.descriptor);
        if self.applied_rtx_key.load(Ordering::Acquire) == desired_key {
            self.rtx_generation.store(current_gen, Ordering::Release);
            return vk::Sampler::from_raw(self.active_sampler.load(Ordering::Acquire));
        }
        if let Some(fresh) = create(self.gpu, &self.descriptor) {
            let old =
                vk::Sampler::from_raw(self.active_sampler.swap(fresh.as_raw(), Ordering::AcqRel));
            if old != vk::Sampler::null() {
                retired.push(old);
            }
            self.applied_rtx_key.store(desired_key, Ordering::Release);
            self.rtx_generation.store(current_gen, Ordering::Release);
            fresh
        } else {
            self.rtx_generation.store(current_gen, Ordering::Release);
            vk::Sampler::from_raw(self.active_sampler.load(Ordering::Acquire))
        }
    }

    /// `receiver`, whose state this is, with its LOD range replaced. Nil when
    /// the device cannot make one.
    pub(crate) fn with_clamps(&self, receiver: Id, min: f32, max: f32) -> Id {
        let own = &self.descriptor;
        if own.lod_min_clamp == min && own.lod_max_clamp == max {
            return receiver;
        }
        let key = [min.to_bits(), max.to_bits()];
        let mut clamped = self.clamped.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, made)) = clamped.iter().find(|(clamps, _)| *clamps == key) {
            return *made as Id;
        }
        let made = new_sampler(
            self.gpu,
            &SamplerDescriptor {
                lod_min_clamp: min,
                lod_max_clamp: max,
                ..*own
            },
        );
        if !made.is_null() {
            clamped.push((key, made as usize));
        }
        made
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SamplerDescriptor {
    pub support_argument_buffers: bool,
    pub min_filter: u64,
    pub mag_filter: u64,
    pub mip_filter: u64,
    pub address: [u64; 3],
    pub max_anisotropy: u64,
    pub compare_function: u64,
    pub lod_min_clamp: f32,
    pub lod_max_clamp: f32,
    pub normalized_coordinates: bool,
    pub border_color: u64,
}

pub(crate) fn filter(metal: u64) -> vk::Filter {
    match metal {
        1 => vk::Filter::LINEAR,
        _ => vk::Filter::NEAREST,
    }
}

pub(super) fn mip_mode(metal: u64) -> vk::SamplerMipmapMode {
    match metal {
        2 => vk::SamplerMipmapMode::LINEAR,
        _ => vk::SamplerMipmapMode::NEAREST,
    }
}

pub(super) fn address_mode(metal: u64) -> vk::SamplerAddressMode {
    match metal {
        1 => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        2 => vk::SamplerAddressMode::REPEAT,
        3 => vk::SamplerAddressMode::MIRRORED_REPEAT,
        // MTLSamplerAddressModeClampToZero has no Vulkan address mode; a
        // transparent-black border is the same result for a colour texture.
        4 | 5 => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        _ => vk::SamplerAddressMode::CLAMP_TO_EDGE,
    }
}

pub(crate) fn compare_op(metal: u64) -> vk::CompareOp {
    match metal {
        0 => vk::CompareOp::NEVER,
        1 => vk::CompareOp::LESS,
        2 => vk::CompareOp::EQUAL,
        3 => vk::CompareOp::LESS_OR_EQUAL,
        4 => vk::CompareOp::GREATER,
        5 => vk::CompareOp::NOT_EQUAL,
        6 => vk::CompareOp::GREATER_OR_EQUAL,
        _ => vk::CompareOp::ALWAYS,
    }
}

pub(crate) fn new_sampler(gpu: &'static Gpu, descriptor: &SamplerDescriptor) -> Id {
    let rtx_gen = crate::rtx::config().sampler_generation();
    let applied_key = rtx_sampler_key(gpu, descriptor);
    match create(gpu, descriptor) {
        Some(sampler) => object::make(
            c"RosemaryMTLSamplerState",
            SamplerState {
                gpu,
                sampler,
                active_sampler: AtomicU64::new(sampler.as_raw()),
                rtx_generation: AtomicU64::new(rtx_gen),
                applied_rtx_key: AtomicU64::new(applied_key),
                retired_samplers: Mutex::default(),
                argument: Default::default(),
                descriptor: *descriptor,
                clamped: Mutex::default(),
            },
        ),
        None => std::ptr::null_mut(),
    }
}

/// The sampler a shader's `constexpr sampler` describes, made on first use.
/// Null when the device cannot make it, which binds as an unbound sampler.
pub(crate) fn inline(gpu: &Gpu, sampler: &metal_translate::ir::InlineSampler) -> vk::Sampler {
    let mut made = gpu
        .inline_samplers
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    *made.entry(*sampler).or_insert_with(|| {
        let descriptor = SamplerDescriptor {
            support_argument_buffers: false,
            min_filter: sampler.min_filter.into(),
            mag_filter: sampler.mag_filter.into(),
            mip_filter: sampler.mip_filter.into(),
            address: sampler.address.map(u64::from),
            max_anisotropy: sampler.max_anisotropy.into(),
            compare_function: sampler.compare_function.into(),
            lod_min_clamp: f32::from_bits(sampler.lod_min_clamp),
            lod_max_clamp: f32::from_bits(sampler.lod_max_clamp),
            normalized_coordinates: sampler.normalized_coordinates,
            border_color: sampler.border_color.into(),
        };
        create(gpu, &descriptor).unwrap_or(vk::Sampler::null())
    })
}

fn create(gpu: &Gpu, descriptor: &SamplerDescriptor) -> Option<vk::Sampler> {
    let border = match descriptor.border_color {
        1 => vk::BorderColor::FLOAT_OPAQUE_BLACK,
        2 => vk::BorderColor::FLOAT_OPAQUE_WHITE,
        _ => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
    };
    let device_max_af = gpu.limits.max_sampler_anisotropy.max(1.0);
    let color_mipmapped = descriptor.normalized_coordinates
        && descriptor.mip_filter != 0
        && descriptor.compare_function == 0;
    let (anisotropy_enable, max_anisotropy, mip_lod_bias, mipmap_mode) = if color_mipmapped {
        // FIXME (ACCURACY): rtx-ultra forces higher anisotropy, trilinear mip
        // blending on linear samplers, and negative LOD bias on mipmapped color
        // samplers for crisp oblique textures while leaving shadows/UI/LUTs intact.
        let cfg = crate::rtx::config();
        let forced_af = cfg.anisotropy();
        let af = if gpu.sampler_anisotropy && forced_af >= 2 {
            (descriptor.max_anisotropy.max(u64::from(forced_af)) as f32).min(device_max_af)
        } else {
            (descriptor.max_anisotropy.clamp(1, 16) as f32).min(device_max_af)
        };
        let bias = cfg.effective_lod_bias(gpu.limits.max_sampler_lod_bias);
        let mip = if forced_af >= 2
            && descriptor.min_filter == 1
            && descriptor.mag_filter == 1
            && descriptor.mip_filter == 1
        {
            vk::SamplerMipmapMode::LINEAR
        } else {
            mip_mode(descriptor.mip_filter)
        };
        (gpu.sampler_anisotropy && af > 1.0, af, bias, mip)
    } else {
        let af = (descriptor.max_anisotropy.clamp(1, 16) as f32).min(device_max_af);
        (
            gpu.sampler_anisotropy && af > 1.0,
            af,
            0.0,
            mip_mode(descriptor.mip_filter),
        )
    };
    let address = descriptor.address.map(address_mode);
    // Mirror-clamp is the one Metal wrap mode Vulkan makes conditional, and
    // no other mode is close enough to stand in for it: clamping instead
    // would mirror nothing and repeating would not clamp.
    if !gpu.sampler_mirror_clamp_to_edge
        && address.contains(&vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE)
    {
        gpu::trace_once(
            "rejecting a sampler using MTLSamplerAddressModeMirrorClampToEdge: the Vulkan \
             device has neither the samplerMirrorClampToEdge feature nor \
             VK_KHR_sampler_mirror_clamp_to_edge",
        );
        return None;
    }
    // Vulkan's unnormalized coordinates sample level zero only, and say so
    // with a zero LOD range.
    let (min_lod, max_lod) = match descriptor.normalized_coordinates {
        false => (0.0, 0.0),
        // Metal's "not mipmapped" samples level zero whatever the texture
        // has; Vulkan spells that as a zero LOD clamp.
        true if descriptor.mip_filter == 0 => (descriptor.lod_min_clamp, 0.25),
        true => (descriptor.lod_min_clamp, descriptor.lod_max_clamp),
    };
    let info = vk::SamplerCreateInfo::default()
        .mag_filter(filter(descriptor.mag_filter))
        .min_filter(filter(descriptor.min_filter))
        .mipmap_mode(mipmap_mode)
        .address_mode_u(address[0])
        .address_mode_v(address[1])
        .address_mode_w(address[2])
        .mip_lod_bias(mip_lod_bias)
        .anisotropy_enable(anisotropy_enable)
        .max_anisotropy(max_anisotropy)
        .compare_enable(descriptor.compare_function != 0)
        .compare_op(compare_op(descriptor.compare_function))
        .min_lod(min_lod)
        .max_lod(max_lod)
        .border_color(border)
        .unnormalized_coordinates(!descriptor.normalized_coordinates);
    // SAFETY: a well-formed create info on this live device.
    match unsafe { gpu.device.create_sampler(&info, None) } {
        Ok(sampler) => Some(sampler),
        Err(error) => {
            gpu::trace(format!("vkCreateSampler failed with {error:?}"));
            None
        }
    }
}

pub(super) unsafe extern "C" fn sampler_descriptor_init(receiver: Id, _sel: Sel) -> Id {
    // SAFETY: a freshly allocated sampler descriptor.
    *unsafe { object::body::<SamplerDescriptor>(receiver) } = SamplerDescriptor::default();
    receiver
}

pub(super) unsafe extern "C" fn supports_arguments(receiver: Id, _: Sel) -> bool {
    unsafe { object::body_ref::<SamplerDescriptor>(receiver) }.support_argument_buffers
}

pub(super) unsafe extern "C" fn set_support_arguments(receiver: Id, _: Sel, value: bool) {
    unsafe { object::body::<SamplerDescriptor>(receiver) }.support_argument_buffers = value;
}

pub(super) unsafe extern "C" fn set_sampler_value(receiver: Id, sel: Sel, value: u64) {
    // SAFETY: a sampler descriptor of this crate's.
    let descriptor = unsafe { object::body::<SamplerDescriptor>(receiver) };
    // SAFETY: a selector the runtime owns.
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"setMinFilter:" => descriptor.min_filter = value,
        b"setMagFilter:" => descriptor.mag_filter = value,
        b"setMipFilter:" => descriptor.mip_filter = value,
        b"setSAddressMode:" => descriptor.address[0] = value,
        b"setTAddressMode:" => descriptor.address[1] = value,
        b"setRAddressMode:" => descriptor.address[2] = value,
        b"setMaxAnisotropy:" => descriptor.max_anisotropy = value,
        b"setCompareFunction:" => descriptor.compare_function = value,
        b"setBorderColor:" => descriptor.border_color = value,
        b"setNormalizedCoordinates:" => descriptor.normalized_coordinates = value & 0xff != 0,
        _ => unreachable!("only registered sampler setters reach this method"),
    }
}

pub(super) unsafe extern "C" fn set_sampler_clamp(receiver: Id, sel: Sel, value: f32) {
    // SAFETY: a sampler descriptor of this crate's.
    let descriptor = unsafe { object::body::<SamplerDescriptor>(receiver) };
    // SAFETY: a selector the runtime owns.
    match unsafe { std::ffi::CStr::from_ptr(sel) }.to_bytes() {
        b"setLodMinClamp:" => descriptor.lod_min_clamp = value,
        b"setLodMaxClamp:" => descriptor.lod_max_clamp = value,
        _ => unreachable!("only registered clamp setters reach this method"),
    }
}

/// `-[MTLSamplerState dealloc]`.
///
/// An encoder which bound this sampler retained it, and releases it when its
/// submission retires, so the last reference to go is never one the device is
/// still reading.
pub(super) unsafe extern "C" fn sampler_state_dealloc(receiver: Id, _sel: Sel) {
    // SAFETY: a sampler state of this crate's.
    unsafe { object::body_ref::<SamplerState>(receiver) }
        .argument
        .unregister();
    let state = unsafe { object::body::<SamplerState>(receiver) };
    let clamped = std::mem::take(&mut state.clamped);
    for (_, made) in clamped.into_inner().unwrap_or_else(|e| e.into_inner()) {
        objc::arc::release(made as Id);
    }
    if !leaking() {
        let active = vk::Sampler::from_raw(
            state
                .active_sampler
                .swap(vk::Sampler::null().as_raw(), Ordering::AcqRel),
        );
        state.sampler = vk::Sampler::null();
        let retired = std::mem::take(&mut state.retired_samplers)
            .into_inner()
            .unwrap_or_else(|e| e.into_inner());
        // SAFETY: the last reference is gone, so nothing can bind them again.
        unsafe {
            if active != vk::Sampler::null() {
                state.gpu.device.destroy_sampler(active, None);
            }
            for sampler in retired {
                if sampler != vk::Sampler::null() && sampler != active {
                    state.gpu.device.destroy_sampler(sampler, None);
                }
            }
        };
    }
    objc::arc::finalize(receiver);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mirror_clamp_to_edge_is_the_conditional_address_mode() {
        // The rejection in `new_sampler` recognises the mode by this value,
        // so the two must agree on which Metal wrap needs the feature.
        assert_eq!(
            address_mode(1),
            vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE
        );
        for metal in [0, 2, 3, 4, 5, 6] {
            assert_ne!(
                address_mode(metal),
                vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE
            );
        }
    }
}
