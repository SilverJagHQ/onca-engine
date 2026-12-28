use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

use ash::vk;

use crate::gpu;

pub(crate) const DEFAULT_ANISOTROPY: u32 = 16;
pub(crate) const DEFAULT_LOD_BIAS: f32 = -0.75;
pub(crate) const MIN_RENDER_SCALE: f32 = 0.50;
pub(crate) const MAX_RENDER_SCALE: f32 = 2.00;
pub(crate) const DEFAULT_RENDER_SCALE: f32 = 1.0;
pub(crate) const DEFAULT_UPSCALER_MODE: UpscalerMode = UpscalerMode::Fsr1;
pub(crate) const DEFAULT_DOWNSAMPLE_MODE: DownsampleMode = DownsampleMode::Lanczos2;
pub(crate) const DEFAULT_AUTO_SCALE: bool = false;
pub(crate) const DEFAULT_DRS_TARGET_FPS: u32 = 120;
pub(crate) const DEFAULT_RCAS_STRENGTH: f32 = 0.35;
pub(crate) const DEFAULT_POST_AA: bool = false;
pub(crate) const DEFAULT_SPLIT_POSITION: f32 = 0.5;
pub(crate) const DEFAULT_GTAO_ENABLED: bool = true;
pub(crate) const DEFAULT_GTAO_INTENSITY: f32 = 1.0;
pub(crate) const DEFAULT_GTAO_RADIUS: f32 = 1.8;
pub(crate) const DEFAULT_TONEMAP_MODE: ToneMapMode = ToneMapMode::AgX;
pub(crate) const DEFAULT_EXPOSURE: f32 = 0.0;
pub(crate) const DEFAULT_CONTRAST: f32 = 1.0;
pub(crate) const DEFAULT_VIBRANCE: f32 = 0.0;
pub(crate) const DEFAULT_DEBAND_GRAIN: f32 = 0.0;
pub(crate) const DEFAULT_WINDOW_CORNERS: bool = false;

const MAX_ABS_LOD_BIAS: f32 = 4.0;
const MAX_ANISOTROPY: u32 = 16;
const MAX_FPS_LIMIT: u32 = 1000;
const MIN_DRS_TARGET_FPS: u32 = 30;
const MAX_DRS_TARGET_FPS: u32 = 360;
const DRS_MIN_SAMPLES: usize = 30;
const DRS_DOWN_COOLDOWN: Duration = Duration::from_millis(1500);
const DRS_UP_COOLDOWN: Duration = Duration::from_millis(3000);
const DRS_DOWN_BUDGET_RATIO: f32 = 1.08;
const DRS_UP_BUDGET_RATIO: f32 = 0.85;
const DRS_STEP: f32 = 0.05;
const LATENCY_SLEEP_WAIT_TIMEOUT_NS: u64 = 100_000_000;
const FALLBACK_SPIN_MARGIN: Duration = Duration::from_micros(500);
const UNAPPLIED_GENERATION: u64 = u64::MAX;
pub(crate) const TELEMETRY_HISTORY: usize = 120;

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ReflexMode {
    Off = 0,
    On = 1,
    Boost = 2,
}

impl ReflexMode {
    fn from_u8(raw: u8) -> Self {
        match raw {
            0 => Self::Off,
            1 => Self::On,
            _ => Self::Boost,
        }
    }

    fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "disabled" => Some(Self::Off),
            "1" | "on" | "true" | "enabled" => Some(Self::On),
            "2" | "boost" | "ultra" => Some(Self::Boost),
            _ => None,
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::Boost => "boost",
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PresentModeOverride {
    Auto = 0,
    Immediate = 1,
    Mailbox = 2,
    Fifo = 3,
    FifoRelaxed = 4,
}

impl PresentModeOverride {
    fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Immediate,
            2 => Self::Mailbox,
            3 => Self::Fifo,
            4 => Self::FifoRelaxed,
            _ => Self::Auto,
        }
    }

    fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" | "default" => Some(Self::Auto),
            "immediate" => Some(Self::Immediate),
            "mailbox" => Some(Self::Mailbox),
            "fifo" => Some(Self::Fifo),
            "fifo_relaxed" => Some(Self::FifoRelaxed),
            _ => None,
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Immediate => "immediate",
            Self::Mailbox => "mailbox",
            Self::Fifo => "fifo",
            Self::FifoRelaxed => "fifo_relaxed",
        }
    }

    pub(crate) fn as_vk(self) -> Option<vk::PresentModeKHR> {
        match self {
            Self::Auto => None,
            Self::Immediate => Some(vk::PresentModeKHR::IMMEDIATE),
            Self::Mailbox => Some(vk::PresentModeKHR::MAILBOX),
            Self::Fifo => Some(vk::PresentModeKHR::FIFO),
            Self::FifoRelaxed => Some(vk::PresentModeKHR::FIFO_RELAXED),
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ToneMapMode {
    Off = 0,
    AgX = 1,
    AgxPunchy = 2,
}

impl ToneMapMode {
    fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::AgX,
            2 => Self::AgxPunchy,
            _ => Self::Off,
        }
    }

    fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "none" | "disabled" => Some(Self::Off),
            "1" | "agx" | "on" | "true" | "default" => Some(Self::AgX),
            "2" | "punchy" | "agx_punchy" | "agx-punchy" | "agx punchy" => Some(Self::AgxPunchy),
            _ => None,
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::AgX => "agx",
            Self::AgxPunchy => "agx_punchy",
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum UpscalerMode {
    Fsr1 = 0,
    Sgsr1 = 1,
    CatmullRom = 2,
}

impl UpscalerMode {
    fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Sgsr1,
            2 => Self::CatmullRom,
            _ => Self::Fsr1,
        }
    }

    pub(crate) fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "fsr1" | "fsr" | "easu" => Some(Self::Fsr1),
            "1" | "sgsr1" | "sgsr" | "gsr" | "snapdragon" => Some(Self::Sgsr1),
            "2" | "catmull_rom" | "catmull-rom" | "catmull" | "cubic" => Some(Self::CatmullRom),
            _ => None,
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Fsr1 => "fsr1",
            Self::Sgsr1 => "sgsr1",
            Self::CatmullRom => "catmull_rom",
        }
    }

    pub(crate) fn short_badge(self) -> &'static str {
        match self {
            Self::Fsr1 => "FSR",
            Self::Sgsr1 => "SGSR",
            Self::CatmullRom => "CATM",
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum DownsampleMode {
    Lanczos2 = 0,
    Mitchell = 1,
}

impl DownsampleMode {
    fn from_u8(raw: u8) -> Self {
        match raw {
            1 => Self::Mitchell,
            _ => Self::Lanczos2,
        }
    }

    pub(crate) fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "0" | "lanczos2" | "lanczos" => Some(Self::Lanczos2),
            "1" | "mitchell" | "mitchell_netravali" | "mitchell-netravali" | "soft" => {
                Some(Self::Mitchell)
            }
            _ => None,
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Lanczos2 => "lanczos2",
            Self::Mitchell => "mitchell",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum OncaPreset {
    CinemaSsaa,
    UltraQuality,
    BalancedVisuals,
    CompetitiveLowLatency,
    FsrQuality,
    SgsrPerformance,
    Handheld60,
    UltraPerformance,
}

impl OncaPreset {
    pub(crate) const ALL: [Self; 8] = [
        Self::CinemaSsaa,
        Self::UltraQuality,
        Self::BalancedVisuals,
        Self::CompetitiveLowLatency,
        Self::FsrQuality,
        Self::SgsrPerformance,
        Self::Handheld60,
        Self::UltraPerformance,
    ];

    pub(crate) fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "cinema_ssaa" | "cinema-ssaa" | "cinema" => Some(Self::CinemaSsaa),
            "ultra_quality" | "ultra-quality" | "rtx_ultra" | "rtx-ultra" | "ultra" => {
                Some(Self::UltraQuality)
            }
            "balanced_visuals" | "balanced-visuals" | "balanced" => Some(Self::BalancedVisuals),
            "competitive_low_latency"
            | "competitive-low-latency"
            | "competitive"
            | "competitive_165" => Some(Self::CompetitiveLowLatency),
            "fsr_quality" | "fsr-quality" | "fsr" => Some(Self::FsrQuality),
            "sgsr_performance" | "sgsr-performance" | "sgsr" | "laptop_igpu" => {
                Some(Self::SgsrPerformance)
            }
            "handheld_60hz" | "handheld-60hz" | "handheld" | "handheld60" => Some(Self::Handheld60),
            "ultra_performance" | "ultra-performance" | "ultra_perf" => {
                Some(Self::UltraPerformance)
            }
            _ => None,
        }
    }

    pub(crate) fn short_label(self) -> &'static str {
        match self {
            Self::CinemaSsaa => "Cinema 2.0x",
            Self::UltraQuality => "Ultra 1.5x",
            Self::BalancedVisuals => "Balanced",
            Self::CompetitiveLowLatency => "Competitive",
            Self::FsrQuality => "FSR Quality",
            Self::SgsrPerformance => "SGSR Perf",
            Self::Handheld60 => "Handheld 60",
            Self::UltraPerformance => "Ultra Perf",
        }
    }

    fn apply_to(self, values: &mut ConfigValues) {
        values.auto_scale = false;
        values.vibrance = 0.0;
        values.deband_grain = 0.0;
        values.exposure = 0.0;
        values.contrast = 1.0;
        match self {
            Self::CinemaSsaa => {
                values.render_scale = 2.00;
                values.downsample_mode = DownsampleMode::Lanczos2;
                values.upscaler_mode = UpscalerMode::Fsr1;
                values.rcas_strength = 0.25;
                values.post_aa = false;
                values.gtao_enabled = true;
                values.gtao_intensity = 1.0;
                values.gtao_radius = 1.8;
                values.tonemap_mode = ToneMapMode::AgxPunchy;
                values.anisotropy = 16;
                values.lod_bias = -0.75;
                values.reflex_mode = ReflexMode::Boost;
                values.fps_limit = 0;
                values.present_mode = PresentModeOverride::Auto;
            }
            Self::UltraQuality => {
                values.render_scale = 1.50;
                values.downsample_mode = DownsampleMode::Lanczos2;
                values.upscaler_mode = UpscalerMode::Fsr1;
                values.rcas_strength = 0.35;
                values.post_aa = false;
                values.gtao_enabled = true;
                values.gtao_intensity = 1.0;
                values.gtao_radius = 1.8;
                values.tonemap_mode = ToneMapMode::AgxPunchy;
                values.anisotropy = 16;
                values.lod_bias = -0.75;
                values.reflex_mode = ReflexMode::Boost;
                values.fps_limit = 0;
                values.present_mode = PresentModeOverride::Auto;
            }
            Self::BalancedVisuals => {
                values.render_scale = 1.00;
                values.downsample_mode = DownsampleMode::Lanczos2;
                values.upscaler_mode = UpscalerMode::Fsr1;
                values.rcas_strength = 0.35;
                values.post_aa = true;
                values.gtao_enabled = true;
                values.gtao_intensity = 0.95;
                values.gtao_radius = 1.7;
                values.tonemap_mode = ToneMapMode::AgX;
                values.anisotropy = 16;
                values.lod_bias = -0.50;
                values.reflex_mode = ReflexMode::On;
                values.fps_limit = 0;
                values.present_mode = PresentModeOverride::Auto;
            }
            Self::CompetitiveLowLatency => {
                values.render_scale = 1.00;
                values.downsample_mode = DownsampleMode::Lanczos2;
                values.upscaler_mode = UpscalerMode::Fsr1;
                values.rcas_strength = 0.20;
                values.post_aa = false;
                values.gtao_enabled = false;
                values.gtao_intensity = 1.0;
                values.gtao_radius = 1.8;
                values.tonemap_mode = ToneMapMode::Off;
                values.anisotropy = 16;
                values.lod_bias = -0.50;
                values.reflex_mode = ReflexMode::Boost;
                values.fps_limit = 0;
                values.present_mode = PresentModeOverride::Immediate;
            }
            Self::FsrQuality => {
                values.render_scale = 0.67;
                values.upscaler_mode = UpscalerMode::Fsr1;
                values.downsample_mode = DownsampleMode::Lanczos2;
                values.rcas_strength = 0.40;
                values.post_aa = false;
                values.gtao_enabled = false;
                values.gtao_intensity = 1.0;
                values.gtao_radius = 1.8;
                values.tonemap_mode = ToneMapMode::AgX;
                values.anisotropy = 8;
                values.lod_bias = -0.50;
                values.reflex_mode = ReflexMode::On;
                values.fps_limit = 0;
                values.present_mode = PresentModeOverride::Auto;
            }
            Self::SgsrPerformance => {
                values.render_scale = 0.59;
                values.upscaler_mode = UpscalerMode::Sgsr1;
                values.downsample_mode = DownsampleMode::Lanczos2;
                values.rcas_strength = 0.45;
                values.post_aa = false;
                values.gtao_enabled = false;
                values.gtao_intensity = 1.0;
                values.gtao_radius = 1.8;
                values.tonemap_mode = ToneMapMode::Off;
                values.anisotropy = 4;
                values.lod_bias = -0.50;
                values.reflex_mode = ReflexMode::On;
                values.fps_limit = 0;
                values.present_mode = PresentModeOverride::Auto;
            }
            Self::Handheld60 => {
                values.render_scale = 0.67;
                values.upscaler_mode = UpscalerMode::Sgsr1;
                values.downsample_mode = DownsampleMode::Lanczos2;
                values.rcas_strength = 0.35;
                values.post_aa = false;
                values.gtao_enabled = false;
                values.gtao_intensity = 1.0;
                values.gtao_radius = 1.8;
                values.tonemap_mode = ToneMapMode::Off;
                values.anisotropy = 4;
                values.lod_bias = -0.35;
                values.reflex_mode = ReflexMode::On;
                values.fps_limit = 60;
                values.present_mode = PresentModeOverride::Fifo;
            }
            Self::UltraPerformance => {
                values.render_scale = 0.50;
                values.upscaler_mode = UpscalerMode::Sgsr1;
                values.downsample_mode = DownsampleMode::Lanczos2;
                values.rcas_strength = 0.55;
                values.post_aa = false;
                values.gtao_enabled = false;
                values.gtao_intensity = 1.0;
                values.gtao_radius = 1.8;
                values.tonemap_mode = ToneMapMode::Off;
                values.anisotropy = 4;
                values.lod_bias = -0.50;
                values.reflex_mode = ReflexMode::On;
                values.fps_limit = 0;
                values.present_mode = PresentModeOverride::Auto;
            }
        }
    }
}

fn snap_render_scale(scale: f32) -> f32 {
    if scale.is_finite() {
        (scale.clamp(MIN_RENDER_SCALE, MAX_RENDER_SCALE) * 100.0).round() / 100.0
    } else {
        DEFAULT_RENDER_SCALE
    }
}

#[derive(Clone, Copy, Debug)]
struct ConfigValues {
    render_scale: f32,
    upscaler_mode: UpscalerMode,
    downsample_mode: DownsampleMode,
    auto_scale: bool,
    drs_target_fps: u32,
    rcas_strength: f32,
    post_aa: bool,
    gtao_enabled: bool,
    gtao_intensity: f32,
    gtao_radius: f32,
    tonemap_mode: ToneMapMode,
    exposure: f32,
    contrast: f32,
    vibrance: f32,
    deband_grain: f32,
    anisotropy: u32,
    lod_bias: f32,
    reflex_mode: ReflexMode,
    fps_limit: u32,
    present_mode: PresentModeOverride,
    split_compare: bool,
    split_position: f32,
    window_corners: bool,
}

impl Default for ConfigValues {
    fn default() -> Self {
        Self {
            render_scale: DEFAULT_RENDER_SCALE,
            upscaler_mode: DEFAULT_UPSCALER_MODE,
            downsample_mode: DEFAULT_DOWNSAMPLE_MODE,
            auto_scale: DEFAULT_AUTO_SCALE,
            drs_target_fps: DEFAULT_DRS_TARGET_FPS,
            rcas_strength: DEFAULT_RCAS_STRENGTH,
            post_aa: DEFAULT_POST_AA,
            gtao_enabled: DEFAULT_GTAO_ENABLED,
            gtao_intensity: DEFAULT_GTAO_INTENSITY,
            gtao_radius: DEFAULT_GTAO_RADIUS,
            tonemap_mode: DEFAULT_TONEMAP_MODE,
            exposure: DEFAULT_EXPOSURE,
            contrast: DEFAULT_CONTRAST,
            vibrance: DEFAULT_VIBRANCE,
            deband_grain: DEFAULT_DEBAND_GRAIN,
            anisotropy: DEFAULT_ANISOTROPY,
            lod_bias: DEFAULT_LOD_BIAS,
            reflex_mode: ReflexMode::Boost,
            fps_limit: 0,
            present_mode: PresentModeOverride::Auto,
            split_compare: false,
            split_position: DEFAULT_SPLIT_POSITION,
            window_corners: DEFAULT_WINDOW_CORNERS,
        }
    }
}

pub(crate) struct RtxConfig {
    anisotropy: AtomicU32,
    lod_bias_bits: AtomicU32,
    render_scale_bits: AtomicU32,
    drs_active_scale_bits: AtomicU32,
    upscaler_mode: AtomicU8,
    downsample_mode: AtomicU8,
    auto_scale: AtomicBool,
    drs_target_fps: AtomicU32,
    rcas_strength_bits: AtomicU32,
    post_aa: AtomicBool,
    gtao_enabled: AtomicBool,
    gtao_intensity_bits: AtomicU32,
    gtao_radius_bits: AtomicU32,
    tonemap_mode: AtomicU8,
    exposure_bits: AtomicU32,
    contrast_bits: AtomicU32,
    vibrance_bits: AtomicU32,
    deband_grain_bits: AtomicU32,
    split_compare: AtomicBool,
    split_position_bits: AtomicU32,
    window_corners: AtomicBool,
    reflex_mode: AtomicU8,
    fps_limit: AtomicU32,
    present_mode: AtomicU8,
    reflex_generation: AtomicU64,
    present_mode_generation: AtomicU64,
    sampler_generation: AtomicU64,
    save_status_at: Mutex<Option<Instant>>,
}

impl RtxConfig {
    fn load() -> Self {
        let mut values = ConfigValues::default();
        if let Some(path) = config_path()
            && let Ok(text) = fs::read_to_string(&path)
        {
            apply_toml(&mut values, &text);
        }
        apply_env(&mut values);
        appkit::rtx_bridge::set_supersample_scale(values.render_scale);
        Self::from_values(values)
    }

    fn from_values(values: ConfigValues) -> Self {
        Self {
            anisotropy: AtomicU32::new(values.anisotropy),
            lod_bias_bits: AtomicU32::new(values.lod_bias.to_bits()),
            render_scale_bits: AtomicU32::new(values.render_scale.to_bits()),
            drs_active_scale_bits: AtomicU32::new(values.render_scale.to_bits()),
            upscaler_mode: AtomicU8::new(values.upscaler_mode as u8),
            downsample_mode: AtomicU8::new(values.downsample_mode as u8),
            auto_scale: AtomicBool::new(values.auto_scale),
            drs_target_fps: AtomicU32::new(values.drs_target_fps),
            rcas_strength_bits: AtomicU32::new(values.rcas_strength.to_bits()),
            post_aa: AtomicBool::new(values.post_aa),
            gtao_enabled: AtomicBool::new(values.gtao_enabled),
            gtao_intensity_bits: AtomicU32::new(values.gtao_intensity.to_bits()),
            gtao_radius_bits: AtomicU32::new(values.gtao_radius.to_bits()),
            tonemap_mode: AtomicU8::new(values.tonemap_mode as u8),
            exposure_bits: AtomicU32::new(values.exposure.to_bits()),
            contrast_bits: AtomicU32::new(values.contrast.to_bits()),
            vibrance_bits: AtomicU32::new(values.vibrance.to_bits()),
            deband_grain_bits: AtomicU32::new(values.deband_grain.to_bits()),
            split_compare: AtomicBool::new(values.split_compare),
            split_position_bits: AtomicU32::new(values.split_position.to_bits()),
            window_corners: AtomicBool::new(values.window_corners),
            reflex_mode: AtomicU8::new(values.reflex_mode as u8),
            fps_limit: AtomicU32::new(values.fps_limit),
            present_mode: AtomicU8::new(values.present_mode as u8),
            reflex_generation: AtomicU64::new(0),
            present_mode_generation: AtomicU64::new(0),
            sampler_generation: AtomicU64::new(0),
            save_status_at: Mutex::new(None),
        }
    }

    fn snapshot(&self) -> ConfigValues {
        ConfigValues {
            render_scale: self.render_scale(),
            upscaler_mode: self.upscaler_mode(),
            downsample_mode: self.downsample_mode(),
            auto_scale: self.auto_scale(),
            drs_target_fps: self.drs_target_fps(),
            rcas_strength: self.rcas_strength(),
            post_aa: self.post_aa(),
            gtao_enabled: self.gtao_enabled(),
            gtao_intensity: self.gtao_intensity(),
            gtao_radius: self.gtao_radius(),
            tonemap_mode: self.tonemap_mode(),
            exposure: self.exposure(),
            contrast: self.contrast(),
            vibrance: self.vibrance(),
            deband_grain: self.deband_grain(),
            anisotropy: self.anisotropy(),
            lod_bias: self.lod_bias(),
            reflex_mode: self.reflex_mode(),
            fps_limit: self.fps_limit(),
            present_mode: self.present_mode(),
            split_compare: self.split_compare(),
            split_position: self.split_position(),
            window_corners: self.window_corners(),
        }
    }

    fn apply_values(&self, v: ConfigValues) {
        self.set_auto_scale(v.auto_scale);
        self.set_drs_target_fps(v.drs_target_fps);
        self.set_render_scale(v.render_scale);
        self.set_upscaler_mode(v.upscaler_mode);
        self.set_downsample_mode(v.downsample_mode);
        self.set_rcas_strength(v.rcas_strength);
        self.set_post_aa(v.post_aa);
        self.set_gtao_enabled(v.gtao_enabled);
        self.set_gtao_intensity(v.gtao_intensity);
        self.set_gtao_radius(v.gtao_radius);
        self.set_tonemap_mode(v.tonemap_mode);
        self.set_exposure(v.exposure);
        self.set_contrast(v.contrast);
        self.set_vibrance(v.vibrance);
        self.set_deband_grain(v.deband_grain);
        self.set_anisotropy(v.anisotropy);
        self.set_lod_bias(v.lod_bias);
        self.set_reflex_mode(v.reflex_mode);
        self.set_fps_limit(v.fps_limit);
        self.set_present_mode(v.present_mode);
        self.set_split_compare(v.split_compare);
        self.set_split_position(v.split_position);
        self.set_window_corners(v.window_corners);
    }

    pub(crate) fn apply_preset(&self, preset: OncaPreset) {
        let mut values = self.snapshot();
        preset.apply_to(&mut values);
        self.apply_values(values);
        self.save();
    }

    pub(crate) fn save(&self) {
        if cfg!(test) {
            return;
        }
        let Some(path) = config_path() else {
            return;
        };
        if let Some(parent) = path.parent()
            && fs::create_dir_all(parent).is_err()
        {
            return;
        }
        let body = format_toml(&self.snapshot());
        let tmp = path.with_extension("toml.tmp");
        if fs::write(&tmp, body).is_ok() && fs::rename(&tmp, &path).is_ok() {
            *self
                .save_status_at
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
        }
    }

    pub(crate) fn recently_saved(&self) -> bool {
        self.save_status_at
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some_and(|at| at.elapsed() < Duration::from_secs(3))
    }

    pub(crate) fn reset_defaults(&self) {
        self.apply_values(ConfigValues::default());
        self.save();
    }

    pub(crate) fn gtao_enabled(&self) -> bool {
        self.gtao_enabled.load(Ordering::Relaxed)
    }

    pub(crate) fn set_gtao_enabled(&self, on: bool) {
        self.gtao_enabled.store(on, Ordering::Relaxed);
    }

    pub(crate) fn gtao_intensity(&self) -> f32 {
        f32::from_bits(self.gtao_intensity_bits.load(Ordering::Relaxed))
    }

    pub(crate) fn set_gtao_intensity(&self, intensity: f32) {
        let clamped = if intensity.is_finite() {
            intensity.clamp(0.0, 2.0)
        } else {
            DEFAULT_GTAO_INTENSITY
        };
        self.gtao_intensity_bits
            .store(clamped.to_bits(), Ordering::Relaxed);
    }

    pub(crate) fn gtao_radius(&self) -> f32 {
        f32::from_bits(self.gtao_radius_bits.load(Ordering::Relaxed))
    }

    pub(crate) fn set_gtao_radius(&self, radius: f32) {
        let clamped = if radius.is_finite() {
            radius.clamp(0.5, 4.0)
        } else {
            DEFAULT_GTAO_RADIUS
        };
        self.gtao_radius_bits
            .store(clamped.to_bits(), Ordering::Relaxed);
    }

    pub(crate) fn tonemap_mode(&self) -> ToneMapMode {
        ToneMapMode::from_u8(self.tonemap_mode.load(Ordering::Relaxed))
    }

    pub(crate) fn set_tonemap_mode(&self, mode: ToneMapMode) {
        self.tonemap_mode.store(mode as u8, Ordering::Relaxed);
    }

    pub(crate) fn exposure(&self) -> f32 {
        f32::from_bits(self.exposure_bits.load(Ordering::Relaxed))
    }

    pub(crate) fn set_exposure(&self, exposure: f32) {
        let clamped = if exposure.is_finite() {
            exposure.clamp(-1.0, 1.0)
        } else {
            DEFAULT_EXPOSURE
        };
        self.exposure_bits
            .store(clamped.to_bits(), Ordering::Relaxed);
    }

    pub(crate) fn contrast(&self) -> f32 {
        f32::from_bits(self.contrast_bits.load(Ordering::Relaxed))
    }

    pub(crate) fn set_contrast(&self, contrast: f32) {
        let clamped = if contrast.is_finite() {
            contrast.clamp(0.8, 1.4)
        } else {
            DEFAULT_CONTRAST
        };
        self.contrast_bits
            .store(clamped.to_bits(), Ordering::Relaxed);
    }

    pub(crate) fn vibrance(&self) -> f32 {
        f32::from_bits(self.vibrance_bits.load(Ordering::Relaxed))
    }

    pub(crate) fn set_vibrance(&self, vibrance: f32) {
        let clamped = if vibrance.is_finite() {
            vibrance.clamp(-0.5, 1.0)
        } else {
            DEFAULT_VIBRANCE
        };
        self.vibrance_bits
            .store(clamped.to_bits(), Ordering::Relaxed);
    }

    pub(crate) fn deband_grain(&self) -> f32 {
        f32::from_bits(self.deband_grain_bits.load(Ordering::Relaxed))
    }

    pub(crate) fn set_deband_grain(&self, strength: f32) {
        let clamped = if strength.is_finite() {
            strength.clamp(0.0, 1.0)
        } else {
            DEFAULT_DEBAND_GRAIN
        };
        self.deband_grain_bits
            .store(clamped.to_bits(), Ordering::Relaxed);
    }

    pub(crate) fn scene_3d_active(&self) -> bool {
        (self.gtao_enabled() && self.gtao_intensity() > 0.001)
            || self.tonemap_mode() != ToneMapMode::Off
            || self.vibrance().abs() > 0.001
    }

    pub(crate) fn anisotropy(&self) -> u32 {
        self.anisotropy.load(Ordering::Relaxed)
    }

    pub(crate) fn set_anisotropy(&self, value: u32) {
        let clamped = value.min(MAX_ANISOTROPY);
        if self.anisotropy.swap(clamped, Ordering::AcqRel) != clamped {
            self.sampler_generation.fetch_add(1, Ordering::Release);
        }
    }

    pub(crate) fn lod_bias(&self) -> f32 {
        f32::from_bits(self.lod_bias_bits.load(Ordering::Relaxed))
    }

    pub(crate) fn set_lod_bias(&self, bias: f32) {
        let clamped = if bias.is_finite() {
            bias.clamp(-MAX_ABS_LOD_BIAS, MAX_ABS_LOD_BIAS)
        } else {
            0.0
        };
        let bits = clamped.to_bits();
        if self.lod_bias_bits.swap(bits, Ordering::AcqRel) != bits {
            self.sampler_generation.fetch_add(1, Ordering::Release);
        }
    }

    pub(crate) fn sampler_generation(&self) -> u64 {
        self.sampler_generation.load(Ordering::Acquire)
    }

    pub(crate) fn render_scale(&self) -> f32 {
        f32::from_bits(self.render_scale_bits.load(Ordering::Relaxed))
    }

    pub(crate) fn active_render_scale(&self) -> f32 {
        if self.auto_scale() {
            f32::from_bits(self.drs_active_scale_bits.load(Ordering::Relaxed))
        } else {
            self.render_scale()
        }
    }

    pub(crate) fn set_render_scale(&self, scale: f32) {
        let clamped = snap_render_scale(scale);
        let bits = clamped.to_bits();
        let prev = self.render_scale_bits.swap(bits, Ordering::AcqRel);
        let prev_active = self.drs_active_scale_bits.swap(bits, Ordering::AcqRel);
        if prev != bits || prev_active != bits {
            self.sampler_generation.fetch_add(1, Ordering::Release);
            appkit::rtx_bridge::set_supersample_scale(clamped);
            appkit::rtx_bridge::request_backing_change();
        }
    }

    pub(crate) fn apply_drs_scale(&self, scale: f32) {
        let ceiling = self.render_scale();
        let clamped = snap_render_scale(scale.clamp(MIN_RENDER_SCALE, ceiling));
        let bits = clamped.to_bits();
        if self.drs_active_scale_bits.swap(bits, Ordering::AcqRel) != bits {
            self.sampler_generation.fetch_add(1, Ordering::Release);
            appkit::rtx_bridge::set_supersample_scale(clamped);
            appkit::rtx_bridge::request_backing_change();
        }
    }

    pub(crate) fn upscaler_mode(&self) -> UpscalerMode {
        UpscalerMode::from_u8(self.upscaler_mode.load(Ordering::Relaxed))
    }

    pub(crate) fn set_upscaler_mode(&self, mode: UpscalerMode) {
        self.upscaler_mode.store(mode as u8, Ordering::Relaxed);
    }

    pub(crate) fn downsample_mode(&self) -> DownsampleMode {
        DownsampleMode::from_u8(self.downsample_mode.load(Ordering::Relaxed))
    }

    pub(crate) fn set_downsample_mode(&self, mode: DownsampleMode) {
        self.downsample_mode.store(mode as u8, Ordering::Relaxed);
    }

    pub(crate) fn auto_scale(&self) -> bool {
        self.auto_scale.load(Ordering::Relaxed)
    }

    pub(crate) fn set_auto_scale(&self, on: bool) {
        let was = self.auto_scale.swap(on, Ordering::AcqRel);
        if was != on && !on {
            let base = self.render_scale();
            let bits = base.to_bits();
            if self.drs_active_scale_bits.swap(bits, Ordering::AcqRel) != bits {
                self.sampler_generation.fetch_add(1, Ordering::Release);
                appkit::rtx_bridge::set_supersample_scale(base);
                appkit::rtx_bridge::request_backing_change();
            }
        }
    }

    pub(crate) fn drs_target_fps(&self) -> u32 {
        self.drs_target_fps.load(Ordering::Relaxed)
    }

    pub(crate) fn set_drs_target_fps(&self, fps: u32) {
        let clamped = fps.clamp(MIN_DRS_TARGET_FPS, MAX_DRS_TARGET_FPS);
        self.drs_target_fps.store(clamped, Ordering::Relaxed);
    }

    pub(crate) fn mode_badge(&self) -> String {
        let scale = self.active_render_scale();
        if self.auto_scale() {
            format!("DRS {scale:.2}x")
        } else if scale < 0.995 {
            format!("{} {scale:.2}x", self.upscaler_mode().short_badge())
        } else if scale > 1.005 {
            format!("SSAA {scale:.2}x")
        } else {
            "NATIVE 1.00x".to_owned()
        }
    }

    pub(crate) fn effective_lod_bias(&self, device_max_bias: f32) -> f32 {
        let base = self.lod_bias();
        let scale = self.active_render_scale();
        let combined = if scale > 1.005 && base <= 0.0 {
            let ss_bias = -scale.log2();
            base.min(ss_bias)
        } else if scale < 0.995 && base < 0.0 {
            // Clamp negative LOD bias cleanly when upscaling so oblique textures
            // recover native-equivalent mip sharpness without sub-pixel shimmer.
            let safe_floor = (scale.log2() - 0.15).max(-1.0);
            base.max(safe_floor)
        } else {
            base
        };
        let limit = if device_max_bias.is_finite() {
            device_max_bias.clamp(0.0, MAX_ABS_LOD_BIAS)
        } else {
            0.0
        };
        combined.clamp(-limit, limit)
    }

    pub(crate) fn rcas_strength(&self) -> f32 {
        f32::from_bits(self.rcas_strength_bits.load(Ordering::Relaxed))
    }

    pub(crate) fn set_rcas_strength(&self, strength: f32) {
        let clamped = if strength.is_finite() {
            strength.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.rcas_strength_bits
            .store(clamped.to_bits(), Ordering::Relaxed);
    }

    pub(crate) fn post_aa(&self) -> bool {
        self.post_aa.load(Ordering::Relaxed)
    }

    pub(crate) fn set_post_aa(&self, on: bool) {
        self.post_aa.store(on, Ordering::Relaxed);
    }

    pub(crate) fn split_compare(&self) -> bool {
        self.split_compare.load(Ordering::Relaxed)
    }

    pub(crate) fn set_split_compare(&self, on: bool) {
        self.split_compare.store(on, Ordering::Relaxed);
    }

    pub(crate) fn split_position(&self) -> f32 {
        f32::from_bits(self.split_position_bits.load(Ordering::Relaxed))
    }

    pub(crate) fn set_split_position(&self, pos: f32) {
        let clamped = if pos.is_finite() {
            pos.clamp(0.02, 0.98)
        } else {
            DEFAULT_SPLIT_POSITION
        };
        self.split_position_bits
            .store(clamped.to_bits(), Ordering::Relaxed);
    }

    pub(crate) fn window_corners(&self) -> bool {
        self.window_corners.load(Ordering::Relaxed)
    }

    pub(crate) fn set_window_corners(&self, enabled: bool) {
        if self.window_corners.swap(enabled, Ordering::AcqRel) != enabled {
            self.present_mode_generation.fetch_add(1, Ordering::Release);
        }
    }

    pub(crate) fn reflex_mode(&self) -> ReflexMode {
        ReflexMode::from_u8(self.reflex_mode.load(Ordering::Relaxed))
    }

    pub(crate) fn set_reflex_mode(&self, mode: ReflexMode) {
        if self.reflex_mode.swap(mode as u8, Ordering::AcqRel) != mode as u8 {
            self.reflex_generation.fetch_add(1, Ordering::Release);
        }
    }

    pub(crate) fn fps_limit(&self) -> u32 {
        self.fps_limit.load(Ordering::Relaxed)
    }

    pub(crate) fn set_fps_limit(&self, fps: u32) {
        let clamped = fps.min(MAX_FPS_LIMIT);
        if self.fps_limit.swap(clamped, Ordering::AcqRel) != clamped {
            self.reflex_generation.fetch_add(1, Ordering::Release);
        }
    }

    pub(crate) fn reflex_generation(&self) -> u64 {
        self.reflex_generation.load(Ordering::Acquire)
    }

    pub(crate) fn present_mode(&self) -> PresentModeOverride {
        PresentModeOverride::from_u8(self.present_mode.load(Ordering::Relaxed))
    }

    pub(crate) fn set_present_mode(&self, mode: PresentModeOverride) {
        if self.present_mode.swap(mode as u8, Ordering::AcqRel) != mode as u8 {
            self.present_mode_generation.fetch_add(1, Ordering::Release);
        }
    }

    pub(crate) fn present_mode_generation(&self) -> u64 {
        self.present_mode_generation.load(Ordering::Acquire)
    }
}

pub(crate) fn config() -> &'static RtxConfig {
    static CONFIG: OnceLock<RtxConfig> = OnceLock::new();
    CONFIG.get_or_init(RtxConfig::load)
}

fn config_path() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
        && !xdg.is_empty()
    {
        return Some(PathBuf::from(xdg).join("onca").join("rtx_ultra.toml"));
    }
    let home = std::env::var_os("HOME")?;
    Some(
        PathBuf::from(home)
            .join(".config")
            .join("onca")
            .join("rtx_ultra.toml"),
    )
}

fn format_toml(values: &ConfigValues) -> String {
    format!(
        "render_scale = {:.2}\n\
         upscaler_mode = \"{}\"\n\
         downsample_mode = \"{}\"\n\
         auto_scale = {}\n\
         drs_target_fps = {}\n\
         rcas_strength = {:.2}\n\
         post_aa = {}\n\
         gtao_enabled = {}\n\
         gtao_intensity = {:.2}\n\
         gtao_radius = {:.2}\n\
         tonemap_mode = \"{}\"\n\
         exposure = {:.2}\n\
         contrast = {:.2}\n\
         vibrance = {:.2}\n\
         deband_grain = {:.2}\n\
         anisotropy = {}\n\
         lod_bias = {:.2}\n\
         reflex_mode = \"{}\"\n\
         fps_limit = {}\n\
         present_mode = \"{}\"\n\
         split_compare = {}\n\
         split_position = {:.3}\n\
         window_corners = {}\n",
        values.render_scale,
        values.upscaler_mode.as_str(),
        values.downsample_mode.as_str(),
        values.auto_scale,
        values.drs_target_fps,
        values.rcas_strength,
        values.post_aa,
        values.gtao_enabled,
        values.gtao_intensity,
        values.gtao_radius,
        values.tonemap_mode.as_str(),
        values.exposure,
        values.contrast,
        values.vibrance,
        values.deband_grain,
        values.anisotropy,
        values.lod_bias,
        values.reflex_mode.as_str(),
        values.fps_limit,
        values.present_mode.as_str(),
        values.split_compare,
        values.split_position,
        values.window_corners,
    )
}

fn apply_toml(values: &mut ConfigValues, text: &str) {
    for raw_line in text.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        let Some((key, val)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let val = val.trim().trim_matches('"');
        match key {
            "render_scale" | "supersample_scale" => {
                if let Ok(v) = val.parse::<f32>()
                    && v.is_finite()
                {
                    values.render_scale = snap_render_scale(v);
                }
            }
            "upscaler_mode" => {
                if let Some(m) = UpscalerMode::parse(val) {
                    values.upscaler_mode = m;
                }
            }
            "downsample_mode" => {
                if let Some(m) = DownsampleMode::parse(val) {
                    values.downsample_mode = m;
                }
            }
            "auto_scale" => {
                if let Some(b) = parse_bool(val) {
                    values.auto_scale = b;
                }
            }
            "drs_target_fps" => {
                if let Ok(v) = val.parse::<u32>() {
                    values.drs_target_fps = v.clamp(MIN_DRS_TARGET_FPS, MAX_DRS_TARGET_FPS);
                }
            }
            "rcas_strength" => {
                if let Ok(v) = val.parse::<f32>()
                    && v.is_finite()
                {
                    values.rcas_strength = v.clamp(0.0, 1.0);
                }
            }
            "post_aa" => {
                if let Some(b) = parse_bool(val) {
                    values.post_aa = b;
                }
            }
            "gtao_enabled" => {
                if let Some(b) = parse_bool(val) {
                    values.gtao_enabled = b;
                }
            }
            "gtao_intensity" => {
                if let Ok(v) = val.parse::<f32>()
                    && v.is_finite()
                {
                    values.gtao_intensity = v.clamp(0.0, 2.0);
                }
            }
            "gtao_radius" => {
                if let Ok(v) = val.parse::<f32>()
                    && v.is_finite()
                {
                    values.gtao_radius = v.clamp(0.5, 4.0);
                }
            }
            "tonemap_mode" => {
                if let Some(m) = ToneMapMode::parse(val) {
                    values.tonemap_mode = m;
                }
            }
            "exposure" => {
                if let Ok(v) = val.parse::<f32>()
                    && v.is_finite()
                {
                    values.exposure = v.clamp(-1.0, 1.0);
                }
            }
            "contrast" => {
                if let Ok(v) = val.parse::<f32>()
                    && v.is_finite()
                {
                    values.contrast = v.clamp(0.8, 1.4);
                }
            }
            "vibrance" => {
                if let Ok(v) = val.parse::<f32>()
                    && v.is_finite()
                {
                    values.vibrance = v.clamp(-0.5, 1.0);
                }
            }
            "deband_grain" => {
                if let Ok(v) = val.parse::<f32>()
                    && v.is_finite()
                {
                    values.deband_grain = v.clamp(0.0, 1.0);
                }
            }
            "anisotropy" => {
                if let Ok(v) = val.parse::<u32>() {
                    values.anisotropy = v.min(MAX_ANISOTROPY);
                }
            }
            "lod_bias" => {
                if let Ok(v) = val.parse::<f32>()
                    && v.is_finite()
                {
                    values.lod_bias = v.clamp(-MAX_ABS_LOD_BIAS, MAX_ABS_LOD_BIAS);
                }
            }
            "reflex_mode" => {
                if let Some(m) = ReflexMode::parse(val) {
                    values.reflex_mode = m;
                }
            }
            "fps_limit" => {
                if let Ok(v) = val.parse::<u32>() {
                    values.fps_limit = v.min(MAX_FPS_LIMIT);
                }
            }
            "present_mode" => {
                if let Some(m) = PresentModeOverride::parse(val) {
                    values.present_mode = m;
                }
            }
            "split_compare" => {
                if let Some(b) = parse_bool(val) {
                    values.split_compare = b;
                }
            }
            "split_position" => {
                if let Ok(v) = val.parse::<f32>()
                    && v.is_finite()
                {
                    values.split_position = v.clamp(0.02, 0.98);
                }
            }
            "window_corners" => {
                if let Some(b) = parse_bool(val) {
                    values.window_corners = b;
                }
            }
            _ => {}
        }
    }
}

fn apply_env(values: &mut ConfigValues) {
    if let Ok(raw) = std::env::var("ONCA_PRESET").or_else(|_| std::env::var("ROSEMARY_RTX_PRESET"))
        && let Some(preset) = OncaPreset::parse(&raw)
    {
        preset.apply_to(values);
    }
    if let Ok(raw) =
        std::env::var("ROSEMARY_RTX_SCALE").or_else(|_| std::env::var("ONCA_RENDER_SCALE"))
        && let Ok(v) = raw.trim().parse::<f32>()
        && v.is_finite()
    {
        values.render_scale = snap_render_scale(v);
    }
    if let Ok(raw) =
        std::env::var("ROSEMARY_RTX_UPSCALER").or_else(|_| std::env::var("ONCA_UPSCALER"))
        && let Some(mode) = UpscalerMode::parse(&raw)
    {
        values.upscaler_mode = mode;
    }
    if let Ok(raw) =
        std::env::var("ROSEMARY_RTX_DOWNSAMPLER").or_else(|_| std::env::var("ONCA_DOWNSAMPLER"))
        && let Some(mode) = DownsampleMode::parse(&raw)
    {
        values.downsample_mode = mode;
    }
    if let Ok(raw) =
        std::env::var("ROSEMARY_RTX_AUTO_SCALE").or_else(|_| std::env::var("ONCA_AUTO_SCALE"))
        && let Some(on) = parse_bool(&raw)
    {
        values.auto_scale = on;
    }
    if let Ok(raw) =
        std::env::var("ROSEMARY_RTX_DRS_FPS").or_else(|_| std::env::var("ONCA_DRS_FPS"))
        && let Ok(v) = raw.trim().parse::<u32>()
    {
        values.drs_target_fps = v.clamp(MIN_DRS_TARGET_FPS, MAX_DRS_TARGET_FPS);
    }
    if let Ok(raw) = std::env::var("ROSEMARY_RTX_RCAS") {
        let trimmed = raw.trim().to_ascii_lowercase();
        if matches!(trimmed.as_str(), "off" | "false" | "disabled") {
            values.rcas_strength = 0.0;
        } else if let Ok(v) = trimmed.parse::<f32>()
            && v.is_finite()
        {
            values.rcas_strength = v.clamp(0.0, 1.0);
        }
    }
    if let Ok(raw) = std::env::var("ROSEMARY_RTX_AA")
        && let Some(on) = parse_bool(&raw)
    {
        values.post_aa = on;
    }
    if let Ok(raw) = std::env::var("ROSEMARY_RTX_GTAO")
        && let Some(on) = parse_bool(&raw)
    {
        values.gtao_enabled = on;
    }
    if let Ok(raw) = std::env::var("ROSEMARY_RTX_GTAO_INTENSITY")
        && let Ok(v) = raw.trim().parse::<f32>()
        && v.is_finite()
    {
        values.gtao_intensity = v.clamp(0.0, 2.0);
    }
    if let Ok(raw) = std::env::var("ROSEMARY_RTX_GTAO_RADIUS")
        && let Ok(v) = raw.trim().parse::<f32>()
        && v.is_finite()
    {
        values.gtao_radius = v.clamp(0.5, 4.0);
    }
    if let Ok(raw) = std::env::var("ROSEMARY_RTX_TONEMAP")
        && let Some(mode) = ToneMapMode::parse(&raw)
    {
        values.tonemap_mode = mode;
    }
    if let Ok(raw) = std::env::var("ROSEMARY_RTX_EXPOSURE")
        && let Ok(v) = raw.trim().parse::<f32>()
        && v.is_finite()
    {
        values.exposure = v.clamp(-1.0, 1.0);
    }
    if let Ok(raw) = std::env::var("ROSEMARY_RTX_CONTRAST")
        && let Ok(v) = raw.trim().parse::<f32>()
        && v.is_finite()
    {
        values.contrast = v.clamp(0.8, 1.4);
    }
    if let Ok(raw) =
        std::env::var("ROSEMARY_RTX_VIBRANCE").or_else(|_| std::env::var("ONCA_VIBRANCE"))
        && let Ok(v) = raw.trim().parse::<f32>()
        && v.is_finite()
    {
        values.vibrance = v.clamp(-0.5, 1.0);
    }
    if let Ok(raw) =
        std::env::var("ROSEMARY_RTX_DEBAND_GRAIN").or_else(|_| std::env::var("ONCA_DEBAND_GRAIN"))
        && let Ok(v) = raw.trim().parse::<f32>()
        && v.is_finite()
    {
        values.deband_grain = v.clamp(0.0, 1.0);
    }
    if let Ok(raw) = std::env::var("ROSEMARY_RTX_SPLIT")
        && let Some(on) = parse_bool(&raw)
    {
        values.split_compare = on;
    }
    if let Ok(raw) = std::env::var("ROSEMARY_RTX_WINDOW_CORNERS")
        .or_else(|_| std::env::var("ONCA_WINDOW_CORNERS"))
        && let Some(on) = parse_bool(&raw)
    {
        values.window_corners = on;
    }
    if let Ok(raw) = std::env::var("ROSEMARY_RTX_AF") {
        values.anisotropy = parse_anisotropy(Some(&raw));
    }
    if let Ok(raw) = std::env::var("ROSEMARY_RTX_LOD_BIAS") {
        values.lod_bias = parse_lod_bias(Some(&raw));
    }
    if let Ok(raw) = std::env::var("ROSEMARY_RTX_REFLEX") {
        values.reflex_mode = parse_reflex_mode(Some(&raw));
    }
    if let Ok(raw) = std::env::var("ROSEMARY_RTX_FPS_LIMIT") {
        values.fps_limit = parse_fps_limit(Some(&raw));
    }
    let rtx_pm = std::env::var("ROSEMARY_RTX_PRESENT_MODE").ok();
    let legacy_pm = std::env::var("ROSEMARY_METAL_PRESENTATION_MODE").ok();
    if rtx_pm.is_some() || legacy_pm.is_some() {
        values.present_mode = parse_present_mode(rtx_pm.as_deref(), legacy_pm.as_deref());
    }
}

fn parse_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" | "enabled" => Some(true),
        "0" | "false" | "off" | "no" | "disabled" => Some(false),
        _ => None,
    }
}

fn parse_anisotropy(raw: Option<&str>) -> u32 {
    let Some(raw) = raw else {
        return DEFAULT_ANISOTROPY;
    };
    let trimmed = raw.trim().to_ascii_lowercase();
    if matches!(trimmed.as_str(), "off" | "false" | "disabled") {
        return 0;
    }
    match trimmed.parse::<u32>() {
        Ok(value) => value.min(MAX_ANISOTROPY),
        Err(_) => {
            eprintln!("rosemary: invalid ROSEMARY_RTX_AF {raw:?} - using {DEFAULT_ANISOTROPY}x.");
            DEFAULT_ANISOTROPY
        }
    }
}

fn parse_lod_bias(raw: Option<&str>) -> f32 {
    let Some(raw) = raw else {
        return DEFAULT_LOD_BIAS;
    };
    let trimmed = raw.trim().to_ascii_lowercase();
    if matches!(trimmed.as_str(), "off" | "false" | "disabled") {
        return 0.0;
    }
    match trimmed.parse::<f32>() {
        Ok(value) if value.is_finite() => value.clamp(-MAX_ABS_LOD_BIAS, MAX_ABS_LOD_BIAS),
        _ => {
            eprintln!(
                "rosemary: invalid ROSEMARY_RTX_LOD_BIAS {raw:?} - using {DEFAULT_LOD_BIAS}."
            );
            DEFAULT_LOD_BIAS
        }
    }
}

fn parse_reflex_mode(raw: Option<&str>) -> ReflexMode {
    let Some(raw) = raw else {
        return ReflexMode::Boost;
    };
    match ReflexMode::parse(raw) {
        Some(mode) => mode,
        None => {
            eprintln!("rosemary: invalid ROSEMARY_RTX_REFLEX {raw:?} - using boost.");
            ReflexMode::Boost
        }
    }
}

fn parse_fps_limit(raw: Option<&str>) -> u32 {
    let Some(raw) = raw else {
        return 0;
    };
    let trimmed = raw.trim().to_ascii_lowercase();
    if matches!(trimmed.as_str(), "" | "off" | "none" | "uncapped") {
        return 0;
    }
    match trimmed.parse::<u32>() {
        Ok(value) => value.min(MAX_FPS_LIMIT),
        Err(_) => {
            eprintln!("rosemary: invalid ROSEMARY_RTX_FPS_LIMIT {raw:?} - leaving uncapped.");
            0
        }
    }
}

fn parse_present_mode(rtx: Option<&str>, legacy: Option<&str>) -> PresentModeOverride {
    if let Some(raw) = rtx {
        if let Some(mode) = PresentModeOverride::parse(raw) {
            return mode;
        }
        eprintln!("rosemary: invalid ROSEMARY_RTX_PRESENT_MODE {raw:?} - ignoring.");
    }
    if let Some(raw) = legacy {
        if let Some(mode) = PresentModeOverride::parse(raw) {
            return mode;
        }
        eprintln!("rosemary: invalid metal presentation mode {raw} - ignoring and using default.");
    }
    PresentModeOverride::Auto
}

pub(crate) struct TelemetrySnapshot {
    pub samples_ms: [f32; TELEMETRY_HISTORY],
    pub count: usize,
    pub avg_fps: f32,
    pub avg_ms: f32,
    pub low_1pct_fps: f32,
    pub src_extent: (u32, u32),
    pub dst_extent: (u32, u32),
    pub reflex_supported: bool,
    pub active_present_mode: vk::PresentModeKHR,
    pub scene_3d_active: bool,
}

struct TelemetryState {
    last_present: Option<Instant>,
    drs_last_change: Option<Instant>,
    samples_ms: [f32; TELEMETRY_HISTORY],
    cursor: usize,
    count: usize,
    src_extent: (u32, u32),
    dst_extent: (u32, u32),
    reflex_supported: bool,
    active_present_mode: vk::PresentModeKHR,
}

impl Default for TelemetryState {
    fn default() -> Self {
        Self {
            last_present: None,
            drs_last_change: None,
            samples_ms: [0.0; TELEMETRY_HISTORY],
            cursor: 0,
            count: 0,
            src_extent: (0, 0),
            dst_extent: (0, 0),
            reflex_supported: false,
            active_present_mode: vk::PresentModeKHR::MAILBOX,
        }
    }
}

/// Evaluate Dynamic Resolution Scaling with asymmetric cooldowns and a
/// deadband around target frametime so resolution never pumps frame-to-frame.
fn step_drs(
    recent_avg_ms: f32,
    sample_count: usize,
    target_fps: u32,
    ceiling_scale: f32,
    current_scale: f32,
    last_change: Option<Instant>,
    now: Instant,
) -> Option<f32> {
    if sample_count < DRS_MIN_SAMPLES || target_fps == 0 || !recent_avg_ms.is_finite() {
        return None;
    }
    let ceiling = snap_render_scale(ceiling_scale).max(MIN_RENDER_SCALE);
    let current = snap_render_scale(current_scale).clamp(MIN_RENDER_SCALE, ceiling);
    let target_ms = 1000.0 / target_fps as f32;

    if recent_avg_ms > target_ms * DRS_DOWN_BUDGET_RATIO && current > MIN_RENDER_SCALE + 0.005 {
        let cooldown_ok =
            last_change.is_none_or(|prev| now.saturating_duration_since(prev) >= DRS_DOWN_COOLDOWN);
        if cooldown_ok {
            return Some(snap_render_scale(
                (current - DRS_STEP).max(MIN_RENDER_SCALE),
            ));
        }
    } else if recent_avg_ms < target_ms * DRS_UP_BUDGET_RATIO && current + 0.005 < ceiling {
        let cooldown_ok =
            last_change.is_none_or(|prev| now.saturating_duration_since(prev) >= DRS_UP_COOLDOWN);
        if cooldown_ok {
            return Some(snap_render_scale((current + DRS_STEP).min(ceiling)));
        }
    }
    None
}

pub(crate) struct FrameTelemetry {
    state: Mutex<TelemetryState>,
    frame_generation: AtomicU64,
    last_3d_frame: AtomicU64,
    dst_extent_packed: AtomicU64,
}

impl FrameTelemetry {
    fn new() -> Self {
        Self {
            state: Mutex::new(TelemetryState::default()),
            frame_generation: AtomicU64::new(1),
            last_3d_frame: AtomicU64::new(0),
            dst_extent_packed: AtomicU64::new(0),
        }
    }

    pub(crate) fn frame_generation(&self) -> u64 {
        self.frame_generation.load(Ordering::Acquire)
    }

    pub(crate) fn note_scene_3d_enhanced(&self) {
        let frame_gen = self.frame_generation.load(Ordering::Acquire);
        self.last_3d_frame.store(frame_gen, Ordering::Release);
    }

    pub(crate) fn dst_extent(&self) -> (u32, u32) {
        let packed = self.dst_extent_packed.load(Ordering::Relaxed);
        ((packed >> 32) as u32, packed as u32)
    }

    pub(crate) fn record_present(
        &self,
        src_extent: (u32, u32),
        dst_extent: (u32, u32),
        reflex_supported: bool,
        active_present_mode: vk::PresentModeKHR,
    ) {
        self.frame_generation.fetch_add(1, Ordering::AcqRel);
        self.dst_extent_packed.store(
            (u64::from(dst_extent.0) << 32) | u64::from(dst_extent.1),
            Ordering::Relaxed,
        );
        let now = Instant::now();
        let mut drs_next: Option<f32> = None;
        {
            let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(prev) = s.last_present {
                let dt_ms =
                    (now.saturating_duration_since(prev).as_secs_f32() * 1000.0).clamp(0.1, 250.0);
                let idx = s.cursor;
                s.samples_ms[idx] = dt_ms;
                s.cursor = (idx + 1) % TELEMETRY_HISTORY;
                if s.count < TELEMETRY_HISTORY {
                    s.count += 1;
                }
            }
            s.last_present = Some(now);
            s.src_extent = src_extent;
            s.dst_extent = dst_extent;
            s.reflex_supported = reflex_supported;
            s.active_present_mode = active_present_mode;

            let cfg = config();
            if cfg.auto_scale() && s.count >= DRS_MIN_SAMPLES {
                let window = s.count.min(45);
                let mut sum = 0.0_f32;
                for i in 1..=window {
                    let idx = (s.cursor + TELEMETRY_HISTORY - i) % TELEMETRY_HISTORY;
                    sum += s.samples_ms[idx];
                }
                let recent_avg = sum / window as f32;
                if let Some(next_scale) = step_drs(
                    recent_avg,
                    s.count,
                    cfg.drs_target_fps(),
                    cfg.render_scale(),
                    cfg.active_render_scale(),
                    s.drs_last_change,
                    now,
                ) {
                    s.drs_last_change = Some(now);
                    drs_next = Some(next_scale);
                }
            }
        }
        if let Some(next_scale) = drs_next {
            config().apply_drs_scale(next_scale);
        }
    }

    pub(crate) fn snapshot(&self) -> TelemetrySnapshot {
        let s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut ordered = [0.0_f32; TELEMETRY_HISTORY];
        let count = s.count;
        if count > 0 {
            let start = if count == TELEMETRY_HISTORY {
                s.cursor
            } else {
                0
            };
            for (dst, i) in ordered.iter_mut().take(count).zip(0..count) {
                *dst = s.samples_ms[(start + i) % TELEMETRY_HISTORY];
            }
        }
        let sum: f32 = ordered[..count].iter().sum();
        let avg_ms = if count > 0 { sum / count as f32 } else { 0.0 };
        let avg_fps = if avg_ms > 0.0 { 1000.0 / avg_ms } else { 0.0 };
        let mut sorted = ordered;
        sorted[..count].sort_by(|a, b| a.total_cmp(b));
        let low_1pct_fps = if count > 0 {
            let p99_idx = ((count as f32 * 0.99) as usize).min(count - 1);
            let p99_ms = sorted[p99_idx];
            if p99_ms > 0.0 { 1000.0 / p99_ms } else { 0.0 }
        } else {
            0.0
        };
        let frame_gen = self.frame_generation.load(Ordering::Acquire);
        let last_3d = self.last_3d_frame.load(Ordering::Acquire);
        let scene_3d_active = last_3d > 0 && frame_gen.saturating_sub(last_3d) <= 4;
        TelemetrySnapshot {
            samples_ms: ordered,
            count,
            avg_fps,
            avg_ms,
            low_1pct_fps,
            src_extent: s.src_extent,
            dst_extent: s.dst_extent,
            reflex_supported: s.reflex_supported,
            active_present_mode: s.active_present_mode,
            scene_3d_active,
        }
    }
}

pub(crate) fn telemetry() -> &'static FrameTelemetry {
    static TELEMETRY: OnceLock<FrameTelemetry> = OnceLock::new();
    TELEMETRY.get_or_init(FrameTelemetry::new)
}

pub(crate) struct ReflexController {
    api: Option<ash::nv::low_latency2::Device>,
    sleep_semaphore: vk::Semaphore,
    sleep_counter: AtomicU64,
    present_id: AtomicU64,
    active_swapchain: RwLock<Option<vk::SwapchainKHR>>,
    applied_generation: AtomicU64,
    fallback_deadline: Mutex<(Option<Instant>, u32)>,
}

impl ReflexController {
    pub(crate) fn new(instance: &ash::Instance, device: &ash::Device, supported: bool) -> Self {
        let (api, sleep_semaphore) = if supported {
            let mut timeline = vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(0);
            let info = vk::SemaphoreCreateInfo::default().push_next(&mut timeline);
            // SAFETY: live device with timeline semaphores enabled.
            match unsafe { device.create_semaphore(&info, None) } {
                Ok(semaphore) => (
                    Some(ash::nv::low_latency2::Device::new(instance, device)),
                    semaphore,
                ),
                Err(error) => {
                    gpu::trace(format!(
                        "VK_NV_low_latency2 timeline semaphore creation failed: {error:?}"
                    ));
                    (None, vk::Semaphore::null())
                }
            }
        } else {
            (None, vk::Semaphore::null())
        };
        Self {
            api,
            sleep_semaphore,
            sleep_counter: AtomicU64::new(0),
            present_id: AtomicU64::new(0),
            active_swapchain: RwLock::new(None),
            applied_generation: AtomicU64::new(UNAPPLIED_GENERATION),
            fallback_deadline: Mutex::new((None, 0)),
        }
    }

    pub(crate) fn supported(&self) -> bool {
        self.api.is_some()
    }

    pub(crate) fn current_present_id(&self) -> u64 {
        self.present_id.load(Ordering::Acquire)
    }

    pub(crate) fn submission_present_id(&self, present_id: u64) -> Option<u64> {
        if present_id == 0 || self.api.is_none() || config().reflex_mode() == ReflexMode::Off {
            return None;
        }
        let guard = self
            .active_swapchain
            .read()
            .unwrap_or_else(|e| e.into_inner());
        guard.is_some().then_some(present_id)
    }

    pub(crate) fn replace_swapchain(
        &self,
        old: vk::SwapchainKHR,
        new: vk::SwapchainKHR,
        primary: bool,
    ) {
        if self.api.is_none() {
            return;
        }
        {
            let mut guard = self
                .active_swapchain
                .write()
                .unwrap_or_else(|e| e.into_inner());
            if *guard == Some(old) || primary || guard.is_none() {
                *guard = Some(new);
                self.applied_generation
                    .store(UNAPPLIED_GENERATION, Ordering::Release);
            }
        }
        self.sync_sleep_mode();
    }

    pub(crate) fn unregister_swapchain(&self, swapchain: vk::SwapchainKHR) {
        if self.api.is_none() || swapchain == vk::SwapchainKHR::null() {
            return;
        }
        let mut guard = self
            .active_swapchain
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if *guard == Some(swapchain) {
            *guard = None;
            self.applied_generation
                .store(UNAPPLIED_GENERATION, Ordering::Release);
        }
    }

    pub(crate) fn sync_sleep_mode(&self) {
        let Some(api) = &self.api else {
            return;
        };
        let generation = config().reflex_generation();
        if self.applied_generation.load(Ordering::Acquire) == generation {
            return;
        }
        let guard = self
            .active_swapchain
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let Some(swapchain) = *guard else {
            return;
        };
        let mode = config().reflex_mode();
        let fps_limit = config().fps_limit();
        let min_interval_us = if fps_limit > 0 {
            (1_000_000.0 / f64::from(fps_limit)).round() as u32
        } else {
            0
        };
        let info = vk::LatencySleepModeInfoNV::default()
            .low_latency_mode(mode != ReflexMode::Off)
            .low_latency_boost(mode == ReflexMode::Boost)
            .minimum_interval_us(min_interval_us);
        // SAFETY: swapchain is kept live by the read lock and was created with
        // VkSwapchainLatencyCreateInfoNV.
        match unsafe { api.set_latency_sleep_mode(swapchain, Some(&info)) } {
            Ok(()) => {
                self.applied_generation.store(generation, Ordering::Release);
            }
            Err(error) => {
                gpu::trace(format!("vkSetLatencySleepModeNV failed: {error:?}"));
            }
        }
    }

    pub(crate) fn begin_frame(&self, device: &ash::Device, lost: bool) -> u64 {
        self.sync_sleep_mode();
        let id = self.present_id.fetch_add(1, Ordering::AcqRel) + 1;
        let mode = config().reflex_mode();
        let fps_limit = config().fps_limit();
        let mut paced_by_reflex = false;

        if !lost && mode != ReflexMode::Off {
            let guard = self
                .active_swapchain
                .read()
                .unwrap_or_else(|e| e.into_inner());
            if let (Some(api), Some(swapchain)) = (&self.api, *guard) {
                let signal_value = self.sleep_counter.fetch_add(1, Ordering::AcqRel) + 1;
                let sleep_info = vk::LatencySleepInfoNV::default()
                    .signal_semaphore(self.sleep_semaphore)
                    .value(signal_value);
                // SAFETY: swapchain is protected by the read guard and
                // sleep_semaphore is a valid timeline semaphore on this device.
                if unsafe { api.latency_sleep(swapchain, &sleep_info) }.is_ok() {
                    let semaphores = [self.sleep_semaphore];
                    let values = [signal_value];
                    let wait = vk::SemaphoreWaitInfo::default()
                        .semaphores(&semaphores)
                        .values(&values);
                    // SAFETY: timeline semaphore wait with bounded timeout.
                    let _ = unsafe { device.wait_semaphores(&wait, LATENCY_SLEEP_WAIT_TIMEOUT_NS) };
                    paced_by_reflex = true;
                }
                let sim_start = vk::SetLatencyMarkerInfoNV::default()
                    .present_id(id)
                    .marker(vk::LatencyMarkerNV::SIMULATION_START);
                let input_sample = vk::SetLatencyMarkerInfoNV::default()
                    .present_id(id)
                    .marker(vk::LatencyMarkerNV::INPUT_SAMPLE);
                // SAFETY: swapchain is live under the read guard.
                unsafe {
                    api.set_latency_marker(swapchain, &sim_start);
                    api.set_latency_marker(swapchain, &input_sample);
                }
            }
        }

        if !paced_by_reflex && fps_limit > 0 {
            pace_frame_fallback(&self.fallback_deadline, fps_limit);
        } else if fps_limit == 0 {
            let mut slot = self
                .fallback_deadline
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            *slot = (None, 0);
        }
        id
    }

    pub(crate) fn mark(&self, marker: vk::LatencyMarkerNV, present_id: u64) {
        if present_id == 0 || self.api.is_none() || config().reflex_mode() == ReflexMode::Off {
            return;
        }
        let guard = self
            .active_swapchain
            .read()
            .unwrap_or_else(|e| e.into_inner());
        let Some(swapchain) = *guard else {
            return;
        };
        let Some(api) = &self.api else {
            return;
        };
        let info = vk::SetLatencyMarkerInfoNV::default()
            .present_id(present_id)
            .marker(marker);
        // SAFETY: swapchain is live under the read guard.
        unsafe { api.set_latency_marker(swapchain, &info) };
    }
}

fn pace_frame_fallback(deadline_slot: &Mutex<(Option<Instant>, u32)>, fps_limit: u32) {
    let interval = Duration::from_secs_f64(1.0 / f64::from(fps_limit));
    let target = {
        let mut slot = deadline_slot.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        let next = match *slot {
            (Some(previous), prev_fps) if prev_fps == fps_limit && previous + interval > now => {
                previous + interval
            }
            _ => now + interval,
        };
        *slot = (Some(next), fps_limit);
        next
    };
    loop {
        let now = Instant::now();
        let Some(remaining) = target.checked_duration_since(now) else {
            break;
        };
        if remaining > FALLBACK_SPIN_MARGIN {
            std::thread::sleep(remaining - FALLBACK_SPIN_MARGIN);
        } else {
            std::hint::spin_loop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_rtx_environment_options() {
        assert_eq!(parse_anisotropy(None), 16);
        assert_eq!(parse_anisotropy(Some("off")), 0);
        assert_eq!(parse_anisotropy(Some("8")), 8);
        assert_eq!(parse_anisotropy(Some("64")), 16);

        assert_eq!(parse_lod_bias(None), -0.75);
        assert_eq!(parse_lod_bias(Some("off")), 0.0);
        assert_eq!(parse_lod_bias(Some("-1.25")), -1.25);
        assert_eq!(parse_lod_bias(Some("-10.0")), -4.0);

        assert_eq!(parse_reflex_mode(None), ReflexMode::Boost);
        assert_eq!(parse_reflex_mode(Some("off")), ReflexMode::Off);
        assert_eq!(parse_reflex_mode(Some("on")), ReflexMode::On);
        assert_eq!(parse_reflex_mode(Some("boost")), ReflexMode::Boost);

        assert_eq!(parse_fps_limit(None), 0);
        assert_eq!(parse_fps_limit(Some("165")), 165);
        assert_eq!(parse_fps_limit(Some("off")), 0);

        assert_eq!(
            parse_present_mode(Some("immediate"), Some("fifo")),
            PresentModeOverride::Immediate
        );
        assert_eq!(
            parse_present_mode(None, Some("mailbox")),
            PresentModeOverride::Mailbox
        );
        assert_eq!(parse_present_mode(None, None), PresentModeOverride::Auto);

        assert_eq!(UpscalerMode::parse("fsr1"), Some(UpscalerMode::Fsr1));
        assert_eq!(UpscalerMode::parse("sgsr1"), Some(UpscalerMode::Sgsr1));
        assert_eq!(
            UpscalerMode::parse("catmull_rom"),
            Some(UpscalerMode::CatmullRom)
        );
        assert_eq!(
            DownsampleMode::parse("lanczos2"),
            Some(DownsampleMode::Lanczos2)
        );
        assert_eq!(
            DownsampleMode::parse("mitchell"),
            Some(DownsampleMode::Mitchell)
        );
    }

    #[test]
    fn toml_roundtrips_all_rtx_settings_and_legacy_scale_key() {
        let original = ConfigValues {
            render_scale: 0.67,
            upscaler_mode: UpscalerMode::Sgsr1,
            downsample_mode: DownsampleMode::Mitchell,
            auto_scale: true,
            drs_target_fps: 144,
            rcas_strength: 0.6,
            post_aa: true,
            gtao_enabled: true,
            gtao_intensity: 1.35,
            gtao_radius: 2.4,
            tonemap_mode: ToneMapMode::AgxPunchy,
            exposure: 0.25,
            contrast: 1.15,
            vibrance: 0.30,
            deband_grain: 0.20,
            anisotropy: 8,
            lod_bias: -1.0,
            reflex_mode: ReflexMode::On,
            fps_limit: 165,
            present_mode: PresentModeOverride::Immediate,
            split_compare: true,
            split_position: 0.42,
            window_corners: true,
        };
        let encoded = format_toml(&original);
        let mut decoded = ConfigValues::default();
        assert!(!decoded.window_corners);
        apply_toml(&mut decoded, &encoded);
        assert!((decoded.render_scale - 0.67).abs() < 1e-4);
        assert_eq!(decoded.upscaler_mode, UpscalerMode::Sgsr1);
        assert_eq!(decoded.downsample_mode, DownsampleMode::Mitchell);
        assert!(decoded.auto_scale);
        assert_eq!(decoded.drs_target_fps, 144);
        assert!((decoded.rcas_strength - 0.6).abs() < 1e-4);
        assert!(decoded.post_aa);
        assert!(decoded.gtao_enabled);
        assert!((decoded.gtao_intensity - 1.35).abs() < 1e-4);
        assert!((decoded.gtao_radius - 2.4).abs() < 1e-4);
        assert_eq!(decoded.tonemap_mode, ToneMapMode::AgxPunchy);
        assert!((decoded.exposure - 0.25).abs() < 1e-4);
        assert!((decoded.contrast - 1.15).abs() < 1e-4);
        assert!((decoded.vibrance - 0.30).abs() < 1e-4);
        assert!((decoded.deband_grain - 0.20).abs() < 1e-4);
        assert_eq!(decoded.anisotropy, 8);
        assert!((decoded.lod_bias - (-1.0)).abs() < 1e-4);
        assert_eq!(decoded.reflex_mode, ReflexMode::On);
        assert_eq!(decoded.fps_limit, 165);
        assert_eq!(decoded.present_mode, PresentModeOverride::Immediate);
        assert!(decoded.split_compare);
        assert!((decoded.split_position - 0.42).abs() < 1e-3);
        assert!(decoded.window_corners);

        // Legacy v0.1.0 `supersample_scale` key remains readable.
        let mut legacy = ConfigValues::default();
        apply_toml(&mut legacy, "supersample_scale = 1.50\n");
        assert!((legacy.render_scale - 1.50).abs() < 1e-4);
    }

    #[test]
    fn config_mutators_scale_and_clamp_lod_bias_for_ssaa_and_upscaling() {
        let cfg = RtxConfig::from_values(ConfigValues::default());
        let reflex_before = cfg.reflex_generation();
        cfg.set_reflex_mode(ReflexMode::On);
        assert_eq!(cfg.reflex_mode(), ReflexMode::On);
        assert_eq!(cfg.reflex_generation(), reflex_before + 1);

        cfg.set_fps_limit(165);
        assert_eq!(cfg.fps_limit(), 165);
        assert_eq!(cfg.reflex_generation(), reflex_before + 2);

        let present_before = cfg.present_mode_generation();
        cfg.set_present_mode(PresentModeOverride::Mailbox);
        assert_eq!(cfg.present_mode(), PresentModeOverride::Mailbox);
        assert_eq!(cfg.present_mode_generation(), present_before + 1);

        assert!(!cfg.window_corners());
        cfg.set_window_corners(true);
        assert!(cfg.window_corners());
        assert_eq!(cfg.present_mode_generation(), present_before + 2);

        let sampler_before = cfg.sampler_generation();
        cfg.set_anisotropy(8);
        assert_eq!(cfg.anisotropy(), 8);
        assert_eq!(cfg.sampler_generation(), sampler_before + 1);

        // Supersampling deepens negative bias cleanly.
        cfg.set_lod_bias(-0.5);
        cfg.set_render_scale(2.0);
        assert!((cfg.effective_lod_bias(15.0) - (-1.0)).abs() < 1e-5);

        // Upscaling clamps extreme negative bias to prevent texture aliasing shimmer.
        cfg.set_lod_bias(-2.0);
        cfg.set_render_scale(0.67);
        let eff = cfg.effective_lod_bias(15.0);
        assert!(eff > -0.78 && eff < -0.68, "unexpected upscaled LOD: {eff}");
        assert_eq!(cfg.mode_badge(), "FSR 0.67x");

        cfg.set_upscaler_mode(UpscalerMode::Sgsr1);
        cfg.set_render_scale(0.59);
        assert_eq!(cfg.mode_badge(), "SGSR 0.59x");
    }

    #[test]
    fn all_eight_presets_apply_expected_profiles() {
        let cfg = RtxConfig::from_values(ConfigValues::default());
        for preset in OncaPreset::ALL {
            cfg.apply_preset(preset);
            assert!(!cfg.auto_scale());
            assert!(cfg.render_scale() >= MIN_RENDER_SCALE);
            assert!(cfg.render_scale() <= MAX_RENDER_SCALE);
        }
        cfg.apply_preset(OncaPreset::CinemaSsaa);
        assert!((cfg.render_scale() - 2.00).abs() < 1e-4);
        assert_eq!(cfg.tonemap_mode(), ToneMapMode::AgxPunchy);

        cfg.apply_preset(OncaPreset::Handheld60);
        assert!((cfg.render_scale() - 0.67).abs() < 1e-4);
        assert_eq!(cfg.upscaler_mode(), UpscalerMode::Sgsr1);
        assert_eq!(cfg.fps_limit(), 60);
        assert_eq!(cfg.present_mode(), PresentModeOverride::Fifo);

        cfg.apply_preset(OncaPreset::UltraPerformance);
        assert!((cfg.render_scale() - 0.50).abs() < 1e-4);
        assert!(!cfg.gtao_enabled());
        assert_eq!(cfg.tonemap_mode(), ToneMapMode::Off);
    }

    #[test]
    fn drs_hysteresis_respects_deadband_cooldowns_and_bounds() {
        let t0 = Instant::now();
        // Target 120 FPS = 8.333ms. Within deadband (7.5ms..8.9ms) -> no change.
        assert_eq!(step_drs(8.4, 40, 120, 1.00, 1.00, None, t0), None);
        // Insufficient samples -> no change.
        assert_eq!(step_drs(12.0, 10, 120, 1.00, 1.00, None, t0), None);
        // Over budget (> 9.0ms) -> steps down by 0.05.
        assert_eq!(step_drs(10.0, 40, 120, 1.00, 1.00, None, t0), Some(0.95));
        // Cooldown suppresses immediate second step-down.
        assert_eq!(
            step_drs(
                10.0,
                40,
                120,
                1.00,
                0.95,
                Some(t0),
                t0 + Duration::from_millis(500),
            ),
            None
        );
        // After 1.5s cooldown -> allows next down-step.
        assert_eq!(
            step_drs(
                10.0,
                40,
                120,
                1.00,
                0.95,
                Some(t0),
                t0 + Duration::from_millis(1600),
            ),
            Some(0.90)
        );
        // Step up requires < 85% budget (7.08ms) AND 3.0s cooldown.
        assert_eq!(
            step_drs(
                6.0,
                40,
                120,
                1.00,
                0.90,
                Some(t0),
                t0 + Duration::from_millis(2000),
            ),
            None
        );
        assert_eq!(
            step_drs(
                6.0,
                40,
                120,
                1.00,
                0.90,
                Some(t0),
                t0 + Duration::from_millis(3100),
            ),
            Some(0.95)
        );
        // Never steps below 0.50 or above ceiling.
        assert_eq!(step_drs(20.0, 40, 120, 1.00, 0.50, None, t0), None);
        assert_eq!(step_drs(3.0, 40, 120, 1.00, 1.00, None, t0), None);
    }
}
