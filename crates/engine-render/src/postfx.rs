use bytemuck::{Pod, Zeroable};
use engine_core::render_settings::{
    ColorManagementSettings, PostProcessSettings, RenderSettings, StylizationPipelineMode,
};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

pub const COLOR_LUT_DIM: u32 = 32;
pub const HISTOGRAM_BINS: u32 = 64;
pub const BLOOM_MIPS: u32 = 4;

/// 384-byte GPU uniform driving the dirty-cached UE 5.9 `32^3` 3D Grading + Tonemap LUT compute pass.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct CombineLutUniform {
    /// `[working_space, tonemapper, 0, 0]`
    pub flags: [u32; 4],
    /// `[slope, toe, shoulder, black_clip]`
    pub film_a: [f32; 4],
    /// `[white_clip, white_temp_k, white_tint, 0.0]`
    pub film_b: [f32; 4],
    /// `[shadows_max, highlights_min, highlights_max, 0.0]`
    pub smh_ranges: [f32; 4],

    pub global_sat: [f32; 4],
    pub global_con: [f32; 4],
    pub global_gam: [f32; 4],
    pub global_gain: [f32; 4],
    pub global_off: [f32; 4],

    pub shadow_sat: [f32; 4],
    pub shadow_con: [f32; 4],
    pub shadow_gam: [f32; 4],
    pub shadow_gain: [f32; 4],
    pub shadow_off: [f32; 4],

    pub mid_sat: [f32; 4],
    pub mid_con: [f32; 4],
    pub mid_gam: [f32; 4],
    pub mid_gain: [f32; 4],
    pub mid_off: [f32; 4],

    pub high_sat: [f32; 4],
    pub high_con: [f32; 4],
    pub high_gam: [f32; 4],
    pub high_gain: [f32; 4],
    pub high_off: [f32; 4],
}

impl CombineLutUniform {
    pub fn from_settings(c: &ColorManagementSettings) -> Self {
        Self {
            flags: [c.working_space as u32, c.tonemapper as u32, 0, 0],
            film_a: [
                c.film.slope.clamp(0.1, 3.0),
                c.film.toe.clamp(0.05, 1.0),
                c.film.shoulder.clamp(0.05, 1.0),
                c.film.black_clip.clamp(0.0, 0.25),
            ],
            film_b: [
                c.film.white_clip.clamp(0.0, 0.25),
                c.white_temp_k.clamp(1500.0, 15000.0),
                c.white_tint.clamp(-1.0, 1.0),
                0.0,
            ],
            smh_ranges: [
                c.shadows_max.clamp(0.01, 0.9),
                c.highlights_min.clamp(0.1, 2.0),
                c.highlights_max.max(c.highlights_min + 0.05),
                0.0,
            ],
            global_sat: c.global.saturation,
            global_con: c.global.contrast,
            global_gam: c.global.gamma,
            global_gain: c.global.gain,
            global_off: c.global.offset,
            shadow_sat: c.shadows.saturation,
            shadow_con: c.shadows.contrast,
            shadow_gam: c.shadows.gamma,
            shadow_gain: c.shadows.gain,
            shadow_off: c.shadows.offset,
            mid_sat: c.midtones.saturation,
            mid_con: c.midtones.contrast,
            mid_gam: c.midtones.gamma,
            mid_gain: c.midtones.gain,
            mid_off: c.midtones.offset,
            high_sat: c.highlights.saturation,
            high_con: c.highlights.contrast,
            high_gam: c.highlights.gamma,
            high_gain: c.highlights.gain,
            high_off: c.highlights.offset,
        }
    }

    pub fn signature(&self) -> u64 {
        let mut h = DefaultHasher::new();
        bytemuck::bytes_of(self).hash(&mut h);
        h.finish()
    }
}

/// 48-byte GPU uniform driving the 64-bin Log2 Histogram & EV100 Eye Adaptation compute passes.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ExposureUniform {
    /// `[exposure_ev100, min_ev100, max_ev100, dt]`
    pub params_a: [f32; 4],
    /// `[speed_up, speed_down, low_percent, high_percent]`
    pub params_b: [f32; 4],
    /// `[exposure_mode (0=Manual, 1=AutoHistogram), reset_flag, 0, 0]`
    pub flags: [u32; 4],
}

impl ExposureUniform {
    pub fn from_settings(post: &PostProcessSettings, dt: f32, reset: bool) -> Self {
        Self {
            params_a: [
                post.exposure_ev100.clamp(-10.0, 10.0),
                post.auto_min_ev100.clamp(-10.0, 10.0),
                post.auto_max_ev100.max(post.auto_min_ev100 + 0.5),
                dt.clamp(0.001, 0.25),
            ],
            params_b: [
                post.auto_speed_up.clamp(0.1, 20.0),
                post.auto_speed_down.clamp(0.1, 20.0),
                post.auto_low_percent.clamp(0.0, 0.8),
                post.auto_high_percent
                    .clamp((post.auto_low_percent + 0.05).min(0.95), 1.0),
            ],
            flags: [post.exposure_mode as u32, if reset { 1 } else { 0 }, 0, 0],
        }
    }
}

/// 16-byte GPU uniform for Dual-Filter Karis Bloom prefilter / downsample / upsample.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct BloomUniform {
    /// `[threshold, soft_knee, radius, mip_level_f32]`
    pub params: [f32; 4],
}

impl BloomUniform {
    pub fn from_settings(post: &PostProcessSettings) -> Self {
        Self {
            params: [
                post.bloom_threshold.clamp(0.0, 16.0),
                post.bloom_soft_knee.clamp(0.01, 1.0),
                post.bloom_radius.clamp(0.25, 3.0),
                0.0,
            ],
        }
    }
}

/// 64-byte GPU uniform for `pixel_stylize` & `final_composite` (2-Mode Pixel/HD-2D + LensFX + OETF).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct FinalCompositeUniform {
    /// `[bloom_intensity, vignette_intensity, chromatic_aberration, sharpen_strength]`
    pub params_a: [f32; 4],
    /// `[film_grain, apply_srgb_oetf, dither_8bit, frame_seed]`
    pub params_b: [f32; 4],
    /// `[virtual_w, virtual_h, output_w, output_h]`
    pub dims: [f32; 4],
    /// `[pipeline_mode (0=StylizedHdrToPixel, 1=Hd2dPbr), bloom_space, bloom_active, 0]`
    pub flags: [u32; 4],
}

impl FinalCompositeUniform {
    pub fn from_settings(
        settings: &RenderSettings,
        virtual_w: u32,
        virtual_h: u32,
        output_w: u32,
        output_h: u32,
        output_format: wgpu::TextureFormat,
        bloom_active: bool,
        frame_index: u64,
    ) -> Self {
        let apply_oetf = if output_format.is_srgb() { 0.0 } else { 1.0 };
        Self {
            params_a: [
                if bloom_active {
                    settings.post.bloom_intensity.clamp(0.0, 4.0)
                } else {
                    0.0
                },
                settings.post.vignette_intensity.clamp(0.0, 1.5),
                settings.post.chromatic_aberration.clamp(0.0, 4.0),
                settings.post.sharpen_strength.clamp(0.0, 2.0),
            ],
            params_b: [
                settings.post.film_grain.clamp(0.0, 0.5),
                apply_oetf,
                if settings.post.dither_8bit { 1.0 } else { 0.0 },
                (frame_index & 0xFFFF) as f32,
            ],
            dims: [
                virtual_w.max(1) as f32,
                virtual_h.max(1) as f32,
                output_w.max(1) as f32,
                output_h.max(1) as f32,
            ],
            flags: [
                settings.pipeline_mode as u32,
                settings.post.bloom_space as u32,
                if bloom_active { 1 } else { 0 },
                if settings.pipeline_mode == StylizationPipelineMode::Hd2dPbr {
                    1
                } else {
                    0
                },
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::render_settings::TonemapperKind;

    #[test]
    fn postfx_uniforms_match_wgsl_alignment() {
        assert_eq!(std::mem::size_of::<CombineLutUniform>(), 384);
        assert_eq!(std::mem::size_of::<ExposureUniform>(), 48);
        assert_eq!(std::mem::size_of::<BloomUniform>(), 16);
        assert_eq!(std::mem::size_of::<FinalCompositeUniform>(), 64);
    }

    #[test]
    fn combine_lut_signature_detects_color_edits() {
        let mut c = ColorManagementSettings::default();
        let sig_a = CombineLutUniform::from_settings(&c).signature();
        let sig_same = CombineLutUniform::from_settings(&c).signature();
        assert_eq!(sig_a, sig_same);

        c.tonemapper = TonemapperKind::AcesFilmic;
        let sig_b = CombineLutUniform::from_settings(&c).signature();
        assert_ne!(sig_a, sig_b);

        c.white_temp_k = 5000.0;
        let sig_c = CombineLutUniform::from_settings(&c).signature();
        assert_ne!(sig_b, sig_c);
    }

    #[test]
    fn non_srgb_output_format_enables_explicit_srgb_oetf() {
        let s = RenderSettings::default();
        let u_srgb = FinalCompositeUniform::from_settings(
            &s,
            320,
            200,
            960,
            600,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            true,
            0,
        );
        let u_unorm = FinalCompositeUniform::from_settings(
            &s,
            320,
            200,
            960,
            600,
            wgpu::TextureFormat::Bgra8Unorm,
            true,
            0,
        );
        assert_eq!(u_srgb.params_b[1], 0.0);
        assert_eq!(u_unorm.params_b[1], 1.0);
    }
}
