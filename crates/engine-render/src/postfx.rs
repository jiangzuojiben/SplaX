use bytemuck::{Pod, Zeroable};
use engine_render_config::render_settings::{
    ColorManagementSettings, CustomLutDomain, GlyphAsciiSettings, PainterlyMedium,
    PainterlyReliefLightMode, PainterlySettings, PostProcessSettings, RenderSettings,
};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

pub const COLOR_LUT_DIM: u32 = 32;
pub const HISTOGRAM_BINS: u32 = 64;
/// Default fraction of the FFT grid width/height covered by a `bloom_radius = 1.0` kernel.
pub const BLOOM_KERNEL_BASE_COVERAGE: f32 = 0.75;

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
        Self::from_settings_with_ext(c, !c.custom_lut_uri.trim().is_empty())
    }

    pub fn from_settings_with_ext(c: &ColorManagementSettings, has_ext_lut: bool) -> Self {
        let shadows_max = c.shadows_max.clamp(0.01, 0.9);
        let highlights_min = c.highlights_min.clamp(shadows_max, 2.0);
        let ext_intensity = c.custom_lut_intensity.clamp(0.0, 1.0);
        let ext_mode = if has_ext_lut && ext_intensity > 1e-4 {
            match c.custom_lut_domain {
                CustomLutDomain::SrgbDisplay => 1u32,
                CustomLutDomain::LinearWorking => 2u32,
            }
        } else {
            0u32
        };
        Self {
            flags: [c.working_space as u32, c.tonemapper as u32, ext_mode, 0],
            film_a: [
                c.film.slope.clamp(0.1, 3.0),
                c.film.toe.clamp(0.05, 1.0),
                c.film.shoulder.clamp(0.05, 1.0),
                c.film.black_clip.clamp(0.0, 0.25),
            ],
            film_b: [
                c.film.white_clip.clamp(0.0, 0.25),
                c.white_temp_k.clamp(1000.0, 15000.0),
                c.white_tint.clamp(-1.0, 1.0),
                ext_intensity,
            ],
            smh_ranges: [
                shadows_max,
                highlights_min,
                c.highlights_max.max(highlights_min + 0.05),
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

/// Aspect-ratio-preserving active ROI inside the square `N x N` FFT grid with anti-wrap padding.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct BloomRoi {
    pub fft_n: u32,
    pub roi_w: u32,
    pub roi_h: u32,
    pub pad_x: u32,
    pub pad_y: u32,
}

/// Compute the largest aspect-ratio-preserving active viewport box inside `[N/8 .. 7N/8]`
/// so FFT convolution is 100% isotropic (circular kernels never stretch on 16:9 screens)
/// and guarantees at least `N/4` total zero-padding gutter against circular wrap-around.
pub fn compute_bloom_roi(virtual_w: u32, virtual_h: u32, fft_n: u32) -> BloomRoi {
    let n = fft_n.max(64);
    let min_pad = (n / 8).max(4);
    let max_active = n.saturating_sub(min_pad * 2).max(16);
    let vw = virtual_w.max(1) as f64;
    let vh = virtual_h.max(1) as f64;

    let (roi_w, roi_h) = if vw >= vh {
        let w = max_active;
        let h = ((w as f64) * vh / vw)
            .round()
            .clamp(8.0, max_active as f64) as u32;
        (w, h)
    } else {
        let h = max_active;
        let w = ((h as f64) * vw / vh)
            .round()
            .clamp(8.0, max_active as f64) as u32;
        (w, h)
    };

    let pad_x = (n - roi_w) / 2;
    let pad_y = (n - roi_h) / 2;
    BloomRoi {
        fft_n: n,
        roi_w,
        roi_h,
        pad_x,
        pad_y,
    }
}

/// 80-byte GPU uniform driving the UE5-style FFT Convolution Bloom kernel bake & 3-dispatch convolution.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ConvolutionBloomUniform {
    /// `[threshold, soft_knee, kernel_scale, scatter_dispersion]`
    pub params_a: [f32; 4],
    /// `[pre_filter_min, pre_filter_max, pre_filter_mult, firefly_clamp]`
    pub params_b: [f32; 4],
    /// `[center_u, center_v, inv_n2, kernel_base_coverage]`
    pub kernel_uv: [f32; 4],
    /// `[fft_n, roi_w, roi_h, pad_x | (pad_y << 16)]`
    pub dims_a: [u32; 4],
    /// `[kernel_src_w, kernel_src_h, 0, 0]`
    pub dims_b: [u32; 4],
}

impl ConvolutionBloomUniform {
    pub fn from_settings(
        post: &PostProcessSettings,
        virtual_w: u32,
        virtual_h: u32,
        kernel_src_w: u32,
        kernel_src_h: u32,
    ) -> (Self, BloomRoi) {
        let fft_n = post.bloom_fft_size.dim();
        let roi = compute_bloom_roi(virtual_w, virtual_h, fft_n);
        let pre_min = post.bloom_pre_filter_min.clamp(0.0, 64.0);
        let pre_max = post.bloom_pre_filter_max.clamp(0.0, 128.0);
        let pre_mult = post.bloom_pre_filter_mult.clamp(1.0, 16.0);
        let uniform = Self {
            params_a: [
                post.bloom_threshold.clamp(0.0, 16.0),
                post.bloom_soft_knee.clamp(0.01, 1.0),
                post.bloom_radius.clamp(0.1, 4.0),
                post.bloom_scatter_dispersion.clamp(0.25, 4.0),
            ],
            params_b: [pre_min, pre_max, pre_mult, 64.0],
            kernel_uv: [
                post.bloom_convolution_center[0].clamp(0.05, 0.95),
                post.bloom_convolution_center[1].clamp(0.05, 0.95),
                1.0 / ((fft_n as f32) * (fft_n as f32)),
                BLOOM_KERNEL_BASE_COVERAGE,
            ],
            dims_a: [
                fft_n,
                roi.roi_w,
                roi.roi_h,
                (roi.pad_x & 0xFFFF) | ((roi.pad_y & 0xFFFF) << 16),
            ],
            dims_b: [kernel_src_w.max(1), kernel_src_h.max(1), 0, 0],
        };
        (uniform, roi)
    }

    /// Dirty-cache signature for the GPU frequency-domain kernel spectrum.
    /// Changes ONLY when kernel asset pixels, FFT resolution, kernel scale, center UV, or dispersion change.
    pub fn kernel_bake_signature(&self, kernel_src_sig: u64) -> u64 {
        let mut h = DefaultHasher::new();
        kernel_src_sig.hash(&mut h);
        self.dims_a[0].hash(&mut h); // fft_n
        self.dims_b[0].hash(&mut h); // kernel_src_w
        self.dims_b[1].hash(&mut h); // kernel_src_h
        self.params_a[2].to_bits().hash(&mut h); // kernel_scale
        self.params_a[3].to_bits().hash(&mut h); // scatter_dispersion
        self.kernel_uv[0].to_bits().hash(&mut h); // center_u
        self.kernel_uv[1].to_bits().hash(&mut h); // center_v
        self.kernel_uv[3].to_bits().hash(&mut h); // kernel_base_coverage
        h.finish()
    }
}

/// 80-byte GPU uniform for `final_composite` (Pixel / Painterly + LensFX + OETF).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct FinalCompositeUniform {
    /// `[bloom_intensity, vignette_intensity, chromatic_aberration, sharpen_strength]`
    pub params_a: [f32; 4],
    /// `[film_grain, apply_srgb_oetf, dither_8bit, frame_seed]`
    pub params_b: [f32; 4],
    /// `[virtual_w, virtual_h, output_w, output_h]`
    pub dims: [f32; 4],
    /// `[pipeline_mode (0=StylizedHdrToPixel, 1=PainterlyImpasto, 2=GlyphAscii, 3=None), bloom_space, bloom_active, ca_mask_outline_group_id]`
    pub flags: [u32; 4],
    /// `[ca_dir_x, ca_dir_y, ca_mode (0=Radial, 1=DirectionalScanline), ca_one_sided]`
    pub ca_params: [f32; 4],
}

impl FinalCompositeUniform {
    #[allow(clippy::too_many_arguments)]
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
        let dx = settings.post.ca_dir_xy[0];
        let dy = settings.post.ca_dir_xy[1];
        let dlen = (dx * dx + dy * dy).sqrt();
        let (ndx, ndy) = if dlen > 1e-4 {
            (dx / dlen, dy / dlen)
        } else {
            (1.0, 0.0)
        };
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
                settings.post.ca_mask_outline_group_id as u32,
            ],
            ca_params: [
                ndx,
                ndy,
                settings.post.ca_mode as u32 as f32,
                if settings.post.ca_one_sided { 1.0 } else { 0.0 },
            ],
        }
    }
}

/// 16-byte aligned 80-byte GPU uniform for the native 3DGS Glyph/ASCII stylization pass.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GlyphAsciiUniform {
    /// `[virtual_w, virtual_h, cell_size_px, depth_edge_weight]`
    pub dims_cell: [f32; 4],
    /// `[fg_tint.r, fg_tint.g, fg_tint.b, fg_boost]`
    pub fg_tint_boost: [f32; 4],
    /// `[bg_color.r, bg_color.g, bg_color.b, bg_mix]`
    pub bg_color_mix: [f32; 4],
    /// `[jitter_stability, has_custom_atlas (0/1), atlas_cols, atlas_rows]`
    pub atlas_params: [f32; 4],
    /// `[charset_mode, color_mode, cell_size_px_u32, reserved]`
    pub flags: [u32; 4],
}

impl GlyphAsciiUniform {
    pub fn from_settings(
        g: &GlyphAsciiSettings,
        virtual_w: u32,
        virtual_h: u32,
        has_custom_atlas: bool,
    ) -> Self {
        let cell = g.cell_size_px.clamp(4, 24);
        Self {
            dims_cell: [
                virtual_w.max(1) as f32,
                virtual_h.max(1) as f32,
                cell as f32,
                g.depth_edge_weight.clamp(0.0, 2.0),
            ],
            fg_tint_boost: [
                srgb_to_linear_hdr(g.fg_tint[0], 4.0),
                srgb_to_linear_hdr(g.fg_tint[1], 4.0),
                srgb_to_linear_hdr(g.fg_tint[2], 4.0),
                g.fg_boost.clamp(0.2, 4.0),
            ],
            bg_color_mix: [
                srgb_to_linear_hdr(g.bg_color[0], 2.0),
                srgb_to_linear_hdr(g.bg_color[1], 2.0),
                srgb_to_linear_hdr(g.bg_color[2], 2.0),
                g.bg_mix.clamp(0.0, 1.0),
            ],
            atlas_params: [
                g.jitter_stability.clamp(0.0, 1.0),
                if has_custom_atlas { 1.0 } else { 0.0 },
                g.atlas_cols.clamp(1, 64) as f32,
                g.atlas_rows.clamp(1, 64) as f32,
            ],
            flags: [
                g.charset_mode as u32,
                g.color_mode as u32,
                cell,
                0,
            ],
        }
    }
}

fn srgb_to_linear_hdr(c: f32, max_val: f32) -> f32 {
    let x = c.clamp(0.0, max_val);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

fn srgb_to_linear_f32(c: f32) -> f32 {
    srgb_to_linear_hdr(c, 1.0)
}

/// 384-byte GPU uniform driving all passes of the 3DGS-Native Painterly 4.0 pipeline.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct PainterlyUniform {
    /// `[brush_size, brush_length, brush_thinness, brush_roundness]`
    pub brush_a: [f32; 4],
    /// `[brush_bend, brush_softness, bristle_density, grain_strength]`
    pub brush_b: [f32; 4],
    /// `[streak_length, edge_paint_load, paint_opacity, saturation_boost]`
    pub brush_c: [f32; 4],
    /// `[hue_variation, value_variation, flow_align_strength, depth_influence]`
    pub flow_a: [f32; 4],
    /// `[detail_influence, min_size_mult, max_size_mult, depth_adaptive_enabled]`
    pub flow_b: [f32; 4],
    /// `[relief_strength, impasto_specular, paper_strength, paper_scale]`
    pub impasto_a: [f32; 4],
    /// `[light_offset_x, light_offset_y, light_height, frame_margin_px]`
    pub impasto_b: [f32; 4],
    /// `[ink_r_lin, ink_g_lin, ink_b_lin, ink_outline_opacity]`
    pub ink_a: [f32; 4],
    /// `[ink_outline_thickness, ink_outline_handmade, flags_f32, watercolor_paper_reserve]`
    pub ink_b: [f32; 4],
    /// `[frame_r_lin, frame_g_lin, frame_b_lin, cpu_visible_splat_override]`
    pub frame_col: [f32; 4],
    /// `[history_retention, motion_repaint_threshold, mixbox_blend, relief_light_mode]`
    pub history_a: [f32; 4],
    /// `[relief_point_u, relief_point_v, history_valid, camera_reproject]`
    pub relief_point: [f32; 4],
    /// Per-zone HSV thresholds: `[hue_min, hue_max, sat_min, val_min]` for up to 4 zones.
    pub zone_bounds: [[f32; 4]; 4],
    /// Per-zone multipliers: `[brush_size_mult (0=disabled), bristle_density_mult, grain_mult, paint_opacity_mult]`.
    pub zone_mods: [[f32; 4]; 4],
    /// `[medium (0=Oil, 1=Impasto, 2=Watercolor, 3=AnimeCel), edge_overhang_px, watercolor_edge_darkening, watercolor_granulation]`
    pub medium_params: [f32; 4],
    /// `[anime_cel_steps (2..=5), anime_cel_softness, anime_rim_strength, anime_shadow_hatch]`
    pub anime_a: [f32; 4],
    /// `[anime_shadow_tint_r_lin, anime_shadow_tint_g_lin, anime_shadow_tint_b_lin, 0.0]`
    pub anime_b: [f32; 4],
    /// `[tile_l0, tile_l1, tile_l2, 0]` per-medium tile pyramid sizes in virtual pixels.
    pub seed_tiles: [u32; 4],
}

impl PainterlyUniform {
    pub fn from_settings(p: &PainterlySettings) -> Self {
        Self::from_settings_with_state(p, false, None)
    }

    pub fn from_settings_with_history(p: &PainterlySettings, history_valid: bool) -> Self {
        Self::from_settings_with_state(p, history_valid, None)
    }

    pub fn from_settings_with_state(
        p: &PainterlySettings,
        history_valid: bool,
        cpu_visible_count: Option<u32>,
    ) -> Self {
        let mut flags = 0u32;
        if p.ink_outline_enabled {
            flags |= 1 << 0;
        }
        if p.ink_over_paint {
            flags |= 1 << 1;
        }
        if p.frame_enabled {
            flags |= 1 << 2;
        }
        if p.history_enabled {
            flags |= 1 << 3;
        }
        let min_m = p.min_size_mult.clamp(0.25, 1.5);
        let max_m = p.max_size_mult.clamp(min_m, 3.0);
        let mut zone_bounds = [[0.0; 4]; 4];
        let mut zone_mods = [[0.0; 4]; 4];
        for (i, z) in p.brush_zones.iter().enumerate() {
            zone_bounds[i] = [
                z.hue_range[0].clamp(0.0, 1.0),
                z.hue_range[1].clamp(0.0, 1.0),
                z.sat_min.clamp(0.0, 1.0),
                z.val_min.clamp(0.0, 1.0),
            ];
            zone_mods[i] = if z.enabled {
                [
                    z.brush_size_mult.clamp(0.2, 3.0),
                    z.bristle_density_mult.clamp(0.2, 3.0),
                    z.grain_mult.clamp(0.0, 3.0),
                    z.paint_opacity_mult.clamp(0.1, 2.0),
                ]
            } else {
                [0.0, 1.0, 1.0, 1.0]
            };
        }
        let [tile_l0, tile_l1, tile_l2] = p.medium.tile_sizes();
        Self {
            brush_a: [
                p.brush_size.clamp(0.4, 3.5),
                p.brush_length.clamp(0.4, 3.0),
                p.brush_thinness.clamp(0.35, 3.0),
                p.brush_roundness.clamp(0.0, 1.0),
            ],
            brush_b: [
                p.brush_bend.clamp(0.0, 0.9),
                p.brush_softness.clamp(0.015, 0.5),
                p.bristle_density.clamp(4.0, 80.0),
                p.grain_strength.clamp(0.0, 2.5),
            ],
            brush_c: [
                p.streak_length.clamp(0.2, 4.0),
                p.edge_paint_load.clamp(0.0, 1.2),
                p.paint_opacity.clamp(0.1, 1.0),
                p.saturation_boost.clamp(0.5, 2.0),
            ],
            flow_a: [
                p.hue_variation.clamp(0.0, 0.25),
                p.value_variation.clamp(0.0, 0.35),
                p.flow_align_strength.clamp(0.0, 1.0),
                p.depth_influence.clamp(0.0, 1.0),
            ],
            flow_b: [
                p.detail_influence.clamp(0.0, 1.0),
                min_m,
                max_m,
                if p.depth_adaptive_enabled { 1.0 } else { 0.0 },
            ],
            impasto_a: [
                p.relief_strength.clamp(0.0, 2.0),
                p.impasto_specular.clamp(0.0, 1.0),
                p.paper_strength.clamp(0.0, 1.0),
                p.paper_scale.clamp(0.25, 4.0),
            ],
            impasto_b: [
                p.light_offset_xy[0].clamp(-3.0, 3.0),
                p.light_offset_xy[1].clamp(-3.0, 3.0),
                p.light_height.clamp(0.1, 3.0),
                p.frame_margin_px.clamp(0.0, 240.0),
            ],
            ink_a: [
                srgb_to_linear_f32(p.ink_outline_color_srgb[0]),
                srgb_to_linear_f32(p.ink_outline_color_srgb[1]),
                srgb_to_linear_f32(p.ink_outline_color_srgb[2]),
                p.ink_outline_opacity.clamp(0.0, 1.0),
            ],
            ink_b: [
                p.ink_outline_thickness.clamp(0.15, 4.0),
                p.ink_outline_handmade.clamp(0.0, 1.0),
                flags as f32,
                p.watercolor_paper_reserve.clamp(0.0, 1.0),
            ],
            frame_col: [
                srgb_to_linear_f32(p.frame_color_srgb[0]),
                srgb_to_linear_f32(p.frame_color_srgb[1]),
                srgb_to_linear_f32(p.frame_color_srgb[2]),
                cpu_visible_count.map(|n| n as f32).unwrap_or(-1.0),
            ],
            history_a: [
                p.history_retention.clamp(0.0, 0.98),
                p.motion_repaint_threshold.clamp(0.002, 1.0),
                p.mixbox_blend.clamp(0.0, 1.0),
                match p.relief_light_mode {
                    PainterlyReliefLightMode::SceneSun => 0.0,
                    PainterlyReliefLightMode::Point2D => 1.0,
                },
            ],
            relief_point: [
                p.relief_point_uv[0].clamp(0.0, 1.0),
                p.relief_point_uv[1].clamp(0.0, 1.0),
                if p.history_enabled && history_valid { 1.0 } else { 0.0 },
                if p.camera_reproject { 1.0 } else { 0.0 },
            ],
            zone_bounds,
            zone_mods,
            medium_params: [
                match p.medium {
                    PainterlyMedium::Oil => 0.0,
                    PainterlyMedium::Impasto => 1.0,
                    PainterlyMedium::Watercolor => 2.0,
                    PainterlyMedium::AnimeCel => 3.0,
                },
                p.edge_overhang_px.clamp(0.0, 10.0),
                p.watercolor_edge_darkening.clamp(0.0, 1.0),
                p.watercolor_granulation.clamp(0.0, 1.0),
            ],
            anime_a: [
                p.anime_cel_steps.clamp(2, 5) as f32,
                p.anime_cel_softness.clamp(0.02, 0.50),
                p.anime_rim_strength.clamp(0.0, 1.5),
                p.anime_shadow_hatch.clamp(0.0, 1.0),
            ],
            anime_b: [
                srgb_to_linear_f32(p.anime_shadow_tint_srgb[0]),
                srgb_to_linear_f32(p.anime_shadow_tint_srgb[1]),
                srgb_to_linear_f32(p.anime_shadow_tint_srgb[2]),
                0.0,
            ],
            seed_tiles: [tile_l0, tile_l1, tile_l2, 0],
        }
    }
}

/// 160-byte GPU uniform driving per-splat motion vector projection (`splat_raster.wgsl`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct TemporalUniform {
    pub prev_unjittered_vp: [[f32; 4]; 4],
    pub cur_unjittered_vp: [[f32; 4]; 4],
    /// `[cur_jitter_x, cur_jitter_y, prev_jitter_x, prev_jitter_y]` in render pixels.
    pub jitter_params: [f32; 4],
    /// `[history_valid (0|1), upscaler_mode, frame_index, 0]`
    pub flags: [u32; 4],
}

/// 144-byte GPU uniform driving TAA / FSR 1.0 EASU / FSR 2 Temporal / FSR RCAS passes.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct UpscalerUniform {
    /// `[render_w, render_h, target_w, target_h]`
    pub dims: [f32; 4],
    /// `[taa_blend_factor, taa_variance_clamp_gamma, taa_reactive_weight, fsr_rcas_sharpness]`
    pub params: [f32; 4],
    /// `[cur_jitter_x / render_w, cur_jitter_y / render_h, prev_jitter_x / render_w, prev_jitter_y / render_h]`
    pub jitter_uv: [f32; 4],
    /// `[history_valid (0|1), upscaler_mode, flags (bit0=rcas, bit1=stochastic_alpha), frame_index]`
    pub flags: [u32; 4],
    /// Analytical sky/background reprojection: `prev_unjittered_vp * cur_unjittered_vp.inverse()`.
    pub sky_reproj: [[f32; 4]; 4],
    /// `[near, far, is_ortho (0|1), static_camera (0|1)]`
    pub cam_params: [f32; 4],
}

impl UpscalerUniform {
    #[allow(clippy::too_many_arguments)]
    pub fn from_settings(
        post: &PostProcessSettings,
        render_w: u32,
        render_h: u32,
        target_w: u32,
        target_h: u32,
        cur_jitter_px: [f32; 2],
        prev_jitter_px: [f32; 2],
        history_valid: bool,
        frame_index: u32,
        sky_reproj: [[f32; 4]; 4],
        cam_params: [f32; 4],
    ) -> Self {
        let rw = render_w.max(1) as f32;
        let rh = render_h.max(1) as f32;
        let tw = target_w.max(1) as f32;
        let th = target_h.max(1) as f32;
        let rcas_sharp = post.fsr_rcas_sharpness.clamp(0.0, 1.0);
        Self {
            dims: [rw, rh, tw, th],
            params: [
                post.taa_blend_factor.clamp(0.05, 0.98),
                post.taa_variance_clamp_gamma.clamp(0.5, 3.0),
                post.taa_reactive_weight.clamp(0.0, 1.0),
                rcas_sharp,
            ],
            jitter_uv: [
                cur_jitter_px[0] / rw,
                cur_jitter_px[1] / rh,
                prev_jitter_px[0] / rw,
                prev_jitter_px[1] / rh,
            ],
            flags: [
                if history_valid { 1 } else { 0 },
                post.upscaler_mode as u32,
                if rcas_sharp > 1e-4 { 1 } else { 0 },
                frame_index,
            ],
            sky_reproj,
            cam_params,
        }
    }
}

/// 80-byte GPU uniform driving 3-pass Depth of Field (`dof_coc`, `dof_gather`, `dof_combine`).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct DofUniform {
    /// `[focus_distance, focal_length_m, aperture_f_stop, sensor_height_m]`
    pub lens_params: [f32; 4],
    /// `[max_blur_px, bokeh_blades_f32, highlight_boost, near_blur_scale]`
    pub bokeh_params: [f32; 4],
    /// `[tilt_center_u, tilt_center_v, cos(angle), sin(angle)]`
    pub tilt_a: [f32; 4],
    /// `[tilt_half_band_width, tilt_falloff, tilt_max_blur_px, far_blur_scale]`
    pub tilt_b: [f32; 4],
    /// `[target_w, target_h, dof_mode, dof_stage]`
    pub dims_flags: [u32; 4],
}

impl DofUniform {
    pub fn from_settings(
        post: &PostProcessSettings,
        target_w: u32,
        target_h: u32,
        cam_fov_y_deg: f32,
    ) -> Self {
        let d = &post.dof;
        let sensor_h_m = (d.sensor_height_mm * 0.001).clamp(0.004, 0.1);
        let focal_m = if d.focal_length_mm > 0.0 {
            (d.focal_length_mm * 0.001).clamp(0.008, 0.8)
        } else {
            let half_fov = (cam_fov_y_deg.clamp(10.0, 120.0) * 0.5).to_radians();
            (0.5 * sensor_h_m / half_fov.tan().max(1e-3)).clamp(0.008, 0.8)
        };
        let angle = d.tilt_angle_deg.to_radians();
        let (sin_a, cos_a) = angle.sin_cos();
        Self {
            lens_params: [
                d.focus_distance.clamp(0.05, 500.0),
                focal_m,
                d.aperture_f_stop.clamp(0.7, 32.0),
                sensor_h_m,
            ],
            bokeh_params: [
                d.max_blur_radius_px.clamp(1.0, 48.0),
                if d.bokeh_blades >= 5 {
                    d.bokeh_blades.min(12) as f32
                } else {
                    0.0
                },
                d.bokeh_highlight_boost.clamp(0.0, 8.0),
                d.near_blur_scale.clamp(0.0, 4.0),
            ],
            tilt_a: [
                d.tilt_focus_center[0].clamp(0.0, 1.0),
                d.tilt_focus_center[1].clamp(0.0, 1.0),
                cos_a,
                sin_a,
            ],
            tilt_b: [
                (d.tilt_band_width * 0.5).clamp(0.0, 0.5),
                d.tilt_falloff.clamp(0.01, 1.0),
                d.tilt_max_blur_px.clamp(0.0, 48.0),
                d.far_blur_scale.clamp(0.0, 4.0),
            ],
            dims_flags: [
                target_w.max(1),
                target_h.max(1),
                d.mode as u32,
                d.stage as u32,
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_render_config::render_settings::TonemapperKind;

    #[test]
    fn postfx_uniforms_match_wgsl_alignment() {
        assert_eq!(std::mem::size_of::<CombineLutUniform>(), 384);
        assert_eq!(std::mem::size_of::<ExposureUniform>(), 48);
        assert_eq!(std::mem::size_of::<ConvolutionBloomUniform>(), 80);
        assert_eq!(std::mem::size_of::<FinalCompositeUniform>(), 80);
        assert_eq!(std::mem::size_of::<PainterlyUniform>(), 384);
        assert_eq!(std::mem::size_of::<TemporalUniform>(), 160);
        assert_eq!(std::mem::size_of::<UpscalerUniform>(), 144);
        assert_eq!(std::mem::size_of::<DofUniform>(), 80);
    }

    #[test]
    fn convolution_bloom_roi_and_kernel_signature_behave_deterministically() {
        // 16:9 landscape at 512 FFT -> isotropic ROI with >= 64px border padding
        let roi = compute_bloom_roi(1280, 720, 512);
        assert_eq!(roi.roi_w, 384);
        assert_eq!(roi.roi_h, 216);
        assert_eq!(roi.pad_x, 64);
        assert_eq!(roi.pad_y, 148);
        assert!(roi.pad_x + roi.roi_w <= 512);
        assert!(roi.pad_y + roi.roi_h <= 512);

        // Portrait viewport
        let roi_p = compute_bloom_roi(540, 960, 256);
        assert_eq!(roi_p.roi_h, 192);
        assert_eq!(roi_p.roi_w, 108);
        assert!(roi_p.pad_x >= 32 && roi_p.pad_y >= 32);

        // Dirty-cache signature ignores threshold/intensity but catches kernel scale/center/dispersion/FFT size
        let mut post = PostProcessSettings::default();
        let (u0, _) = ConvolutionBloomUniform::from_settings(&post, 320, 200, 256, 256);
        let sig0 = u0.kernel_bake_signature(42);

        post.bloom_threshold = 2.0;
        post.bloom_intensity = 0.8;
        let (u1, _) = ConvolutionBloomUniform::from_settings(&post, 320, 200, 256, 256);
        assert_eq!(sig0, u1.kernel_bake_signature(42));

        post.bloom_radius = 1.5;
        let (u2, _) = ConvolutionBloomUniform::from_settings(&post, 320, 200, 256, 256);
        assert_ne!(sig0, u2.kernel_bake_signature(42));

        assert_ne!(
            u2.kernel_bake_signature(42),
            u2.kernel_bake_signature(43),
            "kernel asset change must invalidate cached spectrum"
        );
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
        assert_eq!(std::mem::size_of::<GlyphAsciiUniform>(), 80);
        assert_eq!(std::mem::align_of::<GlyphAsciiUniform>(), 4);
    }

    #[test]
    fn glyph_ascii_uniform_linearizes_srgb_tint_and_bg() {
        assert_eq!(std::mem::size_of::<GlyphAsciiUniform>(), 80);
        let mut g = GlyphAsciiSettings::default();
        g.fg_tint = [0.5, 0.0, 1.0];
        g.bg_color = [0.5, 0.0, 1.0];
        let u = GlyphAsciiUniform::from_settings(&g, 640, 360, false);
        assert!((u.fg_tint_boost[0] - 0.21404114).abs() < 1e-4);
        assert_eq!(u.fg_tint_boost[1], 0.0);
        assert!((u.fg_tint_boost[2] - 1.0).abs() < 1e-5);
        assert!((u.bg_color_mix[0] - 0.21404114).abs() < 1e-4);
        assert_eq!(u.bg_color_mix[1], 0.0);
        assert!((u.bg_color_mix[2] - 1.0).abs() < 1e-5);
    }
}
