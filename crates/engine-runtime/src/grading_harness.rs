//! Film DI Color Grading Harness Runtime Bridge:
//! - Automatic `.cube` 3D LUT loading from VFS (`res://`) or local filesystem into
//!   `SplatRenderer::set_external_cube_lut` (zero per-pixel runtime overhead via `combine_lut.wgsl`)
//! - 2x2 Broadcast/DI Video Scopes PNG capture (`Luma Waveform` / `RGB Parade` / `Vectorscope + Skin I-Line` / `Histogram`)
//! - Style-agnostic DI Color Grading QC (`evaluate_color_grading_qc`)
//! - Client Screening review package generator (2x2 Scopes PNG + `Before (Ungraded) | After (Graded) | Diff` triptych)

use crate::host::EngineHost;
use engine_render_config::render_settings::{
    ColorGradingBand, ColorManagementSettings, CustomLutDomain, DebugView, ExposureMode,
    TonemapperKind, WorkingColorSpace,
};
use engine_render::cube_lut::{CubeLut3D, export_cube_lut_33, parse_cube_lut};
use engine_render::observability::{
    ColorGradingQcConfig, ColorGradingQcReport, ColorScopesTelemetry,
    compose_before_after_diff_triptych, evaluate_color_grading_qc, render_color_scopes_sheet,
    save_rgba8_png,
};
use std::path::{Path, PathBuf};

/// Artifact paths generated during a DI Color Grading Screening Review Package capture.
#[derive(Clone, Debug)]
pub struct GradingScreeningArtifacts {
    pub scopes_sheet_path: PathBuf,
    pub final_path: PathBuf,
    pub before_after_diff_path: Option<PathBuf>,
    pub telemetry: ColorScopesTelemetry,
}

/// Resolve & load a `.cube` text payload from VFS (`res://...`) or local/workspace filesystem.
pub fn load_cube_lut_from_uri(
    workspace_root: Option<&Path>,
    vfs: Option<&dyn engine_vfs::Vfs>,
    uri: &str,
) -> Result<CubeLut3D, String> {
    let trimmed = uri.trim();
    if trimmed.is_empty() {
        return Err("Empty .cube LUT URI".into());
    }
    let text = if let Some(v) = vfs {
        if let Ok(bytes) = v.read_res_bytes(trimmed) {
            String::from_utf8(bytes)
                .map_err(|e| format!("Invalid UTF-8 in VFS .cube '{trimmed}': {e}"))?
        } else {
            read_cube_from_disk(workspace_root, trimmed)?
        }
    } else {
        read_cube_from_disk(workspace_root, trimmed)?
    };
    parse_cube_lut(&text)
}

fn read_cube_from_disk(workspace_root: Option<&Path>, raw: &str) -> Result<String, String> {
    let stripped = raw.strip_prefix("res://").unwrap_or(raw);
    let direct = PathBuf::from(stripped);
    let candidate = if direct.is_absolute() {
        direct
    } else if let Some(root) = workspace_root {
        let joined = root.join(stripped);
        if joined.exists() { joined } else { direct }
    } else {
        direct
    };
    std::fs::read_to_string(&candidate)
        .map_err(|e| format!("Failed reading .cube LUT '{}': {e}", candidate.display()))
}

impl EngineHost {
    /// Synchronize `settings.color.custom_lut_uri` into `SplatRenderer`'s GPU `32^3 Rgba16Float`
    /// external `.cube` LUT texture (no-op when URI is unchanged).
    pub fn sync_external_cube_lut_from_settings(
        &mut self,
        queue: &wgpu::Queue,
        settings: &engine_render_config::render_settings::RenderSettings,
    ) {
        let desired = settings.color.custom_lut_uri.trim();
        if desired == self.renderer.loaded_external_cube_lut_uri() {
            if desired.is_empty() && !self.renderer.has_external_cube_lut() {
                return;
            }
            if !desired.is_empty() && self.renderer.has_external_cube_lut() {
                return;
            }
        }
        if desired.is_empty() {
            self.renderer.set_external_cube_lut(queue, "", None);
            return;
        }
        let ws_root = self.project.vfs.project_root().map(Path::to_path_buf);
        match load_cube_lut_from_uri(ws_root.as_deref(), Some(self.project.vfs.as_ref()), desired) {
            Ok(lut) => {
                self.renderer.set_external_cube_lut(queue, desired, Some(&lut));
            }
            Err(_) => {
                // Keep pipeline resilient on broken URI: clear GPU LUT to identity without panicking.
                self.renderer.set_external_cube_lut(queue, desired, None);
            }
        }
    }

    /// Build a clean neutral ACEScg / ACESFilmic DI grading baseline `ColorManagementSettings`
    /// (zeroes all 4 color wheels, sets D65 6500K neutral WB, clears custom LUT).
    pub fn neutral_di_baseline_color() -> ColorManagementSettings {
        ColorManagementSettings {
            working_space: WorkingColorSpace::AcesCg,
            tonemapper: TonemapperKind::AcesFilmic,
            white_temp_k: 6500.0,
            white_tint: 0.0,
            global: ColorGradingBand::default(),
            shadows: ColorGradingBand::default(),
            midtones: ColorGradingBand::default(),
            highlights: ColorGradingBand::default(),
            custom_lut_uri: String::new(),
            custom_lut_intensity: 1.0,
            custom_lut_domain: CustomLutDomain::SrgbDisplay,
            ..ColorManagementSettings::default()
        }
    }

    /// Lock Manual EV100 + ACEScg/ACESFilmic neutral color baseline and capture an ungraded
    /// `Before` reference frame + initial 2x2 Video Scopes sheet.
    pub fn init_grading_baseline_settings(&mut self) {
        self.state.settings.color = Self::neutral_di_baseline_color();
        self.state.settings.post.exposure_mode = ExposureMode::Manual;
    }

    /// Render the current scene frame and generate a 2x2 Broadcast/DI Video Scopes PNG + telemetry.
    pub fn capture_color_scopes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        out_path: &Path,
    ) -> Result<(u32, u32, ColorScopesTelemetry), String> {
        self.flush_pending_gpu_state(device, queue);
        let eff_cam = self.effective_camera();
        let mut eff_settings = self.effective_render_settings();
        eff_settings.debug_view = DebugView::Final;
        eff_settings.debug_config.compare_mode =
            engine_render_config::render_settings::DebugCompareMode::Single;
        self.sync_scene_lighting(&eff_settings);
        self.sync_external_cube_lut_from_settings(queue, &eff_settings);

        let w = width.clamp(160, 1920);
        let h = height.clamp(90, 1080);
        self.renderer.ensure_virtual_size(device, w, h, 1);
        let (fw, fh, final_rgba) = self.renderer.render_frame_to_rgba8(
            device,
            queue,
            &self.pool,
            &self.pool_splats_cpu,
            &eff_cam,
            &eff_settings,
            self.elapsed_anim,
            1,
        );
        render_color_scopes_sheet(fw, fh, &final_rgba, out_path)
    }

    /// Execute style-agnostic Film DI Color Grading QC (`Final` + `NanInfDetector` + `ColorGradingQcReport`).
    pub fn run_color_grading_qc(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        cfg: &ColorGradingQcConfig,
    ) -> Result<ColorGradingQcReport, String> {
        self.flush_pending_gpu_state(device, queue);
        let eff_cam = self.effective_camera();
        let mut eff_settings = self.effective_render_settings();
        eff_settings.debug_view = DebugView::Final;
        eff_settings.debug_config.compare_mode =
            engine_render_config::render_settings::DebugCompareMode::Single;
        self.sync_scene_lighting(&eff_settings);
        self.sync_external_cube_lut_from_settings(queue, &eff_settings);

        let w = width.clamp(160, 1920);
        let h = height.clamp(90, 1080);
        self.renderer.ensure_virtual_size(device, w, h, 1);
        let (fw, fh, final_rgba) = self.renderer.render_frame_to_rgba8(
            device,
            queue,
            &self.pool,
            &self.pool_splats_cpu,
            &eff_cam,
            &eff_settings,
            self.elapsed_anim,
            1,
        );
        let (_, _, nan_rgba) = self.renderer.render_retained_debug_rgba8(
            device,
            queue,
            &eff_settings,
            DebugView::NanInfDetector,
            1,
        );
        Ok(evaluate_color_grading_qc(
            fw,
            fh,
            &final_rgba,
            Some(&nan_rgba),
            &eff_settings,
            cfg,
        ))
    }

    /// Export current `ColorManagementSettings` (including any active external `.cube` LUT)
    /// to a standard 33^3 Iridas/DaVinci `.cube` file on disk.
    pub fn export_current_grade_cube_lut(
        &self,
        title: &str,
        out_path: &Path,
    ) -> Result<PathBuf, String> {
        let color = &self.state.settings.color;
        let ws_root = self.project.vfs.project_root().map(Path::to_path_buf);
        let ext_lut = if !color.custom_lut_uri.trim().is_empty() {
            load_cube_lut_from_uri(
                ws_root.as_deref(),
                Some(self.project.vfs.as_ref()),
                &color.custom_lut_uri,
            )
            .ok()
        } else {
            None
        };
        let cube_text = export_cube_lut_33(title, color, ext_lut.as_ref());
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed creating dir '{}': {e}", parent.display()))?;
            }
        }
        std::fs::write(out_path, cube_text)
            .map_err(|e| format!("Failed writing .cube LUT '{}': {e}", out_path.display()))?;
        Ok(out_path.to_path_buf())
    }

    /// Generate the Client Screening package: 2x2 Video Scopes PNG + Graded Final PNG +
    /// optional `Before (Ungraded) | After (Graded) | Diff` triptych.
    pub fn capture_grading_screening_package(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        artifacts_dir: &Path,
        seq: u64,
        before_path: Option<&Path>,
    ) -> Result<GradingScreeningArtifacts, String> {
        let screen_dir = artifacts_dir.join("grading_screening");
        let _ = std::fs::create_dir_all(&screen_dir);
        self.flush_pending_gpu_state(device, queue);

        let eff_cam = self.effective_camera();
        let mut eff_settings = self.effective_render_settings();
        eff_settings.debug_view = DebugView::Final;
        eff_settings.debug_config.compare_mode =
            engine_render_config::render_settings::DebugCompareMode::Single;
        self.sync_scene_lighting(&eff_settings);
        self.sync_external_cube_lut_from_settings(queue, &eff_settings);

        self.renderer.ensure_virtual_size(device, 640, 360, 1);
        let (fw, fh, final_rgba) = self.renderer.render_frame_to_rgba8(
            device,
            queue,
            &self.pool,
            &self.pool_splats_cpu,
            &eff_cam,
            &eff_settings,
            self.elapsed_anim,
            1,
        );
        let final_path = screen_dir.join(format!("graded_final_{seq:04}.png"));
        save_rgba8_png(&final_path, fw, fh, &final_rgba)?;

        let scopes_sheet_path = screen_dir.join(format!("video_scopes_{seq:04}.png"));
        let (_, _, telemetry) =
            render_color_scopes_sheet(fw, fh, &final_rgba, &scopes_sheet_path)?;

        let before_after_diff_path = if let Some(bp) = before_path.filter(|p| p.exists()) {
            let diff_p = screen_dir.join(format!("grading_before_after_diff_{seq:04}.png"));
            compose_before_after_diff_triptych(bp, &final_path, &diff_p)
                .ok()
                .map(|_| diff_p)
        } else {
            None
        };

        Ok(GradingScreeningArtifacts {
            scopes_sheet_path,
            final_path,
            before_after_diff_path,
            telemetry,
        })
    }
}
