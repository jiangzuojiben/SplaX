//! Runtime bridge connecting `engine-cinematics` (`VirtualCameraComp`, `CameraBrainComp`, `SequencerComp`)
//! to `EngineHost` ECS worlds, `WorldSpatialCache` SpringArm collision, `AnimPlayerComp`,
//! `DirectionalLightComp` / `RenderSettings`, `AudioEngine`, `LuauRuntime`, and offline trailer export.

use crate::host::EngineHost;
use engine_anim::AnimPlayerComp;
use engine_cinematics::{
    CameraAimMode, CameraBodyMode, CameraBrainComp, CameraDebugTelemetry, CameraWorldInput,
    ResolvedCameraPose, SequenceAsset, SequenceEvalOutput, SequenceImpulse, SequencerComp,
    TrackBinding, VirtualCameraComp, VirtualCameraSnapshot, evaluate_sequence_scrub,
    step_sequencer,
};
use engine_curve::{ArcLengthLut, Easing, SplineComp};
use engine_ecs::components::{
    CameraComp, DirectionalLightComp, EffectiveActive, EntityId, GlobalTransform, Name,
    PointLightComp, RectLightComp, SpotLightComp, Tags, Transform,
};
use engine_ecs::world::GameWorld;
use engine_scene::spatial::WorldSpatialCache;
use crate::script_shim::{ScriptCameraAction, ScriptSequenceAction};
use engine_splat::PixelMaterialComp;
use glam::{Mat4, Vec3};
use serde::{Deserialize, Serialize};
use std::cell::OnceCell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

struct CachedSequenceEntry {
    mtime: Option<SystemTime>,
    file_len: Option<u64>,
    asset: Arc<SequenceAsset>,
}

static SEQUENCE_ASSET_CACHE: OnceLock<Mutex<HashMap<String, CachedSequenceEntry>>> =
    OnceLock::new();

/// Recorded impulse event emitted by a Level Sequencer (used for `sequence_manifest.json` & tests).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CinematicsEventRecord {
    pub sim_time: f32,
    pub seq_time: f32,
    pub kind: String,
    pub name: String,
    pub entity: Option<u64>,
    pub detail: serde_json::Value,
}

/// Per-frame telemetry entry written into `sequence_manifest.json` by `splax seq render`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SequenceManifestFrame {
    pub frame: u32,
    pub time: f32,
    pub file: String,
    pub active_camera: Option<u64>,
    pub camera_eye: [f32; 3],
    pub camera_target: [f32; 3],
    pub fov_y_deg: f32,
    pub roll_deg: f32,
    pub spring_arm_clipped: bool,
    pub events: Vec<CinematicsEventRecord>,
}

/// Complete manifest exported alongside PNG frames / Contact Sheet / WAV sidecar.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SequenceManifest {
    pub sequence_name: String,
    pub duration: f32,
    pub fps: f32,
    pub width: u32,
    pub height: u32,
    pub frame_count: u32,
    pub contact_sheet: Option<String>,
    pub audio_wav: Option<String>,
    pub frames: Vec<SequenceManifestFrame>,
}

/// Options for headless deterministic offline sequence trailer rendering (`splax seq render`).
#[derive(Clone, Debug)]
pub struct SequenceRenderOptions {
    pub sequencer_entity: Option<EntityId>,
    pub sequence_asset: Option<SequenceAsset>,
    pub out_dir: PathBuf,
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    pub warmup_frames: u32,
    pub sheet_cols: Option<u32>,
    pub audio_wav: Option<PathBuf>,
    pub write_frames: bool,
}

impl Default for SequenceRenderOptions {
    fn default() -> Self {
        Self {
            sequencer_entity: None,
            sequence_asset: None,
            out_dir: PathBuf::from("out_seq"),
            width: 640,
            height: 360,
            fps: 12.0,
            warmup_frames: 2,
            sheet_cols: Some(4),
            audio_wav: None,
            write_frames: true,
        }
    }
}

/// Resolve a portable `TrackBinding` against any `GameWorld`.
pub fn resolve_track_binding(
    world: &GameWorld,
    self_entity: EntityId,
    binding: &TrackBinding,
) -> Option<EntityId> {
    match binding {
        TrackBinding::SelfEntity => Some(self_entity),
        TrackBinding::EntityId(id) => {
            let eid = EntityId(*id);
            world.hecs_entity(eid).map(|_| eid)
        }
        TrackBinding::EntityName(target_name) => {
            let mut best: Option<EntityId> = None;
            for (_, (&id, nm)) in world.ecs.query::<(&EntityId, &Name)>().iter() {
                if nm.0.eq_ignore_ascii_case(target_name)
                    && best.map(|b| id.0 < b.0).unwrap_or(true)
                {
                    best = Some(id);
                }
            }
            best
        }
        TrackBinding::Tag(tag) => {
            let mut best: Option<EntityId> = None;
            for (_, (&id, tags)) in world.ecs.query::<(&EntityId, &Tags)>().iter() {
                if tags.has(tag) && best.map(|b| id.0 < b.0).unwrap_or(true) {
                    best = Some(id);
                }
            }
            best
        }
    }
}

fn parse_easing_name(name: &str) -> Easing {
    match name.trim().to_ascii_lowercase().as_str() {
        "linear" => Easing::Linear,
        "ease_in" | "easein" | "quad_in" => Easing::EaseIn,
        "ease_out" | "easeout" | "quad_out" => Easing::EaseOut,
        "ease_in_out" | "easeinout" | "smoothstep" => Easing::EaseInOut,
        "step" | "cut" => Easing::Step,
        _ => Easing::EaseInOut,
    }
}

impl EngineHost {
    /// Load a `.seq.ron` asset from the sandboxed project VFS (`res://...`) or filesystem path,
    /// returning a cached `Arc<SequenceAsset>` keyed by `(vfs_root, uri, mtime, file_len)` so
    /// 60 Hz Sequencer ticks perform zero disk reads and zero RON parses!
    pub fn load_sequence_arc_from_vfs(&self, uri: &str) -> Option<Arc<SequenceAsset>> {
        let trimmed = uri.trim();
        if trimmed.is_empty() || trimmed.starts_with("inline://") {
            return None;
        }
        let vfs_key = self
            .project
            .vfs
            .project_root()
            .map(|p| p.to_string_lossy().into_owned())
            .or_else(|| {
                self.project
                    .pak_path
                    .as_ref()
                    .map(|p| format!("pak:{}", p.display()))
            })
            .unwrap_or_else(|| format!("vfs:{:p}", Arc::as_ptr(&self.project.vfs) as *const ()));
        let cache_key = format!("{vfs_key}|{trimmed}");

        let meta_path = self
            .project
            .vfs
            .resolve_native_path(trimmed)
            .or_else(|| {
                let p = Path::new(trimmed);
                p.exists().then(|| p.to_path_buf())
            });
        let (cur_mtime, cur_len) = meta_path
            .as_deref()
            .and_then(|p| std::fs::metadata(p).ok())
            .map(|m| (m.modified().ok(), Some(m.len())))
            .unwrap_or((None, None));

        let cache = SEQUENCE_ASSET_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Ok(guard) = cache.lock() {
            if let Some(entry) = guard.get(&cache_key) {
                if entry.mtime == cur_mtime && entry.file_len == cur_len {
                    return Some(Arc::clone(&entry.asset));
                }
            }
        }

        let mut loaded: Option<SequenceAsset> = None;
        if let Ok(src) = self.project.vfs.read_res_string(trimmed) {
            if let Ok(mut asset) = SequenceAsset::from_ron(&src) {
                asset.sanitize();
                loaded = Some(asset);
            }
        }
        if loaded.is_none() {
            let p = Path::new(trimmed);
            if p.exists() {
                if let Ok(src) = std::fs::read_to_string(p) {
                    if let Ok(mut asset) = SequenceAsset::from_ron(&src) {
                        asset.sanitize();
                        loaded = Some(asset);
                    }
                }
            }
        }

        let arc = Arc::new(loaded?);
        if let Ok(mut guard) = cache.lock() {
            if guard.len() >= 256 {
                guard.clear();
            }
            guard.insert(
                cache_key,
                CachedSequenceEntry {
                    mtime: cur_mtime,
                    file_len: cur_len,
                    asset: Arc::clone(&arc),
                },
            );
        }
        Some(arc)
    }

    /// Load a `.seq.ron` asset from the sandboxed project VFS (`res://...`) or filesystem path.
    pub fn load_sequence_from_vfs(&self, uri: &str) -> Option<SequenceAsset> {
        self.load_sequence_arc_from_vfs(uri).map(|a| (*a).clone())
    }

    fn resolve_sequencer_asset_arc(&self, comp: &SequencerComp) -> Option<Arc<SequenceAsset>> {
        if !comp.sequence_uri.trim().is_empty() {
            if let Some(a) = self.load_sequence_arc_from_vfs(&comp.sequence_uri) {
                return Some(a);
            }
        }
        comp.inline_asset.as_ref().map(|a| Arc::new(a.clone()))
    }

    /// Resolve a `SequencerComp`'s `SequenceAsset` (preferring VFS URI if present, else inline asset).
    pub fn resolve_sequencer_asset(&self, comp: &SequencerComp) -> Option<SequenceAsset> {
        self.resolve_sequencer_asset_arc(comp).map(|a| (*a).clone())
    }

    /// List all `VirtualCameraComp` entities (plus legacy `CameraComp` mapped as priority-0 fallback).
    pub fn list_virtual_cameras(&self) -> Vec<VirtualCameraSnapshot> {
        let world = self.active_world();
        let active_id = self.camera_brain.active_vcam;
        let mut out = Vec::new();
        for (_, (&id, &eff, nm, vc)) in world
            .ecs
            .query::<(&EntityId, &EffectiveActive, Option<&Name>, &VirtualCameraComp)>()
            .iter()
        {
            let name = nm
                .map(|n| n.0.clone())
                .unwrap_or_else(|| format!("Entity_{}", id.0));
            out.push(VirtualCameraSnapshot {
                entity_id: id.0,
                name,
                priority: vc.priority,
                enabled: vc.enabled && eff.0,
                is_active: active_id == Some(id.0),
                player_index: vc.player_index,
                projection: vc.lens.projection,
                fov_y_deg: vc.lens.fov_y_deg,
                roll_deg: vc.lens.roll_deg,
            });
        }
        for (_, (&id, &eff, nm, cc, vc_opt)) in world
            .ecs
            .query::<(
                &EntityId,
                &EffectiveActive,
                Option<&Name>,
                &CameraComp,
                Option<&VirtualCameraComp>,
            )>()
            .iter()
        {
            if vc_opt.is_some() {
                continue;
            }
            let name = nm
                .map(|n| n.0.clone())
                .unwrap_or_else(|| format!("Entity_{}", id.0));
            out.push(VirtualCameraSnapshot {
                entity_id: id.0,
                name,
                priority: 0,
                enabled: eff.0,
                is_active: active_id == Some(id.0),
                player_index: 0,
                projection: cc.projection,
                fov_y_deg: cc.fov_y_deg,
                roll_deg: 0.0,
            });
        }
        out.sort_by(|a, b| b.priority.cmp(&a.priority).then_with(|| a.entity_id.cmp(&b.entity_id)));
        out
    }

    /// Activate auto-playing `SequencerComp` entities when entering Play mode.
    pub fn start_auto_play_sequencers(&mut self) {
        self.camera_brain.reset();
        self.cinematics_events.clear();
        self.edit_seq_preview_camera = None;
        self.edit_seq_preview_settings = None;
        if let Some(ref mut pw) = self.play_world {
            for (_, (&eff, seq)) in pw
                .ecs
                .query_mut::<(&EffectiveActive, &mut SequencerComp)>()
            {
                if !eff.0 {
                    continue;
                }
                seq.reset_runtime();
                if seq.auto_play {
                    seq.runtime.playing = true;
                    seq.runtime.direction = 1.0;
                }
            }
        }
    }

    /// Apply Luau `ctx.camera.*` virtual-camera actions and `ctx.sequence.*` actions.
    pub fn apply_script_cinematics_actions(
        &mut self,
        cam_actions: &[ScriptCameraAction],
        seq_actions: &[ScriptSequenceAction],
    ) {
        for act in cam_actions {
            match act {
                ScriptCameraAction::SetVirtualPriority { entity, priority } => {
                    if let Some(ref mut pw) = self.play_world {
                        if let Some(e) = pw.hecs_entity(*entity) {
                            if let Ok(mut vc) = pw.ecs.get::<&mut VirtualCameraComp>(e) {
                                vc.priority = *priority;
                            }
                        }
                    }
                }
                ScriptCameraAction::BlendTo {
                    entity,
                    duration,
                    easing,
                } => {
                    self.camera_brain.request_blend(
                        entity.0,
                        *duration,
                        parse_easing_name(easing),
                    );
                }
                ScriptCameraAction::AddTrauma { amount } => {
                    self.camera_brain.add_trauma(*amount);
                }
                ScriptCameraAction::SetDolly { entity, path_t } => {
                    if let Some(ref mut pw) = self.play_world {
                        if let Some(e) = pw.hecs_entity(*entity) {
                            if let Ok(mut vc) = pw.ecs.get::<&mut VirtualCameraComp>(e) {
                                if let CameraBodyMode::DollyOnSpline {
                                    path_t: ref mut pt, ..
                                } = vc.body
                                {
                                    *pt = path_t.clamp(0.0, 1.0);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        if let Some(ref mut pw) = self.play_world {
            for act in seq_actions {
                match act {
                    ScriptSequenceAction::Play { entity } => {
                        if let Some(e) = pw.hecs_entity(*entity) {
                            if let Ok(mut seq) = pw.ecs.get::<&mut SequencerComp>(e) {
                                seq.runtime.playing = true;
                                seq.runtime.completed = false;
                                if seq.runtime.direction == 0.0 {
                                    seq.runtime.direction = 1.0;
                                }
                            }
                        }
                    }
                    ScriptSequenceAction::Pause { entity } => {
                        if let Some(e) = pw.hecs_entity(*entity) {
                            if let Ok(mut seq) = pw.ecs.get::<&mut SequencerComp>(e) {
                                seq.runtime.playing = false;
                            }
                        }
                    }
                    ScriptSequenceAction::Stop { entity } => {
                        if let Some(e) = pw.hecs_entity(*entity) {
                            if let Ok(mut seq) = pw.ecs.get::<&mut SequencerComp>(e) {
                                seq.reset_runtime();
                            }
                        }
                        self.camera_brain.clear_forced_vcam();
                    }
                    ScriptSequenceAction::Seek { entity, time } => {
                        if let Some(e) = pw.hecs_entity(*entity) {
                            if let Ok(mut seq) = pw.ecs.get::<&mut SequencerComp>(e) {
                                seq.runtime.time = time.max(0.0);
                                seq.runtime.prev_time = seq.runtime.time;
                            }
                        }
                    }
                }
            }
        }
    }

    /// Step all active `SequencerComp`s and the Cinemachine `CameraBrainRuntime` in `play_world`
    /// (called in the frame schedule after Animation and before Render).
    pub fn step_sequencers_and_camera_brain(
        &mut self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        dt: f32,
    ) {
        let Some(mut pw) = self.play_world.take() else {
            return;
        };

        let mut any_transform_changed = false;
        let mut all_outputs: Vec<(EntityId, SequenceEvalOutput)> = Vec::new();

        // 1. Step all active SequencerComp entities via sparse hecs query (checking playing BEFORE loading .seq.ron!)
        let mut seq_ids: Vec<(EntityId, engine_ecs::hecs::Entity)> = pw
            .ecs
            .query::<(&EntityId, &EffectiveActive, &SequencerComp)>()
            .iter()
            .filter_map(|(e, (&id, &eff, seq))| {
                (eff.0 && (seq.runtime.playing || seq.runtime.time > 0.0 || seq.auto_play))
                    .then_some((id, e))
            })
            .collect();
        seq_ids.sort_unstable_by_key(|(id, _)| id.0);

        for (sid, se) in seq_ids {
            let asset_opt = pw
                .ecs
                .get::<&SequencerComp>(se)
                .ok()
                .and_then(|s| self.resolve_sequencer_asset_arc(&s));
            let Some(asset) = asset_opt else {
                continue;
            };
            let resolver = |uri: &str| self.load_sequence_from_vfs(uri);
            let eval_out = {
                let Ok(mut seq) = pw.ecs.get::<&mut SequencerComp>(se) else {
                    continue;
                };
                if !seq.runtime.playing && seq.runtime.time <= 0.0 && !seq.auto_play {
                    continue;
                }
                step_sequencer(&mut seq, &asset, dt, &resolver)
            };
            all_outputs.push((sid, eval_out));
        }

        // 2. Apply State + Impulse outputs onto play_world, AudioEngine, CameraBrain, and RenderSettings
        let mut settings_changed = false;
        for (sid, out) in all_outputs {
            let mut cam_override_lens: Option<(EntityId, Option<f32>, Option<f32>)> = None;
            if let Some(ref cut) = out.camera_cut {
                if let Some(cam_eid) = resolve_track_binding(&pw, sid, &cut.camera_binding) {
                    self.camera_brain
                        .request_blend(cam_eid.0, cut.blend_in_sec, cut.blend_easing);
                    if cut.trauma_impulse > 1e-4 {
                        self.camera_brain.add_trauma(cut.trauma_impulse);
                    }
                    cam_override_lens =
                        Some((cam_eid, cut.fov_override, cut.roll_deg_override));
                }
            }
            if let Some((cam_eid, fov_o, roll_o)) = cam_override_lens {
                if let Some(ce) = pw.hecs_entity(cam_eid) {
                    if let Ok(mut vc) = pw.ecs.get::<&mut VirtualCameraComp>(ce) {
                        if let Some(fov) = fov_o {
                            vc.lens.fov_y_deg = fov.clamp(10.0, 140.0);
                        }
                        if let Some(roll) = roll_o {
                            vc.lens.roll_deg = roll.clamp(-180.0, 180.0);
                        }
                    }
                }
            }

            if self.apply_sequence_state_to_world(&mut pw, sid, &out, &mut settings_changed) {
                any_transform_changed = true;
            }

            // Dispatch forward-crossing impulses
            for imp in &out.impulses {
                self.dispatch_sequence_impulse(&pw, sid, out.evaluated_time, imp);
            }
        }

        if any_transform_changed {
            pw.rebuild_children_and_transforms();
            self.sync_play_world_instances_o1(queue, &pw);
            self.play_world_visuals_dirty = true;
        }
        let _ = settings_changed;

        // 3. Step Cinemachine CameraBrainRuntime against WorldSpatialCache (SpringArm anti-clipping!)
        // Reconcile any subframe high-FPS render camera stepping so total elapsed damping time stays exact.
        let sub_dt = std::mem::take(&mut self.camera_brain_subframe_dt);
        let cam_dt = if dt > 0.0 {
            if sub_dt > 0.0 {
                (dt - sub_dt).max(0.0005)
            } else {
                dt
            }
        } else {
            0.0
        };
        self.step_camera_brain_for_world(&pw, cam_dt);

        self.play_world = Some(pw);
    }

    fn apply_sequence_state_to_world(
        &mut self,
        world: &mut GameWorld,
        seq_entity: EntityId,
        out: &SequenceEvalOutput,
        settings_changed: &mut bool,
    ) -> bool {
        let mut transform_changed = false;

        // Transform tracks (TRS keyframes or SplineRail progress)
        for tr_ev in &out.transforms {
            let Some(eid) = resolve_track_binding(world, seq_entity, &tr_ev.binding) else {
                continue;
            };
            let spline_sample = tr_ev
                .spline_rail_binding
                .as_ref()
                .zip(tr_ev.spline_t)
                .and_then(|(sb, st)| {
                    let sp_id = resolve_track_binding(world, seq_entity, sb)?;
                    let se = world.hecs_entity(sp_id)?;
                    let global = world
                        .ecs
                        .get::<&GlobalTransform>(se)
                        .map(|g| g.0)
                        .unwrap_or(Mat4::IDENTITY);
                    let sp = world.ecs.get::<&SplineComp>(se).ok()?;
                    let lut = sp.lut_readonly();
                    Some(lut.sample_normalized(st).transform_world(global))
                });
            if let Some(e) = world.hecs_entity(eid) {
                if let Ok(mut tr) = world.ecs.get::<&mut Transform>(e) {
                    if let Some(ws) = spline_sample {
                        tr.pos = ws.pos;
                        transform_changed = true;
                    }
                    if let Some(p) = tr_ev.pos {
                        tr.pos = p;
                        transform_changed = true;
                    }
                    if let Some(r) = tr_ev.rot_deg {
                        tr.rot_deg = r;
                        transform_changed = true;
                    }
                    if let Some(s) = tr_ev.scale {
                        tr.scale = s;
                        transform_changed = true;
                    }
                }
            }
        }

        // Skeletal animation tracks (deterministic absolute clip time)
        for anim_ev in &out.skeletal_anims {
            let Some(eid) = resolve_track_binding(world, seq_entity, &anim_ev.binding) else {
                continue;
            };
            if let Some(e) = world.hecs_entity(eid) {
                if let Ok(mut ap) = world.ecs.get::<&mut AnimPlayerComp>(e) {
                    ap.current_state = anim_ev.clip_name.clone();
                    ap.default_clip = Some(anim_ev.clip_name.clone());
                    ap.state_time = anim_ev.local_time;
                }
            }
        }

        // Lighting & RenderSettings tracks
        for ls in &out.lighting_styles {
            if let Some(ref b) = ls.binding {
                if let Some(eid) = resolve_track_binding(world, seq_entity, b) {
                    if let Some(e) = world.hecs_entity(eid) {
                        if let Ok(mut dl) = world.ecs.get::<&mut DirectionalLightComp>(e) {
                            if let Some(i) = ls.light_intensity {
                                dl.intensity = i.max(0.0);
                            }
                            if let Some(c) = ls.light_color {
                                dl.color = c;
                            }
                        }
                        if let Ok(mut pl) = world.ecs.get::<&mut PointLightComp>(e) {
                            if let Some(i) = ls.light_intensity {
                                pl.intensity = i.max(0.0);
                            }
                            if let Some(c) = ls.light_color {
                                pl.color = c;
                            }
                        }
                        if let Ok(mut sl) = world.ecs.get::<&mut SpotLightComp>(e) {
                            if let Some(i) = ls.light_intensity {
                                sl.intensity = i.max(0.0);
                            }
                            if let Some(c) = ls.light_color {
                                sl.color = c;
                            }
                        }
                        if let Ok(mut rl) = world.ecs.get::<&mut RectLightComp>(e) {
                            if let Some(i) = ls.light_intensity {
                                rl.intensity = i.max(0.0);
                            }
                            if let Some(c) = ls.light_color {
                                rl.color = c;
                            }
                        }
                        if ls.emissive_intensity.is_some() || ls.emissive_color.is_some() {
                            if let Ok(mut mat) = world.ecs.get::<&mut PixelMaterialComp>(e) {
                                if let Some(ei) = ls.emissive_intensity {
                                    mat.emissive_intensity = ei.max(0.0);
                                }
                                if let Some(ec) = ls.emissive_color {
                                    mat.emissive_color = [
                                        ec[0].max(0.0),
                                        ec[1].max(0.0),
                                        ec[2].max(0.0),
                                    ];
                                }
                                transform_changed = true;
                            }
                        }
                    }
                }
            }
            if let Some(ev) = ls.exposure_ev {
                self.state.settings.post.exposure_ev100 = ev;
                *settings_changed = true;
            }
            if let Some(bi) = ls.bloom_intensity {
                self.state.settings.post.bloom_intensity = bi.max(0.0);
                *settings_changed = true;
            }
            if let Some(fd) = ls.fog_density {
                self.state.settings.volumetric_fog.density = fd.max(0.0);
                *settings_changed = true;
            }
            if let Some(az) = ls.sun_azimuth_deg {
                self.state.settings.sun_azimuth_deg = az;
                *settings_changed = true;
            }
            if let Some(el) = ls.sun_elevation_deg {
                self.state.settings.sun_elevation_deg = el;
                *settings_changed = true;
            }
        }

        // Audio RTPC tracks
        for rtpc in &out.audio_rtpcs {
            let ent = rtpc
                .binding
                .as_ref()
                .and_then(|b| resolve_track_binding(world, seq_entity, b))
                .map(|id| id.0);
            let _ = self.audio.set_rtpc(&rtpc.rtpc_name, rtpc.value, ent);
        }

        transform_changed
    }

    fn dispatch_sequence_impulse(
        &mut self,
        world: &GameWorld,
        seq_entity: EntityId,
        seq_time: f32,
        imp: &SequenceImpulse,
    ) {
        let sim_time = self.clock.sim_time;
        match imp {
            SequenceImpulse::Vfx { binding, event } => {
                let target_eid = binding
                    .as_ref()
                    .and_then(|b| resolve_track_binding(world, seq_entity, b));
                let world_pos = target_eid
                    .and_then(|id| world.hecs_entity(id))
                    .and_then(|e| world.ecs.get::<&GlobalTransform>(e).ok())
                    .map(|g| g.0.transform_point3(Vec3::from(event.pos_offset)).to_array())
                    .unwrap_or(event.pos_offset);
                // M2+M3 Synergy: spawn live `.vfx.ron` recipe into `EngineHost::vfx`!
                if self.vfx.resolve_recipe(&event.recipe_uri).is_none() {
                    self.load_vfx_recipe_from_vfs(&event.recipe_uri);
                }
                if self
                    .vfx
                    .spawn_recipe(
                        &event.recipe_uri,
                        None,
                        Vec3::from(world_pos),
                        Vec3::from(event.normal),
                        event.scale,
                    )
                    .is_some()
                {
                    self.vfx_stats.recipes_spawned =
                        self.vfx_stats.recipes_spawned.saturating_add(1);
                    self.vfx_stats.last_vfx_recipe = Some(event.recipe_uri.clone());
                }
                self.cinematics_events.push(CinematicsEventRecord {
                    sim_time,
                    seq_time,
                    kind: "vfx".into(),
                    name: event.recipe_uri.clone(),
                    entity: target_eid.map(|id| id.0),
                    detail: serde_json::json!({
                        "pos": world_pos,
                        "normal": event.normal,
                        "scale": event.scale,
                    }),
                });
            }
            SequenceImpulse::Audio { binding, event } => {
                let target_eid = binding
                    .as_ref()
                    .and_then(|b| resolve_track_binding(world, seq_entity, b));
                let pos = target_eid
                    .and_then(|id| world.hecs_entity(id))
                    .and_then(|e| world.ecs.get::<&GlobalTransform>(e).ok())
                    .map(|g| g.0.w_axis.truncate().to_array())
                    .unwrap_or([0.0; 3]);
                let obj_id = target_eid.map(|id| id.0).unwrap_or(0);
                if let (Some(sg), Some(ss)) = (&event.switch_group, &event.switch_state) {
                    let _ = self.audio.set_switch(sg, ss, obj_id);
                }
                if let (Some(stg), Some(stv)) = (&event.state_group, &event.state_value) {
                    let _ = self.audio.set_state(stg, stv);
                }
                let spatial = engine_audio::VoiceSpatialParams {
                    is_3d: true,
                    transform: engine_audio::AudioTransform3D {
                        pos,
                        ..Default::default()
                    },
                    ..Default::default()
                };
                // Post via event_map or synthesize an audible cue fallback so offline WAV always has real signal!
                let posted = self
                    .audio
                    .post_event(&event.event_name, Some(obj_id), Some(spatial.clone()));
                if posted.is_err() {
                    let _ = self.audio.play_native(engine_audio::PlayVoiceRequest {
                        entity_id: Some(obj_id),
                        label: event.event_name.clone(),
                        source: engine_audio::AudioStreamSource::Procedural {
                            preset: engine_audio::SynthPreset::GateRumble,
                        },
                        bus: "SFX".into(),
                        volume_db: -4.0,
                        pitch_scale: 0.92,
                        looping: false,
                        spatial,
                    });
                }
                self.cinematics_events.push(CinematicsEventRecord {
                    sim_time,
                    seq_time,
                    kind: "audio".into(),
                    name: event.event_name.clone(),
                    entity: target_eid.map(|id| id.0),
                    detail: serde_json::json!({ "pos": pos }),
                });
            }
            SequenceImpulse::EventMarker { binding, marker } => {
                let target_eid = binding
                    .as_ref()
                    .and_then(|b| resolve_track_binding(world, seq_entity, b));
                // M2+M3 Synergy: dispatch optional Material ContactEvent directly into ContactMatrix!
                if let (Some(sa), Some(sb)) =
                    (&marker.contact_surface_a, &marker.contact_surface_b)
                {
                    let pos = target_eid
                        .and_then(|id| world.hecs_entity(id))
                        .and_then(|e| world.ecs.get::<&GlobalTransform>(e).ok())
                        .map(|g| g.0.w_axis.truncate().to_array())
                        .unwrap_or([0.0; 3]);
                    let kind = marker
                        .contact_kind
                        .as_deref()
                        .and_then(engine_vfx::ContactKind::parse)
                        .unwrap_or(engine_vfx::ContactKind::Impact);
                    let _ = self.dispatch_contact_event(engine_vfx::ContactEvent {
                        pos,
                        normal: [0.0, 1.0, 0.0],
                        surface_a: sa.clone(),
                        surface_b: sb.clone(),
                        kind,
                        impulse: 7.5,
                        entity_a: target_eid.map(|id| id.0),
                        entity_b: None,
                        player_index: Some(0),
                    });
                }
                self.cinematics_events.push(CinematicsEventRecord {
                    sim_time,
                    seq_time,
                    kind: "event_marker".into(),
                    name: marker.event_name.clone(),
                    entity: target_eid.map(|id| id.0),
                    detail: serde_json::json!({
                        "payload": marker.payload_json,
                        "contact_surface_a": marker.contact_surface_a,
                        "contact_surface_b": marker.contact_surface_b,
                        "contact_kind": marker.contact_kind,
                    }),
                });
            }
        }
    }

    /// Evaluate the Cinemachine `CameraBrainRuntime` against `world` (collecting ONLY referenced
    /// transforms & splines, active `VirtualCameraComp`s, legacy priority-0 `CameraComp` fallback,
    /// and lazily-built `WorldSpatialCache` SpringArm probe).
    pub fn step_camera_brain_for_world(
        &mut self,
        world: &GameWorld,
        dt: f32,
    ) -> Option<ResolvedCameraPose> {
        // O(1) immediate early-exit when no VirtualCameraComp exists in the scene!
        if world.ecs.query::<&VirtualCameraComp>().iter().next().is_none() {
            return None;
        }

        let mut virtual_cameras: Vec<(u64, String, VirtualCameraComp)> = world
            .ecs
            .query::<(&EntityId, &EffectiveActive, Option<&Name>, &VirtualCameraComp)>()
            .iter()
            .filter_map(|(_, (&id, &eff, nm, vc))| {
                if !eff.0 {
                    return None;
                }
                let name = nm
                    .map(|n| n.0.clone())
                    .unwrap_or_else(|| format!("VCam_{}", id.0));
                Some((id.0, name, vc.clone()))
            })
            .collect();
        if virtual_cameras.is_empty() {
            return None;
        }
        virtual_cameras.sort_unstable_by_key(|(id, _, _)| *id);

        // Collect active CameraBrainComp (last by EntityId wins, matching entity_ids() order)
        let mut brain_cfg = CameraBrainComp::default();
        let mut best_brain_id: Option<u64> = None;
        for (_, (&id, &eff, bc)) in world
            .ecs
            .query::<(&EntityId, &EffectiveActive, &CameraBrainComp)>()
            .iter()
        {
            if eff.0 && best_brain_id.map(|b| id.0 >= b).unwrap_or(true) {
                best_brain_id = Some(id.0);
                brain_cfg = bc.clone();
            }
        }

        // Legacy `CameraComp` mapped as priority-0 fallback when VirtualCameras exist
        let mut legacy_cams: Vec<(u64, String, VirtualCameraComp)> = world
            .ecs
            .query::<(
                &EntityId,
                &EffectiveActive,
                Option<&Name>,
                &CameraComp,
                Option<&VirtualCameraComp>,
            )>()
            .iter()
            .filter_map(|(_, (&id, &eff, nm, cc, vc_opt))| {
                if !eff.0 || vc_opt.is_some() {
                    return None;
                }
                let name = nm
                    .map(|n| n.0.clone())
                    .unwrap_or_else(|| format!("LegacyCam_{}", id.0));
                let mut vc = VirtualCameraComp::default();
                vc.priority = 0;
                vc.lens.projection = cc.projection;
                vc.lens.fov_y_deg = cc.fov_y_deg;
                vc.lens.ortho_half_height = cc.ortho_half_height;
                vc.lens.near = cc.near;
                vc.lens.far = cc.far;
                vc.lens.pixel_snap = false;
                Some((id.0, name, vc))
            })
            .collect();
        legacy_cams.sort_unstable_by_key(|(id, _, _)| *id);
        virtual_cameras.extend(legacy_cams);

        // Populate ONLY transforms & splines actually referenced by active virtual cameras!
        let mut entity_transforms: HashMap<u64, Mat4> =
            HashMap::with_capacity(virtual_cameras.len() * 3);
        let mut splines: HashMap<u64, (Mat4, ArcLengthLut)> = HashMap::new();

        let lookup_transform = |eid: u64| -> Option<Mat4> {
            let e = world.hecs_entity(EntityId(eid))?;
            Some(
                world
                    .ecs
                    .get::<&GlobalTransform>(e)
                    .map(|gt| gt.0)
                    .or_else(|_| world.ecs.get::<&Transform>(e).map(|t| t.to_mat4()))
                    .unwrap_or(Mat4::IDENTITY),
            )
        };

        for (cid, _, vc) in &virtual_cameras {
            if !entity_transforms.contains_key(cid) {
                if let Some(m) = lookup_transform(*cid) {
                    entity_transforms.insert(*cid, m);
                }
            }
            match vc.body {
                CameraBodyMode::Fixed => {}
                CameraBodyMode::FollowTarget { target_entity, .. }
                | CameraBodyMode::ThirdPersonOrbit { target_entity, .. } => {
                    if !entity_transforms.contains_key(&target_entity) {
                        if let Some(m) = lookup_transform(target_entity) {
                            entity_transforms.insert(target_entity, m);
                        }
                    }
                }
                CameraBodyMode::DollyOnSpline {
                    spline_entity,
                    auto_dolly_target,
                    ..
                } => {
                    if !entity_transforms.contains_key(&spline_entity) {
                        if let Some(m) = lookup_transform(spline_entity) {
                            entity_transforms.insert(spline_entity, m);
                        }
                    }
                    if !splines.contains_key(&spline_entity)
                        && world.is_effective_active(EntityId(spline_entity))
                    {
                        if let Some(se) = world.hecs_entity(EntityId(spline_entity)) {
                            if let Ok(sp) = world.ecs.get::<&SplineComp>(se) {
                                let sg = entity_transforms
                                    .get(&spline_entity)
                                    .copied()
                                    .unwrap_or(Mat4::IDENTITY);
                                splines.insert(spline_entity, (sg, (*sp.lut_readonly()).clone()));
                            }
                        }
                    }
                    if let Some(tid) = auto_dolly_target {
                        if !entity_transforms.contains_key(&tid) {
                            if let Some(m) = lookup_transform(tid) {
                                entity_transforms.insert(tid, m);
                            }
                        }
                    }
                }
            }
            if let CameraAimMode::LookAtTarget { target_entity, .. } = vc.aim {
                if !entity_transforms.contains_key(&target_entity) {
                    if let Some(m) = lookup_transform(target_entity) {
                        entity_transforms.insert(target_entity, m);
                    }
                }
            }
        }

        // Build WorldSpatialCache lazily ONLY if a camera actually invokes the spring arm probe!
        let spatial_cache: OnceCell<WorldSpatialCache> = OnceCell::new();
        let spring_arm_probe = |origin: Vec3,
                                dir: Vec3,
                                max_dist: f32,
                                probe_radius: f32,
                                ignore_ent: Option<u64>|
         -> Option<f32> {
            let cache = spatial_cache.get_or_init(|| WorldSpatialCache::build(world));
            let ignore_set = collect_spring_arm_ignore_set(world, ignore_ent.map(EntityId));
            cache.probe_spring_arm_surface_ignoring(
                origin,
                dir,
                max_dist,
                probe_radius,
                &ignore_set,
            )
        };

        let input = CameraWorldInput {
            entity_transforms: &entity_transforms,
            splines: &splines,
            virtual_cameras: &virtual_cameras,
            spring_arm_probe: &spring_arm_probe,
        };
        self.camera_brain.step(dt, &brain_cfg, &input)
    }

    /// Returns `true` when Play mode expects Genshin-style free mouse-look camera control
    /// (either `ctx.input.set_cursor_locked(true)` or an active `ThirdPersonOrbit` with `orbit_requires_rmb == false`).
    pub fn wants_free_mouse_look(&self) -> bool {
        if self.input.cursor_locked {
            return true;
        }
        let world = self.active_world();
        let mut best_prio = i32::MIN;
        let mut best_free = false;
        for (_, (&eff, vc)) in world
            .ecs
            .query::<(&EffectiveActive, &VirtualCameraComp)>()
            .iter()
        {
            if !eff.0 || !vc.enabled {
                continue;
            }
            if vc.priority >= best_prio {
                best_prio = vc.priority;
                best_free = matches!(
                    vc.body,
                    CameraBodyMode::ThirdPersonOrbit {
                        orbit_requires_rmb: false,
                        ..
                    }
                );
            }
        }
        best_free
    }

    /// Instant horizontal `(fwd_xz, right_xz)` basis derived from the highest-priority active
    /// `ThirdPersonOrbit` camera so WASD movement steers with zero 1-frame latency after mouse rotation.
    pub(crate) fn live_third_person_horizontal_basis(
        &self,
        world: &GameWorld,
    ) -> Option<([f32; 2], [f32; 2])> {
        let mut best: Option<(i32, f32)> = None;
        for (_, (&eff, vc)) in world
            .ecs
            .query::<(&EffectiveActive, &VirtualCameraComp)>()
            .iter()
        {
            if !eff.0 || !vc.enabled {
                continue;
            }
            if let CameraBodyMode::ThirdPersonOrbit { yaw_deg, .. } = vc.body {
                if best.map(|(p, _)| vc.priority >= p).unwrap_or(true) {
                    best = Some((vc.priority, yaw_deg));
                }
            }
        }
        let (_, yaw_deg) = best?;
        let yaw = yaw_deg.to_radians();
        let fx = yaw.sin();
        let fz = yaw.cos();
        Some(([fx, fz], [-fz, fx]))
    }

    /// Apply ONLY live manual mouse delta / scroll wheel immediately on intermediate high-FPS render
    /// frames (`fixed_ticks == 0`) so 144Hz/240Hz/300Hz free mouse turning stays glass-smooth!
    pub(crate) fn apply_third_person_camera_input_manual_only(
        &mut self,
        world: &mut GameWorld,
    ) -> bool {
        let dx = self.input.mouse_delta[0];
        let dy = self.input.mouse_delta[1];
        let wheel = self.input.mouse_wheel;
        if dx.abs() <= 1e-4 && dy.abs() <= 1e-4 && wheel.abs() <= 1e-4 {
            return false;
        }
        let rmb = self.input.mouse_pressed[1];
        let locked = self.input.cursor_locked;
        let alt_held = self.input.is_pressed("alt") || self.input.is_pressed("altright");
        let mut any_changed = false;
        let mut orbited = false;
        for (_, (eff, vc)) in world
            .ecs
            .query_mut::<(&EffectiveActive, &mut VirtualCameraComp)>()
        {
            if !eff.0 || !vc.enabled {
                continue;
            }
            if let CameraBodyMode::ThirdPersonOrbit {
                orbit_requires_rmb, ..
            } = vc.body
            {
                let allow_orbit = locked || (!orbit_requires_rmb && !alt_held) || rmb;
                let odx = if allow_orbit { dx } else { 0.0 };
                let ody = if allow_orbit { dy } else { 0.0 };
                if vc.body.apply_third_person_input(odx, ody, wheel) {
                    any_changed = true;
                    if allow_orbit && (dx.abs() > 1e-4 || dy.abs() > 1e-4) {
                        orbited = true;
                    }
                }
            }
        }
        if orbited {
            self.camera_brain.tp_mouse_idle_sec = 0.0;
        }
        any_changed
    }

    /// Apply live Play-mode mouse orbit (`mouse_delta`), scroll zoom (`mouse_wheel`), and Genshin-style
    /// non-fighting gentle lateral auto-follow + horizon leveling to active `ThirdPersonOrbit` cameras.
    pub(crate) fn apply_third_person_camera_input(&mut self, world: &mut GameWorld, dt: f32) {
        let dx = self.input.mouse_delta[0];
        let dy = self.input.mouse_delta[1];
        let wheel = self.input.mouse_wheel;
        let rmb = self.input.mouse_pressed[1];
        let locked = self.input.cursor_locked;
        let alt_held = self.input.is_pressed("alt") || self.input.is_pressed("altright");
        let has_mouse_move = dx.abs() > 1e-4 || dy.abs() > 1e-4;
        let has_manual = has_mouse_move || wheel.abs() > 1e-4;

        // Pre-query character horizontal velocity for gentle Genshin lateral auto-align
        let mut char_velocities: HashMap<u64, [f32; 3]> = HashMap::new();
        for (_, (&id, kcc)) in world
            .ecs
            .query::<(&EntityId, &engine_gameplay::CharacterControllerComp)>()
            .iter()
        {
            char_velocities.insert(id.0, kcc.runtime.velocity);
        }

        let mut any_manual_orbit = false;
        let idle_before = self.camera_brain.tp_mouse_idle_sec;

        for (_, (eff, vc)) in world
            .ecs
            .query_mut::<(&EffectiveActive, &mut VirtualCameraComp)>()
        {
            if !eff.0 || !vc.enabled {
                continue;
            }
            if let CameraBodyMode::ThirdPersonOrbit {
                target_entity,
                orbit_requires_rmb,
                auto_align_strength,
                min_pitch_deg,
                max_pitch_deg,
                ..
            } = vc.body
            {
                let allow_orbit = locked || (!orbit_requires_rmb && !alt_held) || rmb;
                if has_manual {
                    let odx = if allow_orbit { dx } else { 0.0 };
                    let ody = if allow_orbit { dy } else { 0.0 };
                    vc.body.apply_third_person_input(odx, ody, wheel);
                    if allow_orbit && has_mouse_move {
                        any_manual_orbit = true;
                    }
                }
                // Genshin-style smooth lateral auto-follow:
                // 1) Never fights manual mouse input (requires >= 0.85s mouse-idle grace period)
                // 2) Uses sin(angle) lateral curve: peaks when strafing A/D, smoothly 0 when running
                //    straight forward OR straight toward the camera (`S` never fights!)
                if !rmb
                    && !alt_held
                    && !any_manual_orbit
                    && auto_align_strength > 1e-4
                    && dt > 0.0
                    && idle_before > 0.85
                {
                    if let Some(vel) = char_velocities.get(&target_entity) {
                        let spd = (vel[0] * vel[0] + vel[2] * vel[2]).sqrt();
                        if spd > 0.85 {
                            let move_yaw = vel[0].atan2(vel[2]).to_degrees().rem_euclid(360.0);
                            if let CameraBodyMode::ThirdPersonOrbit {
                                ref mut yaw_deg,
                                ref mut pitch_deg,
                                ..
                            } = vc.body
                            {
                                let diff = (move_yaw - *yaw_deg + 540.0).rem_euclid(360.0) - 180.0;
                                let abs_diff = diff.abs();
                                // Smoothstep ramp after 0.85s mouse idle (over 0.45s)
                                let u_idle = ((idle_before - 0.85) / 0.45).clamp(0.0, 1.0);
                                let idle_w = u_idle * u_idle * (3.0 - 2.0 * u_idle);
                                // Smooth attenuation to zero when walking diagonally/straight toward camera
                                let back_fade = if abs_diff <= 115.0 {
                                    1.0
                                } else if abs_diff >= 150.0 {
                                    0.0
                                } else {
                                    let u = (150.0 - abs_diff) / 35.0;
                                    u * u * (3.0 - 2.0 * u)
                                };
                                let speed_w = ((spd - 0.85) / 3.5).clamp(0.25, 1.0);
                                let lateral_sin = diff.to_radians().sin();
                                let mut yaw_step = lateral_sin
                                    * auto_align_strength
                                    * 52.0
                                    * idle_w
                                    * back_fade
                                    * speed_w
                                    * dt;
                                // Never overshoot target movement direction
                                if diff >= 0.0 {
                                    yaw_step = yaw_step.clamp(0.0, diff);
                                } else {
                                    yaw_step = yaw_step.clamp(diff, 0.0);
                                }
                                *yaw_deg = (*yaw_deg + yaw_step).rem_euclid(360.0);

                                // Subtle Genshin horizon pitch self-leveling when running forward after 1.6s idle
                                if idle_before > 1.6 && abs_diff < 65.0 && spd > 2.0 {
                                    let comfort_pitch = 15.0f32.clamp(min_pitch_deg, max_pitch_deg);
                                    if *pitch_deg < 4.0 || *pitch_deg > 42.0 {
                                        let p_alpha = 1.0 - (-0.35 * idle_w * dt).exp();
                                        *pitch_deg += (comfort_pitch - *pitch_deg) * p_alpha;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if any_manual_orbit || rmb {
            self.camera_brain.tp_mouse_idle_sec = 0.0;
        } else if dt > 0.0 {
            self.camera_brain.tp_mouse_idle_sec =
                (self.camera_brain.tp_mouse_idle_sec + dt).min(10.0);
        }
    }

    /// Read-only instant evaluation of the active `VirtualCameraComp` stack for Edit-mode
    /// `RunTime` window live preview (zero mutation to `self.camera_brain`).
    pub fn evaluate_camera_brain_preview(&self, world: &GameWorld) -> Option<ResolvedCameraPose> {
        self.evaluate_camera_brain_preview_with_telemetry(world)
            .map(|(pose, _)| pose)
    }

    /// Read-only Edit-mode preview returning BOTH resolved pose and Cinemachine debug telemetry.
    pub fn evaluate_camera_brain_preview_with_telemetry(
        &self,
        world: &GameWorld,
    ) -> Option<(ResolvedCameraPose, Option<CameraDebugTelemetry>)> {
        if world.ecs.query::<&VirtualCameraComp>().iter().next().is_none() {
            return None;
        }
        let mut virtual_cameras: Vec<(u64, String, VirtualCameraComp)> = world
            .ecs
            .query::<(&EntityId, &EffectiveActive, Option<&Name>, &VirtualCameraComp)>()
            .iter()
            .filter_map(|(_, (&id, &eff, nm, vc))| {
                if !eff.0 {
                    return None;
                }
                let name = nm
                    .map(|n| n.0.clone())
                    .unwrap_or_else(|| format!("VCam_{}", id.0));
                Some((id.0, name, vc.clone()))
            })
            .collect();
        if virtual_cameras.is_empty() {
            return None;
        }
        virtual_cameras.sort_unstable_by_key(|(id, _, _)| *id);

        let mut brain_cfg = CameraBrainComp::default();
        let mut best_brain_id: Option<u64> = None;
        for (_, (&id, &eff, bc)) in world
            .ecs
            .query::<(&EntityId, &EffectiveActive, &CameraBrainComp)>()
            .iter()
        {
            if eff.0 && best_brain_id.map(|b| id.0 >= b).unwrap_or(true) {
                best_brain_id = Some(id.0);
                brain_cfg = bc.clone();
            }
        }

        let mut entity_transforms: HashMap<u64, Mat4> =
            HashMap::with_capacity(virtual_cameras.len() * 3);
        let mut splines: HashMap<u64, (Mat4, ArcLengthLut)> = HashMap::new();
        let lookup_transform = |eid: u64| -> Option<Mat4> {
            let e = world.hecs_entity(EntityId(eid))?;
            Some(
                world
                    .ecs
                    .get::<&GlobalTransform>(e)
                    .map(|gt| gt.0)
                    .or_else(|_| world.ecs.get::<&Transform>(e).map(|t| t.to_mat4()))
                    .unwrap_or(Mat4::IDENTITY),
            )
        };
        for (cid, _, vc) in &virtual_cameras {
            if let Some(m) = lookup_transform(*cid) {
                entity_transforms.insert(*cid, m);
            }
            match vc.body {
                CameraBodyMode::Fixed => {}
                CameraBodyMode::FollowTarget { target_entity, .. }
                | CameraBodyMode::ThirdPersonOrbit { target_entity, .. } => {
                    if let Some(m) = lookup_transform(target_entity) {
                        entity_transforms.insert(target_entity, m);
                    }
                }
                CameraBodyMode::DollyOnSpline {
                    spline_entity,
                    auto_dolly_target,
                    ..
                } => {
                    if let Some(m) = lookup_transform(spline_entity) {
                        entity_transforms.insert(spline_entity, m);
                    }
                    if let Some(se) = world.hecs_entity(EntityId(spline_entity)) {
                        if let Ok(sp) = world.ecs.get::<&SplineComp>(se) {
                            let sg = entity_transforms
                                .get(&spline_entity)
                                .copied()
                                .unwrap_or(Mat4::IDENTITY);
                            splines.insert(spline_entity, (sg, (*sp.lut_readonly()).clone()));
                        }
                    }
                    if let Some(tid) = auto_dolly_target {
                        if let Some(m) = lookup_transform(tid) {
                            entity_transforms.insert(tid, m);
                        }
                    }
                }
            }
            if let CameraAimMode::LookAtTarget { target_entity, .. } = vc.aim {
                if let Some(m) = lookup_transform(target_entity) {
                    entity_transforms.insert(target_entity, m);
                }
            }
        }
        let spatial_cache: OnceCell<WorldSpatialCache> = OnceCell::new();
        let spring_arm_probe = |origin: Vec3,
                                dir: Vec3,
                                max_dist: f32,
                                probe_radius: f32,
                                ignore_ent: Option<u64>|
         -> Option<f32> {
            let cache = spatial_cache.get_or_init(|| WorldSpatialCache::build(world));
            let ignore_set = collect_spring_arm_ignore_set(world, ignore_ent.map(EntityId));
            cache.probe_spring_arm_surface_ignoring(
                origin,
                dir,
                max_dist,
                probe_radius,
                &ignore_set,
            )
        };
        let input = CameraWorldInput {
            entity_transforms: &entity_transforms,
            splines: &splines,
            virtual_cameras: &virtual_cameras,
            spring_arm_probe: &spring_arm_probe,
        };
        let mut preview_brain = engine_cinematics::CameraBrainRuntime::default();
        let pose = preview_brain.step(0.0, &brain_cfg, &input)?;
        Some((pose, preview_brain.last_telemetry))
    }

    /// Non-destructive Edit-mode Sequencer scrub preview: clones `self.state.world` onto a transient
    /// preview world, evaluates pure State tracks `f(t)` (zero Impulse triggers, zero Undo mutation!),
    /// updates live GPU instances + transient preview camera & render settings.
    pub fn preview_sequence_scrub_edit(
        &mut self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        seq_entity: EntityId,
        time: f32,
    ) -> Result<SequenceEvalOutput, String> {
        let Some(se) = self.state.world.hecs_entity(seq_entity) else {
            return Err(format!("Sequencer entity {} not found", seq_entity.0));
        };
        let (seq_uri, asset) = {
            let Ok(seq) = self.state.world.ecs.get::<&SequencerComp>(se) else {
                return Err(format!("Entity {} has no SequencerComp", seq_entity.0));
            };
            let asset = self
                .resolve_sequencer_asset(&seq)
                .ok_or_else(|| "Sequencer has no resolved SequenceAsset".to_string())?;
            (seq.sequence_uri.clone(), asset)
        };
        let resolver = |uri: &str| self.load_sequence_from_vfs(uri);
        let eval_out = evaluate_sequence_scrub(&asset, &seq_uri, time, &resolver);

        // Clone world cleanly without mutating `self.state.world` or `self.state.settings`!
        let mut preview_world = self.state.world.clone_snapshot();
        let saved_settings = self.state.settings.clone();
        let mut settings_changed = false;
        let _ = self.apply_sequence_state_to_world(
            &mut preview_world,
            seq_entity,
            &eval_out,
            &mut settings_changed,
        );
        let preview_settings = if settings_changed {
            Some(self.state.settings.clone())
        } else {
            None
        };
        self.state.settings = saved_settings;
        preview_world.rebuild_children_and_transforms();
        self.sync_play_world_instances_o1(queue, &preview_world);

        // Evaluate preview camera pose if CameraCut or VirtualCamera exists
        if let Some(ref cut) = eval_out.camera_cut {
            if let Some(cam_eid) = resolve_track_binding(&preview_world, seq_entity, &cut.camera_binding) {
                let mut temp_brain = engine_cinematics::CameraBrainRuntime::default();
                temp_brain.request_blend(cam_eid.0, 0.0, Easing::Linear);
                let saved_brain = std::mem::replace(&mut self.camera_brain, temp_brain);
                let pose = self.step_camera_brain_for_world(&preview_world, 0.0);
                self.camera_brain = saved_brain;
                if let Some(mut p) = pose {
                    if let Some(fov) = cut.fov_override {
                        p.fov_y_deg = fov;
                    }
                    if let Some(roll) = cut.roll_deg_override {
                        p.roll_deg = roll;
                    }
                    self.edit_seq_preview_camera = Some(p.to_orbit_camera());
                }
            }
        }
        self.edit_seq_preview_settings = preview_settings;
        self.edit_anim_preview_active = true;
        Ok(eval_out)
    }

    /// Clear non-destructive Edit-mode Sequencer scrub preview and restore `self.state.world` instances in O(1).
    pub fn clear_edit_seq_preview(&mut self, queue: &wgpu::Queue) {
        self.edit_seq_preview_camera = None;
        self.edit_seq_preview_settings = None;
        if self.edit_anim_preview_active && !self.mode.is_playing() {
            self.edit_anim_preview_active = false;
            self.edit_anim_preview_bones.clear();
            let world_clone = self.state.world.clone_snapshot();
            self.sync_play_world_instances_o1(queue, &world_clone);
        }
    }

    /// Headless deterministic offline Level Sequencer trailer exporter (`splax seq render`):
    /// exports PNG frame sequence, optional Contact Sheet PNG, `sequence_manifest.json`,
    /// and optional synchronized offline-mixed `.wav` sidecar!
    pub fn render_sequence_offline(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        opts: &SequenceRenderOptions,
    ) -> Result<SequenceManifest, String> {
        std::fs::create_dir_all(&opts.out_dir)
            .map_err(|e| format!("Failed to create output dir: {e}"))?;

        let fps = opts.fps.clamp(1.0, 120.0);
        let dt = 1.0 / fps;
        let width = opts.width.clamp(64, 3840);
        let height = opts.height.clamp(64, 2160);
        let pscale = self.state.settings.effective_pixel_scale();
        self.renderer
            .ensure_virtual_size(device, width, height, pscale);

        // Locate target sequencer entity (or inject temporary one if an external SequenceAsset was supplied)
        let mut seq_entity = opts.sequencer_entity;
        if seq_entity.is_none() {
            let mut best: Option<EntityId> = None;
            for (_, (&id, _)) in self.state.world.ecs.query::<(&EntityId, &SequencerComp)>().iter()
            {
                if best.map(|b| id.0 < b.0).unwrap_or(true) {
                    best = Some(id);
                }
            }
            seq_entity = best;
        }

        let asset = if let Some(ref explicit) = opts.sequence_asset {
            explicit.clone()
        } else if let Some(sid) = seq_entity {
            let e = self
                .state
                .world
                .hecs_entity(sid)
                .ok_or_else(|| format!("Sequencer entity {} not found", sid.0))?;
            let sc = self
                .state
                .world
                .ecs
                .get::<&SequencerComp>(e)
                .map_err(|_| format!("Entity {} has no SequencerComp", sid.0))?;
            self.resolve_sequencer_asset(&sc)
                .ok_or_else(|| "Sequencer has no valid SequenceAsset".to_string())?
        } else {
            return Err("No SequencerComp found in scene and no --seq asset provided".into());
        };

        let duration = asset.duration.max(dt);
        let frame_count = ((duration * fps).ceil() as u32).max(1);

        let capture_audio = opts.audio_wav.is_some();
        if capture_audio {
            self.audio.begin_offline_capture();
        }

        // Enter Play mode cleanly for deterministic isolated rendering
        self.enter_play();
        if let Some(ref mut pw) = self.play_world {
            if let Some(sid) = seq_entity {
                if let Some(e) = pw.hecs_entity(sid) {
                    if let Ok(mut sc) = pw.ecs.get::<&mut SequencerComp>(e) {
                        sc.inline_asset = Some(asset.clone());
                        sc.reset_runtime();
                        sc.runtime.playing = true;
                        sc.runtime.direction = 1.0;
                    }
                }
            } else {
                let mut sc = SequencerComp {
                    sequence_uri: String::new(),
                    inline_asset: Some(asset.clone()),
                    auto_play: true,
                    play_rate: 1.0,
                    loop_mode_override: None,
                    runtime: Default::default(),
                };
                sc.runtime.playing = true;
                sc.runtime.direction = 1.0;
                let bp = engine_ecs::world::EntityBlueprint {
                    name: "__OfflineSequencer".into(),
                    ..Default::default()
                }
                .with_comp("sequencer", &sc);
                let _ = pw.spawn_blueprint(bp);
            }
        }

        // Optional warmup ticks for exposure / GI convergence
        for _ in 0..opts.warmup_frames {
            self.flush_pending_gpu_state(device, queue);
        }

        let sample_rate = self.audio.mix_rate().max(22_050);
        let total_audio_est = (((frame_count as f64) * (sample_rate as f64)) / (fps as f64))
            .round()
            .max(1.0) as usize;
        let mut all_audio_frames: Vec<engine_audio::AudioFrame> = if capture_audio {
            Vec::with_capacity(total_audio_est)
        } else {
            Vec::new()
        };

        let mut rendered_frames: Vec<(u32, u32, Vec<u8>)> = Vec::new();
        let mut manifest_frames: Vec<SequenceManifestFrame> = Vec::with_capacity(frame_count as usize);

        let loop_res: Result<(), String> = (|| {
            for f in 0..frame_count {
                let ev_start = self.cinematics_events.len();
                self.step_sim(1, Some(dt));
                self.flush_pending_gpu_state(device, queue);

                // Mix exact synchronized offline audio block for this frame when `--audio-wav` is requested
                if capture_audio {
                    let target_total =
                        (((f as u64 + 1) as f64) * (sample_rate as f64) / (fps as f64)).round()
                            as usize;
                    let block_len = target_total.saturating_sub(all_audio_frames.len()).max(1);
                    let start = all_audio_frames.len();
                    all_audio_frames.resize(start + block_len, engine_audio::AudioFrame::ZERO);
                    if let Ok(mut core) = self.audio.core.lock() {
                        core.mix_block(&mut all_audio_frames[start..start + block_len]);
                    }
                }

                let eff_cam = self.effective_camera();
                let eff_settings = self.effective_render_settings();
                self.sync_scene_lighting(&eff_settings);
                let (rw, rh, rgba) = self.renderer.render_frame_to_rgba8(
                    device,
                    queue,
                    &self.pool,
                    &self.pool_splats_cpu,
                    &eff_cam,
                    &eff_settings,
                    self.clock.sim_time,
                    2,
                );
                let fname = format!("frame_{:06}.png", f + 1);
                if opts.write_frames {
                    let fpath = opts.out_dir.join(&fname);
                    let img = image::RgbaImage::from_raw(rw, rh, rgba.clone())
                        .ok_or_else(|| "Invalid RGBA buffer size".to_string())?;
                    img.save(&fpath)
                        .map_err(|e| format!("Failed saving {}: {e}", fpath.display()))?;
                }
                if opts.sheet_cols.is_some() {
                    rendered_frames.push((rw, rh, rgba));
                }

                let frame_events = self.cinematics_events[ev_start..].to_vec();
                let pose_clip = self
                    .camera_brain
                    .current_pose
                    .as_ref()
                    .map(|p| p.spring_arm_clipped)
                    .unwrap_or(false);
                manifest_frames.push(SequenceManifestFrame {
                    frame: f + 1,
                    time: (f as f32) * dt,
                    file: fname,
                    active_camera: self.camera_brain.active_vcam,
                    camera_eye: eff_cam.eye_position().to_array(),
                    camera_target: eff_cam.target.to_array(),
                    fov_y_deg: eff_cam.fov_y_deg,
                    roll_deg: eff_cam.roll_rad.to_degrees(),
                    spring_arm_clipped: pose_clip,
                    events: frame_events,
                });
            }
            Ok(())
        })();

        // Always restore Play state before resuming hardware audio, even if frame I/O failed
        self.stop_play();
        if capture_audio {
            self.audio.end_offline_capture();
        }
        loop_res?;

        // Stitch Contact Sheet PNG if `--sheet-cols` is specified
        let mut contact_sheet_path = None;
        if let Some(cols) = opts.sheet_cols {
            let cols = cols.clamp(1, 16);
            if !rendered_frames.is_empty() {
                let (fw, fh, _) = rendered_frames[0];
                let rows = ((rendered_frames.len() as u32) + cols - 1) / cols;
                let mut sheet = image::RgbaImage::from_pixel(
                    fw * cols,
                    fh * rows,
                    image::Rgba([14, 16, 22, 255]),
                );
                for (idx, (w, h, rgba)) in rendered_frames.iter().enumerate() {
                    let cx = (idx as u32 % cols) * fw;
                    let cy = (idx as u32 / cols) * fh;
                    if let Some(tile) = image::RgbaImage::from_raw(*w, *h, rgba.clone()) {
                        image::imageops::overlay(&mut sheet, &tile, cx as i64, cy as i64);
                    }
                }
                let spath = opts.out_dir.join("contact_sheet.png");
                sheet
                    .save(&spath)
                    .map_err(|e| format!("Failed saving contact_sheet.png: {e}"))?;
                contact_sheet_path = Some(spath.to_string_lossy().to_string());
            }
        }

        // Write synchronized offline-mixed WAV sidecar if requested
        let mut wav_out_str = None;
        if let Some(ref wav_path) = opts.audio_wav {
            if let Some(parent) = wav_path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            engine_audio::codec::write_wav_file(wav_path, &all_audio_frames, sample_rate)?;
            wav_out_str = Some(wav_path.to_string_lossy().to_string());
        }

        let manifest = SequenceManifest {
            sequence_name: asset.name.clone(),
            duration,
            fps,
            width,
            height,
            frame_count,
            contact_sheet: contact_sheet_path,
            audio_wav: wav_out_str,
            frames: manifest_frames,
        };
        let manifest_path = opts.out_dir.join("sequence_manifest.json");
        let manifest_json = serde_json::to_string_pretty(&manifest)
            .map_err(|e| format!("Failed to serialize sequence_manifest.json: {e}"))?;
        std::fs::write(&manifest_path, manifest_json)
            .map_err(|e| format!("Failed to write sequence_manifest.json: {e}"))?;

        Ok(manifest)
    }
}

/// Recursively collect `root` and all its child/descendant `EntityId`s so SpringArm never
/// self-collides with an articulated character's head, torso, tail, or held tools.
fn collect_entity_subtree(world: &GameWorld, root: EntityId) -> HashSet<EntityId> {
    let mut visited = HashSet::new();
    let mut stack = vec![root];
    while let Some(id) = stack.pop() {
        if visited.insert(id) {
            for child in world.children_of(id) {
                stack.push(child);
            }
        }
    }
    visited
}

/// Collect all entities that should NEVER obstruct a third-person SpringArm camera (Genshin rule):
/// - The target character + entire child subtree (head, limbs, tail, held brush/weapon)
/// - Transient projectiles, VFX, steam clouds, patches, triggers, and explicitly non-solid / `camera_ignore` objects
/// - Non-solidified `Light` elemental clutter (grass tufts, flames, leaves, small blossoms)
fn collect_spring_arm_ignore_set(world: &GameWorld, root: Option<EntityId>) -> HashSet<EntityId> {
    let mut ignore = root
        .map(|id| collect_entity_subtree(world, id))
        .unwrap_or_default();

    for (_, (&id, &eff, tags_opt, elem_opt)) in world
        .ecs
        .query::<(
            &EntityId,
            &EffectiveActive,
            Option<&Tags>,
            Option<&engine_element::ElementalComp>,
        )>()
        .iter()
    {
        if !eff.0 || ignore.contains(&id) {
            continue;
        }
        let tag_ignored = tags_opt.is_some_and(|tags| {
            tags.0.iter().any(|t| {
                matches!(
                    t.to_ascii_lowercase().as_str(),
                    "transient"
                        | "element_projectile"
                        | "element_steam"
                        | "element_patch"
                        | "camera_ignore"
                        | "non_solid"
                        | "vfx"
                        | "cue_vfx"
                        | "trigger"
                        | "player_visual"
                        | "npc_visual"
                        | "brush"
                        | "floating"
                        | "foliage"
                        | "grass_tuft"
                )
            })
        });
        if tag_ignored {
            ignore.insert(id);
            continue;
        }
        // Unsolidified Light elemental objects (flames, wild grass, sparks, wisps) never slam the camera!
        if let Some(elem) = elem_opt {
            if !elem.solidified && elem.weight == engine_element::WeightClass::Light {
                ignore.insert(id);
            }
        }
    }

    ignore
}
