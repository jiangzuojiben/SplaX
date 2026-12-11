//! `engine-vfx`: L1 headless data-driven `.vfx.ron` Effect Recipes, Dual-Track Anisotropic
//! Splat Ribbon Trails, and `.contacts.ron` Material Contact Response Matrix.

pub mod components;
pub mod contacts;
pub mod recipe;
pub mod ribbon;
pub mod simulator;
pub mod system;

pub use components::{SurfaceMaterialComp, VfxEmitterComp};
pub use contacts::{
    ContactEvent, ContactKind, ContactMarkDef, ContactMarkTier, ContactMatrixAsset,
    ContactResponsePlan, ContactRule,
};
pub use recipe::{
    AppearanceDef, BurstDef, EmissionDef, EmitterShape, KinematicsDef, MAX_SUB_EMITTER_DEPTH,
    MAX_VFX_LAYERS, PaletteAlignMode, SimulationSpace, SubEmitterDef, SubEmitterTrigger,
    VfxLayerDef, VfxRecipeAsset, VfxShadingMode,
};
pub use ribbon::{MAX_RIBBON_HISTORY, RibbonRenderMode, RibbonSamplePoint, RibbonTrailComp};
pub use simulator::{ActiveVfxInstance, TransientContactMark, VfxOverlayOutput, VfxSimulator};
pub use system::{
    MAX_SYSTEM_EMITTERS, ParticleOrientation, ParticleTrailRendererDef, SimTarget,
    SplatRendererDef, VfxEmitterDef, VfxParamValue, VfxRendererDef, VfxSpawnModule,
    VfxSystemAsset, VfxUpdateModule,
};

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;

    #[test]
    fn vfx_recipe_ron_roundtrip_and_simulation_collision_sub_emitter() {
        let mut rec = VfxRecipeAsset::preset_metal_sparks();
        rec.layers[0].sub_emitters.push(SubEmitterDef {
            trigger: SubEmitterTrigger::OnDeath,
            recipe_uri: "dust_puff".into(),
            inherit_velocity: 0.1,
            probability: 1.0,
        });
        assert!(rec.validate().is_empty());
        let ron_s = rec.to_ron_pretty().unwrap();
        let back = VfxRecipeAsset::from_ron(&ron_s).unwrap();
        assert_eq!(rec, back);

        let mut sim = VfxSimulator::default();
        let h = sim
            .spawn_recipe("metal_sparks", Some(rec), Vec3::new(0.0, 1.0, 0.0), Vec3::Y, 1.0)
            .unwrap();
        assert!(h > 0);
        for _ in 0..10 {
            sim.step(1.0 / 60.0, |p| Some((p.y, Vec3::Y)));
        }
        assert!(sim.particle_count() >= 10, "sparks should emit and remain alive");
        let overlay = sim.build_overlay_splats(None, 4, 4, &[], 0.16);
        assert!(!overlay.splats.is_empty());
        assert_eq!(overlay.materials.len(), 6);
    }

    #[test]
    fn micro_debris_and_lightning_bolt_emit_overlay_splats() {
        let mut sim = VfxSimulator::default();
        sim.spawn_micro_debris(
            Vec3::new(1.0, 2.0, 0.0),
            Vec3::new(2.0, 4.0, -1.0),
            [180, 110, 64],
            0.18,
        );
        sim.spawn_lightning_bolt(
            Vec3::new(0.0, 1.5, 0.0),
            Vec3::new(3.0, 0.5, 2.0),
            0.4,
            0.12,
        );
        assert_eq!(sim.particle_count(), 1);
        assert_eq!(sim.lightning_bolt_count(), 1);
        let overlay = sim.build_overlay_splats(None, 4, 4, &[], 0.1);
        assert!(overlay.splats.len() >= 8, "bolt segments + debris chunk must emit splats");
        for _ in 0..6 {
            sim.step(0.1, |_| None);
        }
        assert_eq!(sim.lightning_bolt_count(), 0, "expired bolt must be pruned");
    }

    #[test]
    fn ribbon_trail_emits_dual_track_anisotropic_splats() {
        let mut rib = RibbonTrailComp::default();
        rib.render_mode = RibbonRenderMode::OpaquePixelSlash;
        for i in 0..8 {
            let a = i as f32 * 0.25;
            let base = Vec3::new(a.cos() * 0.5, 1.0, a.sin() * 0.5);
            let tip = Vec3::new(a.cos() * 1.6, 1.2, a.sin() * 1.6);
            rib.record_world_sample(base, tip, i as f32 * 0.02);
        }
        let mut splats = Vec::new();
        rib.emit_splats(0.15, None, 2, &mut splats);
        assert!(splats.len() >= 14, "expected smooth slash splats, got {}", splats.len());
    }

    #[test]
    fn contact_matrix_symmetric_specificity_and_ron_roundtrip() {
        let mat = ContactMatrixAsset::default_gameplay_matrix();
        let ron_s = mat.to_ron_pretty().unwrap();
        let back = ContactMatrixAsset::from_ron(&ron_s).unwrap();
        assert_eq!(mat, back);

        // Symmetric lookup: stone x metal must match metal x stone rule!
        let ev = ContactEvent {
            pos: [0.0, 0.5, 0.0],
            normal: [0.0, 1.0, 0.0],
            surface_a: "stone".into(),
            surface_b: "metal".into(),
            kind: ContactKind::Slash,
            impulse: 6.0,
            entity_a: None,
            entity_b: None,
            player_index: Some(0),
        };
        let plan = mat.resolve(&ev).expect("should match metal x stone slash");
        assert_eq!(plan.vfx_recipe.as_deref(), Some("metal_sparks"));
        assert_eq!(plan.audio_event.as_deref(), Some("Play_Impact_Metal_Stone"));
        assert!(plan.contact_mark.is_some());
        assert!(plan.rumble.is_some());
    }

    #[test]
    fn niagara_floating_dust_motes_prewarm_box_wrap_trails_and_velocity() {
        let sys = VfxSystemAsset::preset_floating_dust_motes();
        assert!(sys.validate().is_empty());
        let ron_s = sys.to_ron_pretty().unwrap();
        let back = VfxSystemAsset::from_ron(&ron_s).unwrap();
        assert_eq!(sys, back);

        // Lossless conversion from legacy VfxRecipeAsset
        let legacy = VfxRecipeAsset::preset_metal_sparks();
        let converted = VfxSystemAsset::from(&legacy);
        assert!(converted.validate().is_empty());
        assert_eq!(converted.emitters.len(), legacy.layers.len());

        let mut sim = VfxSimulator::default();
        let h = sim
            .spawn_system("floating_dust_motes", None, Vec3::ZERO, Vec3::Y, 1.0)
            .expect("floating_dust_motes preset must spawn");
        assert!(h > 0);
        // Prewarm must populate steady-state population on frame 0!
        assert!(
            sim.particle_count() >= 100,
            "prewarmed dust motes should reach steady-state count immediately, got {}",
            sim.particle_count()
        );
        sim.step_with_wind(1.0 / 30.0, |_| None, |_| (Vec3::new(0.8, 0.1, 0.2), 0.3), 1.0);
        let overlay = sim.build_overlay_splats(None, 4, 4, &[], 4.03);
        assert!(
            overlay.splats.len() >= 150,
            "expected mote splats + particle trail splats, got {}",
            overlay.splats.len()
        );
        assert_eq!(
            overlay.splats.len(),
            overlay.motion_deltas.len(),
            "motion_deltas must stay 1:1 with emitted splats"
        );
        assert!(
            overlay.materials.len() > 6,
            "OpaqueEmissive custom mote material should append cleanly after base 6 slots"
        );
        let moving = overlay
            .motion_deltas
            .iter()
            .filter(|d| (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) > 1e-8)
            .count();
        assert!(
            moving >= 50,
            "floating dust motes must emit non-zero per-splat world velocity deltas (moving={moving})"
        );
    }
}
