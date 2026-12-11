pub mod baker;
pub mod codec;
pub mod fracture;
pub mod palette;
pub mod recipe;
pub mod voxel;

pub use baker::{bake_all_bricks, bake_voxel_brick_splats};
pub use codec::{decode_sparse_bricks_b64, encode_sparse_bricks_b64};
pub use fracture::{BlastResult, DebrisIsland, MicroDebrisSpec, extract_disconnected_islands};
pub use palette::{
    DEFAULT_COLOR_JITTER, DEFAULT_EXPLOSIVE_POWER, EMPTY_MATERIAL_ID, FIRST_CUSTOM_SLOT,
    VoxelMaterialDef, VoxelMaterialId, VoxelPalette, derive_inner_color,
};
pub use recipe::{
    SparseVoxelEncoding, VoxelRecipe, build_recipe_volume, build_recipe_volume_with_palette,
};
pub use voxel::{
    AnchorPolicy, BRICK_SIZE, BrickCoord, DEFAULT_VOXEL_SIZE, DestructInspectSnapshot,
    DestructibleVoxelComp, MAX_VOLUME_DIM, ResolvedVoxelAsset, VoxelMaterialKind,
    VoxelMaterialProps, VoxelRaycastHit, VoxelVolume,
};

#[cfg(test)]
mod tests {
    use super::*;
    use engine_splat::sdf::SdfShape;
    use engine_splat::types::unpack_rgb_ramp;
    use glam::Vec3;

    /// Test 1: Teardown-style Watchtower Collapse.
    /// Blasting all 4 corner pillars at y=1 disconnects the entire upper tower as 1 clean
    /// `DebrisIsland` with exact `local_offset`, zero floating voxels left on parent, and
    /// exact voxel conservation (`parent + island + removed == initial`).
    #[test]
    fn teardown_watchtower_collapse() {
        let mut tower = DestructibleVoxelComp::new(
            VoxelRecipe::Watchtower {
                width: 10,
                height: 16,
                depth: 10,
            },
            0.20,
        );
        let initial_solids = tower.ensure_volume().solid_count();
        assert!(initial_solids > 200, "watchtower should be substantial");

        let vol_snapshot = tower.ensure_volume().clone();
        // Positions of the 4 corner pillars at y = 1 (each 2x2 footprint).
        let pillar_centers = [
            (vol_snapshot.voxel_center_local(0, 1, 0) + vol_snapshot.voxel_center_local(1, 1, 1))
                * 0.5,
            (vol_snapshot.voxel_center_local(8, 1, 0) + vol_snapshot.voxel_center_local(9, 1, 1))
                * 0.5,
            (vol_snapshot.voxel_center_local(0, 1, 8) + vol_snapshot.voxel_center_local(1, 1, 9))
                * 0.5,
            (vol_snapshot.voxel_center_local(8, 1, 8) + vol_snapshot.voxel_center_local(9, 1, 9))
                * 0.5,
        ];

        let mut total_removed = 0usize;
        let mut all_islands = Vec::new();
        let mut total_micro = 0usize;

        for (i, center) in pillar_centers.iter().enumerate() {
            // Blast radius 0.24m with power 4.0 breaches Stone (hardness 2.4) at y=1 only,
            // leaving y=0 base stubs grounded and intact!
            let res = tower.carve_sphere(*center, 0.24, 4.0);
            total_removed += res.removed_count;
            total_micro += res.micro_debris.len();
            if i < 3 {
                assert!(
                    res.detached_islands.is_empty(),
                    "tower must stay anchored while at least 1 pillar remains (after pillar {i})"
                );
            }
            all_islands.extend(res.detached_islands);
        }

        assert_eq!(
            all_islands.len(),
            1,
            "severing the 4th pillar should detach the upper tower as exactly 1 DebrisIsland"
        );
        assert_eq!(total_micro, 0, "upper tower is far larger than micro threshold");

        let island = &all_islands[0];
        let parent_remaining = tower.ensure_volume().solid_count();

        // Exact voxel conservation!
        assert_eq!(
            parent_remaining + island.voxel_count + total_removed,
            initial_solids,
            "voxel count must be conserved across parent, island, and blast removals"
        );

        // Parent must only retain anchored ground stubs (y == 0), zero floating voxels!
        let parent_vol = tower.ensure_volume();
        for z in 0..parent_vol.dims[2] {
            for y in 1..parent_vol.dims[1] {
                for x in 0..parent_vol.dims[0] {
                    assert_eq!(
                        parent_vol.get(x, y, z),
                        VoxelMaterialKind::Empty,
                        "no floating voxel may remain at ({x},{y},{z}) on parent"
                    );
                }
            }
        }
        assert!(parent_remaining > 0, "grounded y=0 pillar bases should remain");

        // Verify exact zero-pop `local_offset`: every solid voxel in the island maps to the
        // exact same local position it occupied in the original parent volume!
        assert!(island.mass > 0.0 && island.mass.is_finite());
        assert!(island.linear_vel.is_finite() && island.angular_vel.is_finite());
        let mut checked = 0usize;
        for z in 0..island.volume.dims[2] {
            for y in 0..island.volume.dims[1] {
                for x in 0..island.volume.dims[0] {
                    let imat = island.volume.get(x, y, z);
                    if !imat.is_solid() {
                        continue;
                    }
                    let reconstructed_parent_pos =
                        island.volume.voxel_center_local(x, y, z) + island.local_offset;
                    let orig_voxel = vol_snapshot
                        .local_to_voxel(reconstructed_parent_pos)
                        .expect("island voxel must map inside original parent volume");
                    let orig_center = vol_snapshot.voxel_center_local(
                        orig_voxel[0],
                        orig_voxel[1],
                        orig_voxel[2],
                    );
                    assert!(
                        reconstructed_parent_pos.distance(orig_center) < 1e-4,
                        "local_offset mismatch: reconstructed={reconstructed_parent_pos:?} orig={orig_center:?}"
                    );
                    assert_eq!(
                        vol_snapshot.get(orig_voxel[0], orig_voxel[1], orig_voxel[2]),
                        imat
                    );
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, island.voxel_count);
    }

    /// Test 2: WoodenBridge Fire Collapse.
    /// Stone abutments survive fire unscathed while Wood burns and unsupported bridge deck splits off.
    #[test]
    fn wooden_bridge_fire_collapse() {
        let mut bridge = DestructibleVoxelComp::new(
            VoxelRecipe::WoodenBridge {
                length: 18,
                width: 4,
                thickness: 2,
                pillar_height: 4,
            },
            0.20,
        );
        let orig = bridge.ensure_volume().clone();
        let initial_stone: usize = orig.count_material(VoxelMaterialKind::Stone);
        assert!(initial_stone > 0);

        // Burn across the left wood deck joint & right wood deck joint so the central wood span
        // loses connection to both Stone abutments and collapses as a DebrisIsland!
        let left_joint = orig.voxel_center_local(4, 4, 1);
        let right_joint = orig.voxel_center_local(13, 4, 1);

        let r1 = bridge.burn_flammable_sphere(left_joint, 0.70, 1.0);
        assert!(r1.removed_count > 0, "left wood deck joint must burn");

        let r2 = bridge.burn_flammable_sphere(right_joint, 0.70, 1.0);
        assert!(r2.removed_count > 0, "right wood deck joint must burn");
        assert!(
            !r2.detached_islands.is_empty(),
            "unsupported center wood deck must detach as a DebrisIsland"
        );

        let after_stone: usize = bridge
            .ensure_volume()
            .count_material(VoxelMaterialKind::Stone);
        assert_eq!(
            after_stone, initial_stone,
            "fireproof Stone abutments must survive 100% intact"
        );

        // Verify reset_damage restores the pristine bridge 100%.
        bridge.reset_damage();
        assert_eq!(bridge.ensure_volume().solid_count(), orig.solid_count());
        assert!((bridge.integrity() - 1.0).abs() < 1e-6);
    }

    /// Test 3: Explosive OilBarrel Chain Detonation.
    /// Burning or blasting an OilBarrel ignites its Explosive core, populates `secondary_explosions`,
    /// and shatters the barrel (including Metal hoops!).
    #[test]
    fn explosive_oil_barrel_chain_detonation() {
        let mut barrel = DestructibleVoxelComp::new(
            VoxelRecipe::OilBarrel {
                radius_vox: 2,
                height: 6,
            },
            0.18,
        );
        let initial = barrel.ensure_volume().solid_count();
        assert!(initial > 50);

        let hit_pos = barrel.ensure_volume().voxel_center_local(2, 3, 2);
        let res = barrel.burn_flammable_sphere(hit_pos, 0.28, 1.0);

        assert!(
            !res.secondary_explosions.is_empty(),
            "igniting OilBarrel must trigger secondary_explosions"
        );
        assert!(
            res.removed_count > initial / 2,
            "chain detonation should destroy most/all of the barrel (removed {} of {})",
            res.removed_count,
            initial
        );
        assert!(barrel.integrity() < 0.5);
    }

    /// Test 4: Hardness Gating, Micro-Debris vs Large Island Split, and Secondary Fragment Split.
    #[test]
    fn hardness_gating_micro_debris_and_secondary_split() {
        // Build a 16x6x4 custom slab: Metal base column on left, Wood bridge, Glass chips, and a large Stone block on right.
        let dims = [16, 6, 4];
        let mut vol = VoxelVolume::new_empty(dims, 0.20, AnchorPolicy::BottomLayer);
        // Metal left pillar (x=0..2, y=0..6)
        for z in 0..4 {
            for y in 0..6 {
                for x in 0..2 {
                    vol.set(x, y, z, VoxelMaterialKind::Metal);
                }
            }
        }
        // Wood connecting bar (x=2..8, y=3..5, z=1..3)
        for z in 1..3 {
            for y in 3..5 {
                for x in 2..8 {
                    vol.set(x, y, z, VoxelMaterialKind::Wood);
                }
            }
        }
        // Tiny Glass nub on top of Wood (3 voxels -> micro debris when detached)
        vol.set(5, 5, 1, VoxelMaterialKind::Glass);
        vol.set(5, 5, 2, VoxelMaterialKind::Glass);
        // Large Stone cantilever block on right (x=8..14, y=2..6, z=0..4 -> 6*4*4 = 96 voxels)
        for z in 0..4 {
            for y in 2..6 {
                for x in 8..14 {
                    vol.set(x, y, z, VoxelMaterialKind::Stone);
                }
            }
        }

        let mut comp = DestructibleVoxelComp::new(
            VoxelRecipe::Custom {
                dims,
                cells: vol.to_dense_cells(),
            },
            0.20,
        );
        let initial_metal: usize = comp
            .ensure_volume()
            .count_material(VoxelMaterialKind::Metal);

        // Weak blast (power 1.6) next to Metal + Wood + Glass:
        // Breaks Wood (1.0) and Glass (0.45) cleanly, leaves Metal (4.5) 100% intact!
        let blast_pt = comp.ensure_volume().voxel_center_local(2, 4, 1);
        let res = comp.carve_sphere(blast_pt, 0.55, 1.6);

        let after_metal: usize = comp
            .ensure_volume()
            .count_material(VoxelMaterialKind::Metal);
        assert_eq!(after_metal, initial_metal, "weak blast must not damage Metal");
        assert!(res.removed_count > 0);
        assert_eq!(
            res.detached_islands.len(),
            1,
            "large Stone block should detach as a DebrisIsland"
        );

        // Now perform a secondary blast on the detached NoneFreeFloating DebrisIsland to split it in half!
        let mut frag = DestructibleVoxelComp::from_fragment_volume(
            res.detached_islands[0].volume.clone(),
            comp.splat_scale,
            comp.outline_group_id,
            comp.generation + 1,
        );
        frag.micro_debris_threshold = 8;
        let frag_dims = frag.ensure_volume().dims;
        let mid_x = frag_dims[0] / 2;
        let slice_min = frag.ensure_volume().voxel_center_local(mid_x, 0, 0) - Vec3::new(0.11, 0.2, 0.2);
        let slice_max =
            frag.ensure_volume()
                .voxel_center_local(mid_x, frag_dims[1] - 1, frag_dims[2] - 1)
                + Vec3::new(0.11, 0.2, 0.2);
        let split_res = frag.carve_box(slice_min, slice_max, 4.0);
        assert!(
            !split_res.detached_islands.is_empty(),
            "secondary slice through NoneFreeFloating island must split off a sub-island"
        );
        assert!(
            frag.ensure_volume().solid_count() > 0,
            "primary half of NoneFreeFloating fragment must remain on frag"
        );

        // Also test micro_debris classification when a tiny (<=12) cluster detaches.
        let mut small_test = DestructibleVoxelComp::new(
            VoxelRecipe::Custom {
                dims: [4, 5, 4],
                cells: {
                    let mut v = VoxelVolume::new_empty([4, 5, 4], 0.2, AnchorPolicy::BottomLayer);
                    // 1x5 pillar of Wood: carving y=1 leaves 3 voxels above (<=12 -> micro_debris)
                    for y in 0..5 {
                        v.set(1, y, 1, VoxelMaterialKind::Wood);
                    }
                    v.to_dense_cells()
                },
            },
            0.2,
        );
        let cut = small_test.ensure_volume().voxel_center_local(1, 1, 1);
        let micro_res = small_test.carve_sphere(cut, 0.12, 2.0);
        assert!(micro_res.detached_islands.is_empty());
        assert_eq!(
            micro_res.micro_debris.len(),
            3,
            "3 detached voxels above the cut should become micro_debris"
        );
    }

    /// Test 5: 6-Neighbor Surface Culling + 8x8x8 Brick Halo Hash Invalidation & Fractured Inner Color.
    #[test]
    fn surface_culling_and_brick_halo_hash_invalidation() {
        // 16x8x8 solid Stone block spans 2 bricks along X: (0,0,0) and (1,0,0).
        // Add a third brick (2,0,0) by making dims [24, 8, 8].
        let dims = [24, 8, 8];
        let mut vol = VoxelVolume::new_empty(dims, 0.20, AnchorPolicy::BottomLayer);
        for z in 0..8 {
            for y in 0..8 {
                for x in 0..24 {
                    vol.set(x, y, z, VoxelMaterialKind::Stone);
                }
            }
        }
        let mut comp = DestructibleVoxelComp::new(
            VoxelRecipe::Custom {
                dims,
                cells: vol.to_dense_cells(),
            },
            0.20,
        );

        // Verify 6-neighbor surface culling: total solid = 24*8*8 = 1536, interior = 22*6*6 = 792,
        // so outer shell MUST emit exactly 1536 - 792 = 744 splats!
        let baked_before = bake_all_bricks(&comp);
        assert_eq!(baked_before.len(), 3);
        let total_splats: usize = baked_before.iter().map(|(_, _, s)| s.len()).sum();
        assert_eq!(
            total_splats,
            24 * 8 * 8 - 22 * 6 * 6,
            "interior voxels must be 100% culled"
        );

        let h0_before = comp.ensure_volume().brick_content_hash(BrickCoord::new(0, 0, 0));
        let h1_before = comp.ensure_volume().brick_content_hash(BrickCoord::new(1, 0, 0));
        let h2_before = comp.ensure_volume().brick_content_hash(BrickCoord::new(2, 0, 0));

        // Carve a single interior-adjacent voxel right at brick boundary x = 7 (inside brick 0,0,0)!
        let boundary_pt = comp.ensure_volume().voxel_center_local(7, 4, 4);
        let res = comp.carve_sphere(boundary_pt, 0.08, 4.0);
        assert_eq!(res.removed_count, 1);

        let h0_after = comp.ensure_volume().brick_content_hash(BrickCoord::new(0, 0, 0));
        let h1_after = comp.ensure_volume().brick_content_hash(BrickCoord::new(1, 0, 0));
        let h2_after = comp.ensure_volume().brick_content_hash(BrickCoord::new(2, 0, 0));

        assert_ne!(h0_before, h0_after, "brick (0,0,0) containing x=7 must invalidate");
        assert_ne!(
            h1_before, h1_after,
            "neighbor brick (1,0,0) halo adjacent to x=7 MUST invalidate"
        );
        assert_eq!(
            h2_before, h2_after,
            "unrelated brick (2,0,0) hash MUST remain unchanged"
        );
        assert!(res.dirty_bricks.contains(&BrickCoord::new(0, 0, 0)));
        assert!(res.dirty_bricks.contains(&BrickCoord::new(1, 0, 0)));
        assert!(!res.dirty_bricks.contains(&BrickCoord::new(2, 0, 0)));

        // Neighbor voxel (8, 4, 4) inside brick (1,0,0) is now newly exposed and damaged,
        // so baking brick (1,0,0) must emit a splat at (8,4,4) using Stone's darker inner_color!
        assert!(comp.ensure_volume().is_exposed_damage(8, 4, 4));
        let b1_splats = bake_voxel_brick_splats(comp.ensure_volume(), BrickCoord::new(1, 0, 0), 1.05, 1);
        let exposed_pos = comp.ensure_volume().voxel_center_local(8, 4, 4);
        let exposed_splat = b1_splats
            .iter()
            .find(|s| s.position().distance(exposed_pos) < 1e-4)
            .expect("newly exposed boundary voxel (8,4,4) must now emit a splat");
        let (rgb, _) = unpack_rgb_ramp(exposed_splat.cov0_color[3]);
        let stone_props = VoxelMaterialKind::Stone.props();
        // Exposed inner_color is ~[96, 100, 110] (±6% jitter), noticeably darker than outer [132, 136, 144].
        assert!(
            rgb[0] < stone_props.color[0] - 15,
            "fractured face should use inner_color (~{}), got {:?}",
            stone_props.inner_color[0],
            rgb
        );
    }

    /// Test 6: 3D DDA Raycast Accuracy, RON Sparse Override Roundtrip, Ice Melting, FromSdf, and Adversarial NaN/Inf/OOB Guards.
    #[test]
    fn raycast_ron_roundtrip_and_adversarial_guards() {
        // 1. Exact 3D DDA raycast on StoneWall with arch opening:
        //    Ray through arch opening misses; ray into Stone pillar hits exact front face & normal!
        let mut wall = DestructibleVoxelComp::new(
            VoxelRecipe::StoneWall {
                width: 9,
                height: 8,
                depth: 3,
                arch_opening: true,
            },
            0.25,
        );
        let vol = wall.ensure_volume();
        // Ray straight through the center arch opening at y = 0.25 (z from -5 -> +5): should MISS.
        let arch_miss = vol.raycast_local(Vec3::new(0.0, 0.25, -3.0), Vec3::Z, 10.0);
        assert!(arch_miss.is_none(), "ray through arch opening should pass cleanly");

        // Ray into solid left Stone pillar at x = voxel 0 center, y = voxel 2 center, from z = -3 along +Z.
        let target_center = vol.voxel_center_local(0, 2, 0);
        let hit = vol
            .raycast_local(Vec3::new(target_center.x, target_center.y, -3.0), Vec3::Z, 10.0)
            .expect("ray into solid pillar must hit");
        assert_eq!(hit.voxel, [0, 2, 0]);
        assert_eq!(hit.material, VoxelMaterialKind::Stone);
        assert!(
            (Vec3::from(hit.normal) - Vec3::NEG_Z).length() < 1e-4,
            "front face normal should be -Z, got {:?}",
            hit.normal
        );
        let expected_dist = (target_center.z - 0.5 * vol.voxel_size) - (-3.0);
        assert!(
            (hit.distance - expected_dist).abs() < 1e-4,
            "hit dist {} vs expected {}",
            hit.distance,
            expected_dist
        );

        // 2. RON sparse override roundtrip preserves exact carved volume + exposed damage mask!
        let carve_pos = wall.ensure_volume().voxel_center_local(0, 2, 0);
        let carve_res = wall.carve_sphere(carve_pos, 0.30, 4.0);
        assert!(carve_res.removed_count > 0);
        let solids_before = wall.ensure_volume().solid_count();
        let fp_before = wall.compute_fingerprint();

        let ron_text = ron::to_string(&wall).expect("RON serialize must succeed");
        let mut restored: DestructibleVoxelComp =
            ron::from_str(&ron_text).expect("RON deserialize must succeed");
        assert!(
            restored.cached_volume.is_none(),
            "#[serde(skip)] cache must start empty after deserialize"
        );
        assert_eq!(restored.ensure_volume().solid_count(), solids_before);
        assert_eq!(restored.compute_fingerprint(), fp_before);
        let snap = restored.inspect_snapshot();
        assert_eq!(snap.current_solid_count, solids_before);
        assert!(snap.integrity > 0.0 && snap.integrity < 1.0);

        // 3. Ice melting & FromSdf voxelization check.
        let mut ice_sphere = DestructibleVoxelComp::new(
            VoxelRecipe::FromSdf {
                shape: SdfShape::Sphere { radius: 0.9 },
                dims: [12, 12, 12],
                material: VoxelMaterialKind::Ice,
            },
            0.18,
        );
        let ice_initial = ice_sphere.ensure_volume().solid_count();
        assert!(ice_initial > 100);
        let melt_res = ice_sphere.melt_ice_sphere(Vec3::new(0.0, 1.08, 0.0), 0.5);
        assert!(melt_res.removed_count > 0);

        // 4. Adversarial NaN / Inf / Zero / Negative / OOB guards.
        let nan_vec = Vec3::new(f32::NAN, f32::INFINITY, f32::NEG_INFINITY);
        assert!(restored.ensure_volume().local_to_voxel(nan_vec).is_none());
        assert!(restored.ensure_volume().raycast_local(nan_vec, Vec3::Z, 5.0).is_none());
        assert!(restored.ensure_volume().raycast_local(Vec3::ZERO, Vec3::ZERO, 5.0).is_none());
        assert!(restored.ensure_volume().raycast_local(Vec3::ZERO, Vec3::Z, -1.0).is_none());
        assert!(restored.ensure_volume().raycast_local(Vec3::ZERO, Vec3::Z, f32::NAN).is_none());
        assert_eq!(restored.carve_sphere(nan_vec, 2.0, 5.0).removed_count, 0);
        assert_eq!(restored.carve_sphere(Vec3::ZERO, f32::NAN, 5.0).removed_count, 0);
        assert_eq!(restored.carve_sphere(Vec3::ZERO, -2.0, 5.0).removed_count, 0);
        assert_eq!(restored.carve_sphere(Vec3::ZERO, 2.0, -5.0).removed_count, 0);
        assert_eq!(restored.burn_flammable_sphere(nan_vec, 1.0, 1.0).removed_count, 0);
        assert_eq!(restored.melt_ice_sphere(Vec3::ZERO, f32::INFINITY).removed_count, 0);

        // OOB voxel & brick queries must never panic.
        let oob_vol = VoxelVolume::new_empty([0, 999, 0], -5.0, AnchorPolicy::BottomLayer);
        assert_eq!(oob_vol.dims, [1, MAX_VOLUME_DIM, 1]);
        assert!((oob_vol.voxel_size - DEFAULT_VOXEL_SIZE).abs() < 1e-6);
        assert_eq!(oob_vol.get(999, 999, 999), VoxelMaterialKind::Empty);
        assert!(bake_voxel_brick_splats(&oob_vol, BrickCoord::new(99, 99, 99), f32::NAN, 1).is_empty());

        // Manually constructed zero-dim volume must not panic on raycast or mass queries.
        let zero_vol = VoxelVolume {
            dims: [0, 0, 0],
            voxel_size: 0.2,
            bricks: std::collections::BTreeMap::new(),
            anchor_policy: AnchorPolicy::BottomLayer,
            palette: VoxelPalette::default(),
        };
        assert!(zero_vol.raycast_local(Vec3::ZERO, Vec3::Z, 5.0).is_none());
        assert_eq!(zero_vol.compute_mass_and_com(), (0.0, Vec3::ZERO));

        // Phase 4A: 128³ sparse 8³-brick storage uses zero memory for empty bricks + XYZ Mirror sculpt!
        let mut sparse_vol = VoxelVolume::new_empty([128, 128, 128], 0.1, AnchorPolicy::BottomLayer);
        assert_eq!(sparse_vol.active_brick_count(), 0);
        let added = sparse_vol.sculpt_sphere(
            Vec3::new(1.5, 2.0, 0.5),
            0.35,
            VoxelMaterialKind::Stone,
            false,
            [true, false, false],
        );
        assert!(added > 20, "mirrored sphere sculpt must add voxels");
        assert!(
            sparse_vol.active_brick_count() <= 16,
            "128³ sparse volume must only allocate touched 8³ bricks, got {}",
            sparse_vol.active_brick_count()
        );
        let box_added = sparse_vol.sculpt_box_fill([0, 0, 0], [3, 3, 3], VoxelMaterialKind::Brick);
        assert_eq!(box_added, 64);

        // JsonSchema generation must succeed for ECS & RPC types.
        let comp_schema = schemars::schema_for!(DestructibleVoxelComp);
        let snap_schema = schemars::schema_for!(DestructInspectSnapshot);
        let blast_schema = schemars::schema_for!(BlastResult);
        assert!(serde_json::to_string(&comp_schema).is_ok());
        assert!(serde_json::to_string(&snap_schema).is_ok());
        assert!(serde_json::to_string(&blast_schema).is_ok());
    }

    #[test]
    fn dda_near_zero_direction_outward_grazing_and_explicit_anchors() {
        // 1. Near-zero / subnormal ray direction must not overflow DDA or step sideways into empty/wrong voxels
        let mut vol = VoxelVolume::new_empty([6, 6, 6], 0.2, AnchorPolicy::BottomLayer);
        // Place solid pillar strictly at x=4, z=4, leaving x=2 empty
        for y in 0..6 {
            vol.set(4, y, 4, VoxelMaterialKind::Stone);
        }
        let empty_lane = vol.voxel_center_local(2, 2, 0);
        let miss = vol.raycast_local(
            Vec3::new(empty_lane.x, empty_lane.y, -2.0),
            Vec3::new(1e-20, 0.0, 1.0),
            10.0,
        );
        assert!(
            miss.is_none(),
            "Subnormal X component must not overflow DDA sideways into x=4 pillar: {miss:?}"
        );

        // 2. Outward-pointing rays starting on ALL 6 outer AABB faces must return None (no grazing false hit!)
        let mut solid_cube = VoxelVolume::new_empty([4, 4, 4], 0.25, AnchorPolicy::BottomLayer);
        for z in 0..4 {
            for y in 0..4 {
                for x in 0..4 {
                    solid_cube.set(x, y, z, VoxelMaterialKind::Brick);
                }
            }
        }
        let (bmin, bmax) = solid_cube.local_bounds();
        let mid = (bmin + bmax) * 0.5;
        let outward_cases = [
            (Vec3::new(bmax.x, mid.y, mid.z), Vec3::X),
            (Vec3::new(bmin.x, mid.y, mid.z), Vec3::NEG_X),
            (Vec3::new(mid.x, bmax.y, mid.z), Vec3::Y),
            (Vec3::new(mid.x, bmin.y, mid.z), Vec3::NEG_Y),
            (Vec3::new(mid.x, mid.y, bmax.z), Vec3::Z),
            (Vec3::new(mid.x, mid.y, bmin.z), Vec3::NEG_Z),
        ];
        for (o, dir) in outward_cases {
            assert!(
                solid_cube.raycast_local(o, dir, 5.0).is_none(),
                "Outward ray from AABB face {o:?} dir {dir:?} must not false-hit"
            );
        }

        // 3. AnchorPolicy::ExplicitCoords anchors only the specified bracket coordinates!
        let mut comp = DestructibleVoxelComp {
            recipe: VoxelRecipe::CrateStack {
                width: 6,
                height: 4,
                depth: 4,
            },
            voxel_size: 0.2,
            anchor_policy: AnchorPolicy::ExplicitCoords {
                coords: vec![[0, 3, 2]],
            },
            micro_debris_threshold: 4,
            ..Default::default()
        };
        // Carve a vertical slice at x=2 severing right half (x=3..6) from the explicit left anchor [0,3,2]
        let slice_x = comp.ensure_volume().voxel_center_local(2, 2, 2).x;
        let res = comp.carve_box(
            Vec3::new(slice_x - 0.12, -0.1, -1.0),
            Vec3::new(slice_x + 0.12, 2.0, 1.0),
            10.0,
        );
        assert_eq!(
            res.detached_islands.len(),
            1,
            "Severing right half from ExplicitCoords anchor [0,3,2] must detach 1 island"
        );
        assert!(comp.ensure_volume().get(0, 3, 2).is_solid());
        assert!(!comp.ensure_volume().get(5, 2, 2).is_solid());
    }

    #[test]
    fn custom_palette_255_slots_and_data_driven_fracture() {
        // Slot 20: Obsidian (hardness 8.0, dark purple)
        // Slot 42: Custom C4 (explosive_radius 2.4, explosive_power 10.0, yellow-orange)
        // Slot 99: Meltable Wax (meltable=true, flammability=0.0, cream)
        // Slot 255: High-slot Neon Crystal (tests full 8-bit slot range up to 255)
        let mut pal = VoxelPalette::default();
        let mut obsidian = VoxelMaterialDef::from_rgb_and_kind("Obsidian", [42, 24, 62], VoxelMaterialKind::Stone);
        obsidian.hardness = 8.0;
        obsidian.density = 3.2;
        obsidian.color_jitter = 0.0;
        pal.set(20, obsidian);

        let mut c4 = VoxelMaterialDef::from_rgb_and_kind("C4", [245, 210, 40], VoxelMaterialKind::Explosive);
        c4.hardness = 0.5;
        c4.explosive_radius = 0.65;
        c4.explosive_power = 10.0;
        pal.set(42, c4);

        let mut wax = VoxelMaterialDef::from_rgb_and_kind("Wax", [240, 226, 180], VoxelMaterialKind::Wood);
        wax.flammability = 0.0;
        wax.meltable = true;
        pal.set(99, wax);

        let neon = VoxelMaterialDef::from_rgb_and_kind("NeonCrystal", [30, 250, 220], VoxelMaterialKind::Glass);
        pal.set(255, neon);

        let mut vol = VoxelVolume::new_empty([12, 6, 4], 0.20, AnchorPolicy::BottomLayer);
        vol.palette = pal.clone();
        // Left Obsidian wall (x=0..4)
        for z in 0..4 {
            for y in 0..6 {
                for x in 0..4 {
                    vol.set_id(x, y, z, 20);
                }
            }
        }
        // C4 charge embedded next to Obsidian at (4, 2, 1)
        vol.set_id(4, 2, 1, 42);
        // Wax pillar at (8, 0..4, 1)
        for y in 0..4 {
            vol.set_id(8, y, 1, 99);
        }
        // High-slot 255 neon block at (10, 0..3, 1)
        for y in 0..3 {
            vol.set_id(10, y, 1, 255);
        }

        let mut comp = DestructibleVoxelComp::new(VoxelRecipe::from_volume_compressed(&vol), 0.20)
            .with_palette(pal);
        assert!(comp.ensure_volume().has_explosive());
        assert!(comp.ensure_volume().has_meltable());
        assert_eq!(comp.ensure_volume().get_id(10, 1, 1), 255);

        // 1. Standard power 5.0 blast directly on Obsidian cannot breach hardness 8.0
        let obs_pt = comp.ensure_volume().voxel_center_local(1, 2, 1);
        let weak_res = comp.carve_sphere(obs_pt, 0.35, 5.0);
        assert_eq!(weak_res.removed_count, 0, "Obsidian hardness 8.0 must resist power 5.0");

        // 2. Weak tap (power 1.0) on custom C4 slot 42 triggers chain blast with power 10.0 -> breaches Obsidian!
        let c4_pt = comp.ensure_volume().voxel_center_local(4, 2, 1);
        let c4_res = comp.carve_sphere(c4_pt, 0.15, 1.0);
        assert!(!c4_res.secondary_explosions.is_empty(), "C4 slot 42 must trigger secondary explosion");
        assert!(
            comp.ensure_volume().count_material_id(20) < 4 * 6 * 4,
            "C4 explosive_power 10.0 must breach Obsidian hardness 8.0"
        );

        // 3. Melt custom Wax slot 99 via melt_ice_sphere (data-driven meltable=true!)
        let wax_pt = comp.ensure_volume().voxel_center_local(8, 1, 1);
        let melt_res = comp.melt_ice_sphere(wax_pt, 0.6);
        assert!(melt_res.removed_count > 0, "Custom meltable Wax slot 99 must melt");
        assert_eq!(melt_res.primary_material_id, Some(99));

        // 4. Verify slot 255 baked splat preserves exact neon RGB (color_jitter default 0.06 -> close to [30,250,220])
        let b1 = bake_voxel_brick_splats(comp.ensure_volume(), BrickCoord::new(1, 0, 0), 1.05, 1);
        let neon_pos = comp.ensure_volume().voxel_center_local(10, 1, 1);
        let neon_splat = b1
            .iter()
            .find(|s| s.position().distance(neon_pos) < 1e-4)
            .expect("slot 255 voxel must emit splat");
        let (rgb, _) = unpack_rgb_ramp(neon_splat.cov0_color[3]);
        assert!(rgb[1] > 220 && rgb[2] > 190 && rgb[0] < 60, "Expected neon cyan, got {rgb:?}");
    }

    #[test]
    fn debris_island_inherits_custom_palette_and_compresses() {
        let mut pal = VoxelPalette::default();
        let mut jade = VoxelMaterialDef::from_rgb_and_kind("Jade", [40, 200, 110], VoxelMaterialKind::Stone);
        jade.color_jitter = 0.0;
        pal.set(33, jade);

        // 4x10x4 column: bottom 2 layers Wood, top 8 layers custom Jade (slot 33)
        let mut vol = VoxelVolume::new_empty([4, 10, 4], 0.20, AnchorPolicy::BottomLayer);
        vol.palette = pal.clone();
        for z in 0..4 {
            for x in 0..4 {
                for y in 0..2 {
                    vol.set(x, y, z, VoxelMaterialKind::Wood);
                }
                for y in 2..10 {
                    vol.set_id(x, y, z, 33);
                }
            }
        }
        let mut comp = DestructibleVoxelComp::new(VoxelRecipe::from_volume_compressed(&vol), 0.20)
            .with_palette(pal);
        let cut_min = comp.ensure_volume().voxel_center_local(0, 1, 0) - Vec3::splat(0.15);
        let cut_max = comp.ensure_volume().voxel_center_local(3, 1, 3) + Vec3::splat(0.15);
        let res = comp.carve_box(cut_min, cut_max, 2.0);
        assert_eq!(res.detached_islands.len(), 1);
        let island = &res.detached_islands[0];
        assert!(island.volume.palette.get(33).is_some(), "DebrisIsland must inherit custom slot 33");

        let frag = DestructibleVoxelComp::from_fragment_volume(
            island.volume.clone(),
            comp.splat_scale,
            comp.outline_group_id,
            1,
        );
        assert!(
            matches!(frag.recipe, VoxelRecipe::SparseCompressed { .. }),
            "Detached fragment should serialize via SparseCompressed"
        );
        assert_eq!(frag.palette.get(33).unwrap().color, [40, 200, 110]);
        let ron_str = ron::to_string(&frag).expect("RON serialize fragment");
        let mut reloaded: DestructibleVoxelComp = ron::from_str(&ron_str).expect("RON deserialize fragment");
        assert_eq!(reloaded.ensure_volume().get_def(1, 1, 1).color, [40, 200, 110]);
    }

    #[test]
    fn palette_edit_invalidates_only_affected_brick_hashes() {
        let mut pal = VoxelPalette::default();
        pal.set(20, VoxelMaterialDef::from_rgb_and_kind("Cyan", [40, 200, 240], VoxelMaterialKind::Stone));
        pal.set(21, VoxelMaterialDef::from_rgb_and_kind("Gold", [240, 190, 40], VoxelMaterialKind::Metal));

        // Brick (0,0,0) uses slot 20; Brick (1,0,0) uses slot 21.
        let mut vol = VoxelVolume::new_empty([16, 8, 8], 0.2, AnchorPolicy::BottomLayer);
        vol.palette = pal;
        vol.set_id(2, 2, 2, 20);
        vol.set_id(10, 2, 2, 21);

        let h0_before = vol.brick_content_hash(BrickCoord::new(0, 0, 0));
        let h1_before = vol.brick_content_hash(BrickCoord::new(1, 0, 0));

        // Edit slot 20 color -> only brick (0,0,0) hash may change!
        let mut edited = vol.palette.resolve(20);
        edited.color = [255, 20, 140];
        vol.palette.set(20, edited);

        assert_ne!(vol.brick_content_hash(BrickCoord::new(0, 0, 0)), h0_before);
        assert_eq!(vol.brick_content_hash(BrickCoord::new(1, 0, 0)), h1_before);
    }

    #[test]
    fn sparse_compressed_roundtrip_and_adversarial_decode() {
        // 128³ volume with 2 scattered custom-colored blocks -> tiny compressed payload!
        let mut vol = VoxelVolume::new_empty([128, 128, 128], 0.15, AnchorPolicy::BottomLayer);
        vol.sculpt_box_fill_id([0, 0, 0], [5, 5, 5], 42);
        vol.sculpt_box_fill_id([120, 120, 120], [125, 125, 125], 200);
        let b64 = encode_sparse_bricks_b64(&vol);
        assert!(
            b64.len() < 1024,
            "128³ sparse volume should compress to < 1 KB Base64, got {} bytes",
            b64.len()
        );
        let decoded = decode_sparse_bricks_b64(
            &b64,
            vol.dims,
            vol.voxel_size,
            AnchorPolicy::BottomLayer,
            VoxelPalette::default(),
        )
        .expect("decode must succeed");
        assert_eq!(decoded.solid_count(), vol.solid_count());
        assert_eq!(decoded.get_id(3, 3, 3), 42);
        assert_eq!(decoded.get_id(122, 122, 122), 200);

        // Adversarial corrupt / bomb payload must fail cleanly without panicking.
        assert!(decode_sparse_bricks_b64("!!!not-base64!!!", [8, 8, 8], 0.2, AnchorPolicy::BottomLayer, VoxelPalette::default()).is_err());
        // Crafted LZ4 size prefix claiming 1 GiB uncompressed
        let fake_bomb = base64::Engine::encode(&base64::engine::general_purpose::STANDARD, [0x00, 0x00, 0x00, 0x40, 0x00]);
        assert!(decode_sparse_bricks_b64(&fake_bomb, [8, 8, 8], 0.2, AnchorPolicy::BottomLayer, VoxelPalette::default()).is_err());
    }
}
