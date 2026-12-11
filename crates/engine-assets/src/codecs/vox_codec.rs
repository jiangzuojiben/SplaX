//! Pure-Rust MagicaVoxel `.vox` (RIFF v150+) bidirectional codec with direct bridge to both
//! Pixel-GS `SplatAsset` (6-neighbor surface culled) and `DestructibleVoxelComp` (`VoxelVolume`)!

use crate::codecs::AssetImportOptions;
use engine_destruct::{
    AnchorPolicy, DestructibleVoxelComp, EMPTY_MATERIAL_ID, MAX_VOLUME_DIM, ResolvedVoxelAsset,
    VoxelMaterialDef, VoxelMaterialKind, VoxelPalette, VoxelRecipe, VoxelVolume,
};
use engine_splat::types::{
    AnimMode, FootprintShape, SplatGpu, WorldBuffer, compute_bounds, covariance_from_basis,
    tangent_basis, unpack_rgb_ramp,
};
use glam::{IVec3, Vec3};
use std::collections::{BTreeMap, HashMap};

const VOX_MAGIC: &[u8; 4] = b"VOX ";
const SPXM_CHUNK_ID: &[u8; 4] = b"SPXM";
const MAX_VOX_MODEL_DIM: u32 = 256;
const MAX_VOX_TOTAL_VOXELS: usize = 2_000_000;
const MAX_SPXM_BYTES: usize = 512 * 1024;

/// Parsed MagicaVoxel `MATL` chunk properties for a single palette index (`1..=255`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VoxRawMaterial {
    pub mat_type: String, // "_diffuse", "_metal", "_glass", "_emit", "_blend", etc.
    pub metal: f32,
    pub rough: f32,
    pub alpha: f32,
    pub emit: f32,
}

/// Options controlling how a MagicaVoxel `.vox` file is imported into a `DestructibleVoxelComp`.
#[derive(Clone, Debug)]
pub struct VoxDestructImportOptions {
    pub voxel_size: f32,
    pub max_dim: u32,
    pub preserve_palette: bool,
    /// When `Some(uri)`, emits a `VoxelRecipe::AssetRef` pre-hydrated with `ResolvedVoxelAsset`
    /// instead of embedding compressed bricks inline.
    pub asset_uri: Option<String>,
}

impl Default for VoxDestructImportOptions {
    fn default() -> Self {
        Self {
            voxel_size: 0.18,
            max_dim: MAX_VOLUME_DIM,
            preserve_palette: true,
            asset_uri: None,
        }
    }
}

/// Single solid voxel parsed from a MagicaVoxel `.vox` file in SplaX Y-up integer coordinates.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct VoxCell {
    pub x: i32,
    pub y: i32,
    pub z: i32,
    pub color_index: u8,
}

/// Parsed MagicaVoxel scene (all models flattened into SplaX Y-up coordinates with resolved palette).
#[derive(Clone, Debug)]
pub struct VoxScene {
    pub cells: Vec<VoxCell>,
    /// 256-entry RGBA palette (`palette[color_index]` where `color_index` is 1..=255).
    pub palette: [[u8; 4]; 256],
    /// Optional MagicaVoxel `MATL` physical/shading properties per palette index (`1..=255`).
    pub materials: HashMap<u8, VoxRawMaterial>,
    /// Optional SplaX lossless `SPXM` material table embedded by `encode_voxel_volume_to_vox`.
    pub splax_palette: Option<VoxelPalette>,
}

#[derive(Clone, Debug)]
struct RawVoxModel {
    size: [u32; 3], // MagicaVoxel (X, Y, Z) where Z is up
    voxels: Vec<[u8; 4]>,
}

#[derive(Clone, Debug)]
enum SceneNode {
    Transform {
        child_id: i32,
        translation: IVec3,
        rotation: u8,
    },
    Group {
        children: Vec<i32>,
    },
    Shape {
        model_ids: Vec<usize>,
    },
}

/// Parse a MagicaVoxel `.vox` RIFF file (`SIZE`, `XYZI`, `RGBA`, `nTRN`, `nGRP`, `nSHP`).
pub fn parse_vox_bytes(bytes: &[u8]) -> Result<VoxScene, String> {
    if bytes.len() < 20 || &bytes[0..4] != VOX_MAGIC {
        return Err("Invalid .vox file: missing 'VOX ' magic header".to_string());
    }
    let _version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if &bytes[8..12] != b"MAIN" {
        return Err("Invalid .vox file: missing 'MAIN' root chunk".to_string());
    }
    let main_content_sz = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let main_children_sz = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
    let children_start = 20usize
        .checked_add(main_content_sz)
        .ok_or("VOX MAIN offset overflow")?;
    let children_end = children_start
        .checked_add(main_children_sz)
        .ok_or("VOX MAIN size overflow")?
        .min(bytes.len());
    if children_start > bytes.len() {
        return Err("VOX MAIN chunk truncated".to_string());
    }

    let mut models: Vec<RawVoxModel> = Vec::new();
    let mut pending_size: Option<[u32; 3]> = None;
    let mut palette = default_magicavoxel_palette();
    let mut nodes: HashMap<i32, SceneNode> = HashMap::new();
    let mut materials: HashMap<u8, VoxRawMaterial> = HashMap::new();
    let mut splax_palette: Option<VoxelPalette> = None;

    let mut cur = children_start;
    while cur + 12 <= children_end {
        let id = &bytes[cur..cur + 4];
        let content_sz = u32::from_le_bytes(bytes[cur + 4..cur + 8].try_into().unwrap()) as usize;
        let child_sz = u32::from_le_bytes(bytes[cur + 8..cur + 12].try_into().unwrap()) as usize;
        cur += 12;
        let content_end = cur
            .checked_add(content_sz)
            .ok_or("VOX chunk content overflow")?;
        let chunk_end = content_end
            .checked_add(child_sz)
            .ok_or("VOX chunk child overflow")?;
        if chunk_end > children_end {
            return Err(format!(
                "VOX chunk '{}' truncated (extends past MAIN)",
                String::from_utf8_lossy(id)
            ));
        }
        let content = &bytes[cur..content_end];

        match id {
            b"SIZE" if content.len() >= 12 => {
                let sx = u32::from_le_bytes(content[0..4].try_into().unwrap());
                let sy = u32::from_le_bytes(content[4..8].try_into().unwrap());
                let sz = u32::from_le_bytes(content[8..12].try_into().unwrap());
                if sx == 0 || sy == 0 || sz == 0 || sx > MAX_VOX_MODEL_DIM || sy > MAX_VOX_MODEL_DIM || sz > MAX_VOX_MODEL_DIM {
                    return Err(format!("Invalid VOX SIZE ({sx}, {sy}, {sz})"));
                }
                pending_size = Some([sx, sy, sz]);
            }
            b"XYZI" if content.len() >= 4 => {
                let num = u32::from_le_bytes(content[0..4].try_into().unwrap()) as usize;
                if num > MAX_VOX_TOTAL_VOXELS {
                    return Err(format!("VOX XYZI count {num} exceeds safety cap"));
                }
                if 4 + num * 4 > content.len() {
                    return Err("VOX XYZI chunk truncated".to_string());
                }
                let mut voxels = Vec::with_capacity(num);
                for i in 0..num {
                    let off = 4 + i * 4;
                    voxels.push([
                        content[off],
                        content[off + 1],
                        content[off + 2],
                        content[off + 3],
                    ]);
                }
                let size = pending_size.take().unwrap_or([32, 32, 32]);
                models.push(RawVoxModel { size, voxels });
            }
            b"RGBA" if content.len() >= 1024 => {
                // MagicaVoxel RGBA stores entries 0..254 corresponding to palette indices 1..255
                for i in 0..255 {
                    let off = i * 4;
                    palette[i + 1] = [
                        content[off],
                        content[off + 1],
                        content[off + 2],
                        content[off + 3],
                    ];
                }
            }
            b"nTRN" => {
                if let Some((nid, node)) = parse_ntrn(content) {
                    nodes.insert(nid, node);
                }
            }
            b"nGRP" => {
                if let Some((nid, node)) = parse_ngrp(content) {
                    nodes.insert(nid, node);
                }
            }
            b"nSHP" => {
                if let Some((nid, node)) = parse_nshp(content) {
                    nodes.insert(nid, node);
                }
            }
            b"MATL" => {
                if let Some((slot, mat)) = parse_matl(content) {
                    materials.insert(slot, mat);
                }
            }
            b"SPXM" if content.len() <= MAX_SPXM_BYTES => {
                if let Ok(pal) = serde_json::from_slice::<VoxelPalette>(content) {
                    splax_palette = Some(pal);
                }
            }
            _ => {}
        }
        cur = chunk_end;
    }

    if models.is_empty() {
        return Err("VOX file contains zero XYZI voxel models".to_string());
    }

    let mut placements: Vec<(usize, IVec3, [[i32; 3]; 3])> = Vec::new();
    if nodes.contains_key(&0) {
        let mut stack_guard = 0u32;
        traverse_vox_scene(
            &nodes,
            0,
            IVec3::ZERO,
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            &mut stack_guard,
            &mut placements,
        );
    }
    if placements.is_empty() {
        for (i, _) in models.iter().enumerate() {
            placements.push((i, IVec3::ZERO, [[1, 0, 0], [0, 1, 0], [0, 0, 1]]));
        }
    }

    // Flatten into SplaX Y-up integer grid: MagicaVoxel (x, y_depth, z_up) -> SplaX (x, z_up, -y_depth)
    let mut cell_map: BTreeMap<(i32, i32, i32), u8> = BTreeMap::new();
    for (mid, trans, rot) in placements {
        let Some(model) = models.get(mid) else {
            continue;
        };
        let half = IVec3::new(
            (model.size[0] / 2) as i32,
            (model.size[1] / 2) as i32,
            (model.size[2] / 2) as i32,
        );
        let use_center = !nodes.is_empty();
        for &[vx, vy, vz, ci] in &model.voxels {
            if ci == 0 {
                continue;
            }
            let local = if use_center {
                IVec3::new(vx as i32, vy as i32, vz as i32) - half
            } else {
                IVec3::new(vx as i32, vy as i32, vz as i32)
            };
            let rx = (rot[0][0] as i64 * local.x as i64
                + rot[0][1] as i64 * local.y as i64
                + rot[0][2] as i64 * local.z as i64
                + trans.x as i64)
                .clamp(-1_000_000, 1_000_000) as i32;
            let ry = (rot[1][0] as i64 * local.x as i64
                + rot[1][1] as i64 * local.y as i64
                + rot[1][2] as i64 * local.z as i64
                + trans.y as i64)
                .clamp(-1_000_000, 1_000_000) as i32;
            let rz = (rot[2][0] as i64 * local.x as i64
                + rot[2][1] as i64 * local.y as i64
                + rot[2][2] as i64 * local.z as i64
                + trans.z as i64)
                .clamp(-1_000_000, 1_000_000) as i32;
            // Convert MagicaVoxel Z-up `(rx, ry, rz)` -> SplaX Y-up `(rx, rz, -ry)`
            cell_map.insert((rx, rz, -ry), ci);
            if cell_map.len() >= MAX_VOX_TOTAL_VOXELS {
                break;
            }
        }
    }

    if cell_map.is_empty() {
        return Err("VOX file produced zero solid voxels".to_string());
    }

    // Normalize so Y starts at 0 and X/Z are centered around 0
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut min_z = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_z = i32::MIN;
    for &(x, y, z) in cell_map.keys() {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        min_z = min_z.min(z);
        max_x = max_x.max(x);
        max_z = max_z.max(z);
    }
    let cx = ((min_x as i64 + max_x as i64) / 2) as i32;
    let cz = ((min_z as i64 + max_z as i64) / 2) as i32;
    let cells = cell_map
        .into_iter()
        .map(|((x, y, z), color_index)| VoxCell {
            x: x.saturating_sub(cx),
            y: y.saturating_sub(min_y),
            z: z.saturating_sub(cz),
            color_index,
        })
        .collect();

    Ok(VoxScene {
        cells,
        palette,
        materials,
        splax_palette,
    })
}

/// Decode MagicaVoxel `.vox` directly to 6-neighbor surface-culled Pixel-GS `WorldBuffer`.
pub fn decode_vox_to_splats(
    name: impl Into<String>,
    bytes: &[u8],
    opts: &AssetImportOptions,
) -> Result<WorldBuffer, String> {
    let scene = parse_vox_bytes(bytes)?;
    let vs = opts.res.unwrap_or(0.16).clamp(0.02, 1.0);
    let mut grid: HashMap<(i32, i32, i32), u8> = HashMap::with_capacity(scene.cells.len());
    for c in &scene.cells {
        grid.insert((c.x, c.y, c.z), c.color_index);
    }

    const DIRS: [(IVec3, Vec3); 6] = [
        (IVec3::X, Vec3::X),
        (IVec3::NEG_X, Vec3::NEG_X),
        (IVec3::Y, Vec3::Y),
        (IVec3::NEG_Y, Vec3::NEG_Y),
        (IVec3::Z, Vec3::Z),
        (IVec3::NEG_Z, Vec3::NEG_Z),
    ];

    let footprint = if opts.stylize_pixel {
        FootprintShape::HardDisc
    } else {
        FootprintShape::SoftGaussian
    };
    let r_maj = vs * 0.62;
    let r_min = vs * 0.48;

    let mut splats = Vec::with_capacity(scene.cells.len());
    for (idx, c) in scene.cells.iter().enumerate() {
        let mut exposed_normal = Vec3::ZERO;
        let mut exposed = false;
        for (off, n) in DIRS {
            if !grid.contains_key(&(c.x + off.x, c.y + off.y, c.z + off.z)) {
                exposed = true;
                exposed_normal += n;
            }
        }
        if !exposed {
            continue;
        }
        let n = if exposed_normal.length_squared() > 1e-4 {
            exposed_normal.normalize()
        } else {
            Vec3::Y
        };
        let (t1, t2) = tangent_basis(n);
        let cov = covariance_from_basis(t1, t2, n, r_maj, r_maj, r_min);
        let rgba = scene.palette[c.color_index as usize];
        let pos = Vec3::new(
            (c.x as f32 + 0.5) * vs,
            (c.y as f32 + 0.5) * vs,
            (c.z as f32 + 0.5) * vs,
        );
        splats.push(SplatGpu::new(
            pos,
            (rgba[3] as f32 / 255.0).clamp(0.05, 1.0),
            cov,
            [rgba[0], rgba[1], rgba[2]],
            0,
            1,
            footprint,
            (idx & 0xFF) as u8,
            n,
            AnimMode::Static,
            0.0,
            0.0,
            0.0,
        ));
    }

    Ok(WorldBuffer::from_splats(name, splats))
}

/// Deterministic 64-bit FNV-1a hash of raw bytes (used for external `.vox` asset hydration caching).
pub fn hash_vox_bytes(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Decode a MagicaVoxel `.vox` byte buffer into a `VoxelVolume` with either full 255-slot
/// custom palette preservation (`preserve_palette = true`) or legacy 7-material quantization.
pub fn decode_vox_to_volume(
    bytes: &[u8],
    voxel_size: f32,
    max_dim: u32,
    preserve_palette: bool,
) -> Result<VoxelVolume, String> {
    let scene = parse_vox_bytes(bytes)?;
    let vs = if voxel_size.is_finite() && voxel_size > 0.0 {
        voxel_size.clamp(0.02, 4.0)
    } else {
        0.18
    };
    let mut min_x = i32::MAX;
    let mut min_y = i32::MAX;
    let mut min_z = i32::MAX;
    let mut max_x = i32::MIN;
    let mut max_y = i32::MIN;
    let mut max_z = i32::MIN;
    for c in &scene.cells {
        min_x = min_x.min(c.x);
        min_y = min_y.min(c.y);
        min_z = min_z.min(c.z);
        max_x = max_x.max(c.x);
        max_y = max_y.max(c.y);
        max_z = max_z.max(c.z);
    }
    let span_x = ((max_x as i64 - min_x as i64 + 1).clamp(1, i32::MAX as i64)) as u32;
    let span_y = ((max_y as i64 - min_y as i64 + 1).clamp(1, i32::MAX as i64)) as u32;
    let span_z = ((max_z as i64 - min_z as i64 + 1).clamp(1, i32::MAX as i64)) as u32;
    let cap_dim = max_dim.clamp(1, MAX_VOLUME_DIM);
    let scale_down = (span_x.max(span_y).max(span_z) as f32 / cap_dim as f32).max(1.0);
    let dx = ((span_x as f32 / scale_down).ceil() as u32).clamp(1, cap_dim);
    let dy = ((span_y as f32 / scale_down).ceil() as u32).clamp(1, cap_dim);
    let dz = ((span_z as f32 / scale_down).ceil() as u32).clamp(1, cap_dim);

    let mut vol = VoxelVolume::new_empty([dx, dy, dz], vs, AnchorPolicy::BottomLayer);
    let mut used_indices = [false; 256];

    for c in &scene.cells {
        let lx = (((c.x - min_x) as f32 / scale_down).floor() as u32).min(dx - 1);
        let ly = (((c.y - min_y) as f32 / scale_down).floor() as u32).min(dy - 1);
        let lz = (((c.z - min_z) as f32 / scale_down).floor() as u32).min(dz - 1);
        if preserve_palette {
            let slot = if c.color_index == EMPTY_MATERIAL_ID {
                1
            } else {
                c.color_index
            };
            used_indices[slot as usize] = true;
            vol.set_id(lx, ly, lz, slot);
        } else {
            let rgba = scene.palette[c.color_index as usize];
            let mat = classify_rgb_to_voxel_material([rgba[0], rgba[1], rgba[2]]);
            vol.set(lx, ly, lz, mat);
        }
    }

    if preserve_palette {
        let mut pal = VoxelPalette::default();
        for slot in 1u8..=u8::MAX {
            if !used_indices[slot as usize] {
                continue;
            }
            if let Some(ref embedded) = scene.splax_palette
                && let Some(def) = embedded.get(slot)
            {
                pal.set(slot, def.clone());
                continue;
            }
            let rgba = scene.palette[slot as usize];
            let rgb = [rgba[0], rgba[1], rgba[2]];
            let raw_mat = scene.materials.get(&slot);
            let base_kind = infer_base_kind_from_vox_slot(rgb, raw_mat);
            let mut def =
                VoxelMaterialDef::from_rgb_and_kind(format!("Vox #{slot}"), rgb, base_kind);
            if let Some(rm) = raw_mat {
                if rm.mat_type == "_glass" {
                    def.splat_density = (1.0 - rm.alpha * 0.5).clamp(0.35, 0.92);
                } else if rm.mat_type == "_metal" && rm.metal > 0.3 {
                    def.conductivity = rm.metal.clamp(0.5, 1.0);
                }
            }
            // If this slot already matches the exact built-in 1..=7 material color & kind with no
            // custom MATL overrides, keep the palette entry concise while still preserving exact RGB.
            let built_in = VoxelMaterialKind::from_u8(slot);
            if raw_mat.is_none()
                && built_in.is_solid()
                && built_in == base_kind
                && built_in.props().color == rgb
            {
                continue;
            }
            pal.set(slot, def);
        }
        vol.palette = pal;
    }

    Ok(vol)
}

/// Convert a MagicaVoxel `.vox` buffer into a destructible `DestructibleVoxelComp` with configurable
/// palette preservation and storage mode (compressed inline vs external `AssetRef`).
pub fn decode_vox_to_destructible_with_options(
    bytes: &[u8],
    opts: &VoxDestructImportOptions,
) -> Result<DestructibleVoxelComp, String> {
    let vol = decode_vox_to_volume(bytes, opts.voxel_size, opts.max_dim, opts.preserve_palette)?;
    let vs = vol.voxel_size;
    let mut comp = if let Some(ref uri) = opts.asset_uri {
        let mut c = DestructibleVoxelComp::new(
            VoxelRecipe::AssetRef {
                uri: uri.clone(),
                max_dim: opts.max_dim.clamp(1, MAX_VOLUME_DIM),
                preserve_palette: opts.preserve_palette,
            },
            vs,
        );
        c.anchor_policy = AnchorPolicy::BottomLayer;
        c.set_resolved_asset(ResolvedVoxelAsset {
            uri: uri.clone(),
            asset_hash: hash_vox_bytes(bytes),
            base_volume: vol,
        });
        c
    } else {
        let recipe = VoxelRecipe::from_volume_compressed(&vol);
        let mut c = DestructibleVoxelComp::new(recipe, vs).with_palette(vol.palette.clone());
        c.anchor_policy = AnchorPolicy::BottomLayer;
        c
    };
    comp.ensure_volume();
    Ok(comp)
}

/// Convert a MagicaVoxel `.vox` buffer directly into a destructible `DestructibleVoxelComp`,
/// preserving full 255-color palette & `MATL`/`SPXM` physical attributes using compact
/// `VoxelRecipe::SparseCompressed` encoding.
pub fn decode_vox_to_destructible(
    bytes: &[u8],
    voxel_size: f32,
) -> Result<DestructibleVoxelComp, String> {
    let opts = VoxDestructImportOptions {
        voxel_size,
        ..Default::default()
    };
    decode_vox_to_destructible_with_options(bytes, &opts)
}

/// Losslessly export a `DestructibleVoxelComp` (`VoxelVolume`) to a standard MagicaVoxel `.vox` file,
/// preserving all `1..=255` custom palette colors, standard `MATL` hints, and an optional `SPXM`
/// extension chunk so re-importing into SplaX restores custom physical properties 100% losslessly.
pub fn encode_voxel_volume_to_vox(vol: &VoxelVolume) -> Result<Vec<u8>, String> {
    let [dx, dy, dz] = vol.dims;
    if dx == 0 || dy == 0 || dz == 0 {
        return Err("Cannot export empty VoxelVolume to .vox".to_string());
    }
    if dx > 255 || dy > 255 || dz > 255 {
        return Err(format!(
            "VoxelVolume dims ({dx}, {dy}, {dz}) exceed MagicaVoxel 255³ limit"
        ));
    }

    let mut palette = default_magicavoxel_palette();
    // Seed built-in 1..=7 colors first.
    let mats = [
        VoxelMaterialKind::Stone,
        VoxelMaterialKind::Wood,
        VoxelMaterialKind::Brick,
        VoxelMaterialKind::Metal,
        VoxelMaterialKind::Ice,
        VoxelMaterialKind::Glass,
        VoxelMaterialKind::Explosive,
    ];
    for m in mats {
        let p = m.props();
        palette[m as usize] = [p.color[0], p.color[1], p.color[2], 255];
    }

    let used = vol.used_material_ids();
    let mut matl_chunks: Vec<(u8, Vec<(&'static str, String)>)> = Vec::new();
    for slot in 1u8..=u8::MAX {
        if !used[slot as usize] && vol.palette.get(slot).is_none() {
            continue;
        }
        let def = vol.palette.resolve(slot);
        let alpha = (def.splat_density.clamp(0.05, 1.0) * 255.0).round() as u8;
        palette[slot as usize] = [def.color[0], def.color[1], def.color[2], alpha];
        if def.base_kind == VoxelMaterialKind::Glass || def.splat_density < 0.90 {
            matl_chunks.push((
                slot,
                vec![
                    ("_type", "_glass".to_string()),
                    ("_alpha", format!("{:.2}", (1.0 - def.splat_density).clamp(0.1, 0.9))),
                    ("_rough", "0.10".to_string()),
                ],
            ));
        } else if def.base_kind == VoxelMaterialKind::Metal || def.conductivity >= 0.75 {
            matl_chunks.push((
                slot,
                vec![
                    ("_type", "_metal".to_string()),
                    ("_metal", format!("{:.2}", def.conductivity.clamp(0.5, 1.0))),
                    ("_rough", "0.25".to_string()),
                ],
            ));
        }
    }

    let mut vox_list: Vec<[u8; 4]> = Vec::new();
    // Convert SplaX Y-up `(x, y, z)` -> MagicaVoxel Z-up `(x, dz-1-z, y)`
    for z in 0..dz {
        for y in 0..dy {
            for x in 0..dx {
                let id = vol.get_id(x, y, z);
                if id != EMPTY_MATERIAL_ID {
                    let mv_x = x as u8;
                    let mv_y = (dz - 1 - z) as u8;
                    let mv_z = y as u8;
                    vox_list.push([mv_x, mv_y, mv_z, id]);
                }
            }
        }
    }
    if vox_list.is_empty() {
        return Err("VoxelVolume has zero solid voxels to export".to_string());
    }

    let compact_pal = vol.palette.compact_for_used_ids(&used);
    let spxm_bytes = if !compact_pal.is_empty() {
        serde_json::to_vec(&compact_pal).ok()
    } else {
        None
    };
    write_vox_single_model_with_ext(
        [dx, dz, dy],
        &vox_list,
        &palette,
        &matl_chunks,
        spxm_bytes.as_deref(),
    )
}

/// Voxelize an arbitrary `SplatGpu` cloud into a quantized 255-color MagicaVoxel `.vox` file.
pub fn encode_splats_to_vox(
    splats: &[SplatGpu],
    voxel_size_opt: Option<f32>,
) -> Result<Vec<u8>, String> {
    if splats.is_empty() {
        return Err("Cannot export 0 splats to .vox".to_string());
    }
    let (bmin, bmax) = compute_bounds(splats);
    let span = (bmax - bmin).max(Vec3::splat(1e-3));
    let max_axis = span.max_element();
    let vs = voxel_size_opt
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| (max_axis / 48.0).max(0.02))
        .max(max_axis / 125.0);

    let dx = ((span.x / vs).ceil() as u32 + 1).clamp(1, 126);
    let dy = ((span.y / vs).ceil() as u32 + 1).clamp(1, 126);
    let dz = ((span.z / vs).ceil() as u32 + 1).clamp(1, 126);

    // Quantize RGB into a 255-entry palette (uniform 6×6×6 color cube = 216 entries + 39 grayscale/exact)
    let mut palette = [[0u8; 4]; 256];
    let mut color_to_idx: HashMap<[u8; 3], u8> = HashMap::new();
    let mut next_pal: usize = 1;
    let mut voxel_cells: BTreeMap<(u8, u8, u8), u8> = BTreeMap::new();

    for s in splats {
        let p = s.position();
        if !p.is_finite() {
            continue;
        }
        let gx = (((p.x - bmin.x) / vs).floor() as i32).clamp(0, (dx - 1) as i32) as u8;
        let gy = (((p.y - bmin.y) / vs).floor() as i32).clamp(0, (dy - 1) as i32) as u8;
        let gz = (((p.z - bmin.z) / vs).floor() as i32).clamp(0, (dz - 1) as i32) as u8;
        let (rgb, _) = unpack_rgb_ramp(s.cov0_color[3]);
        // 5-bit quantization bucket for compact exact palette up to 255 entries
        let qrgb = [rgb[0] & 0xF8, rgb[1] & 0xF8, rgb[2] & 0xF8];
        let pal_idx = if let Some(&idx) = color_to_idx.get(&qrgb) {
            idx
        } else if next_pal <= 255 {
            let idx = next_pal as u8;
            palette[next_pal] = [rgb[0], rgb[1], rgb[2], 255];
            color_to_idx.insert(qrgb, idx);
            next_pal += 1;
            idx
        } else {
            // Find nearest existing palette entry
            let mut best_i = 1u8;
            let mut best_d = u32::MAX;
            for (i, c) in palette.iter().enumerate().skip(1) {
                let dr = rgb[0].abs_diff(c[0]) as u32;
                let dg = rgb[1].abs_diff(c[1]) as u32;
                let db = rgb[2].abs_diff(c[2]) as u32;
                let d = dr * dr + dg * dg + db * db;
                if d < best_d {
                    best_d = d;
                    best_i = i as u8;
                }
            }
            best_i
        };
        let mv_y = (dz - 1) as u8 - gz;
        voxel_cells.insert((gx, mv_y, gy), pal_idx);
    }

    let vox_list: Vec<[u8; 4]> = voxel_cells
        .into_iter()
        .map(|((x, y, z), ci)| [x, y, z, ci])
        .collect();
    if vox_list.is_empty() {
        return Err("Splat voxelization yielded 0 voxels".to_string());
    }
    write_vox_single_model([dx, dz, dy], &vox_list, &palette)
}

fn write_vox_single_model(
    size_xyz: [u32; 3],
    voxels: &[[u8; 4]],
    palette: &[[u8; 4]; 256],
) -> Result<Vec<u8>, String> {
    write_vox_single_model_with_ext(size_xyz, voxels, palette, &[], None)
}

fn write_vox_string(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b);
}

fn write_vox_single_model_with_ext(
    size_xyz: [u32; 3],
    voxels: &[[u8; 4]],
    palette: &[[u8; 4]; 256],
    matl_chunks: &[(u8, Vec<(&'static str, String)>)],
    spxm_bytes: Option<&[u8]>,
) -> Result<Vec<u8>, String> {
    let mut children = Vec::with_capacity(
        24 + 16 + voxels.len() * 4 + 1036 + matl_chunks.len() * 48 + spxm_bytes.map(|b| b.len() + 12).unwrap_or(0),
    );

    // SIZE chunk (12 bytes content)
    children.extend_from_slice(b"SIZE");
    children.extend_from_slice(&12u32.to_le_bytes());
    children.extend_from_slice(&0u32.to_le_bytes());
    for d in size_xyz {
        children.extend_from_slice(&d.to_le_bytes());
    }

    // XYZI chunk
    let xyzi_content_len = (4 + voxels.len() * 4) as u32;
    children.extend_from_slice(b"XYZI");
    children.extend_from_slice(&xyzi_content_len.to_le_bytes());
    children.extend_from_slice(&0u32.to_le_bytes());
    children.extend_from_slice(&(voxels.len() as u32).to_le_bytes());
    for v in voxels {
        children.extend_from_slice(v);
    }

    // RGBA chunk (1024 bytes: entries 1..=255 followed by 1 dummy entry)
    children.extend_from_slice(b"RGBA");
    children.extend_from_slice(&1024u32.to_le_bytes());
    children.extend_from_slice(&0u32.to_le_bytes());
    for i in 1..=255 {
        children.extend_from_slice(&palette[i]);
    }
    children.extend_from_slice(&[0, 0, 0, 255]);

    // Standard MagicaVoxel MATL chunks for Glass / Metal slots
    for (slot, pairs) in matl_chunks {
        let mut content = Vec::with_capacity(32);
        content.extend_from_slice(&(*slot as i32).to_le_bytes());
        content.extend_from_slice(&(pairs.len() as u32).to_le_bytes());
        for (k, v) in pairs {
            write_vox_string(&mut content, k);
            write_vox_string(&mut content, v);
        }
        children.extend_from_slice(b"MATL");
        children.extend_from_slice(&(content.len() as u32).to_le_bytes());
        children.extend_from_slice(&0u32.to_le_bytes());
        children.extend_from_slice(&content);
    }

    // Optional SplaX lossless SPXM material palette JSON chunk (safely ignored by MagicaVoxel!)
    if let Some(spxm) = spxm_bytes
        && spxm.len() <= MAX_SPXM_BYTES
    {
        children.extend_from_slice(SPXM_CHUNK_ID);
        children.extend_from_slice(&(spxm.len() as u32).to_le_bytes());
        children.extend_from_slice(&0u32.to_le_bytes());
        children.extend_from_slice(spxm);
    }

    let mut out = Vec::with_capacity(20 + children.len());
    out.extend_from_slice(VOX_MAGIC);
    out.extend_from_slice(&150u32.to_le_bytes());
    out.extend_from_slice(b"MAIN");
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(children.len() as u32).to_le_bytes());
    out.extend_from_slice(&children);
    Ok(out)
}

fn infer_base_kind_from_vox_slot(
    rgb: [u8; 3],
    raw_mat: Option<&VoxRawMaterial>,
) -> VoxelMaterialKind {
    if let Some(m) = raw_mat {
        match m.mat_type.as_str() {
            "_glass" => return VoxelMaterialKind::Glass,
            "_metal" => return VoxelMaterialKind::Metal,
            _ => {
                if m.metal >= 0.55 {
                    return VoxelMaterialKind::Metal;
                }
                if m.alpha >= 0.35 {
                    return VoxelMaterialKind::Glass;
                }
            }
        }
    }
    classify_rgb_to_voxel_material(rgb)
}

fn parse_matl(buf: &[u8]) -> Option<(u8, VoxRawMaterial)> {
    if buf.len() < 8 {
        return None;
    }
    let mat_id = i32::from_le_bytes(buf[0..4].try_into().ok()?);
    if !(1..=255).contains(&mat_id) {
        return None;
    }
    let mut cur = 4usize;
    let dict = read_vox_dict(buf, &mut cur)?;
    let mat_type = dict
        .get("_type")
        .cloned()
        .unwrap_or_else(|| "_diffuse".to_string());
    let parse_f = |k: &str| {
        dict.get(k)
            .and_then(|s| s.parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(0.0)
    };
    Some((
        mat_id as u8,
        VoxRawMaterial {
            mat_type,
            metal: parse_f("_metal"),
            rough: parse_f("_rough"),
            alpha: parse_f("_alpha"),
            emit: parse_f("_emit"),
        },
    ))
}

fn classify_rgb_to_voxel_material(rgb: [u8; 3]) -> VoxelMaterialKind {
    let candidates = [
        VoxelMaterialKind::Stone,
        VoxelMaterialKind::Wood,
        VoxelMaterialKind::Brick,
        VoxelMaterialKind::Metal,
        VoxelMaterialKind::Ice,
        VoxelMaterialKind::Glass,
        VoxelMaterialKind::Explosive,
    ];
    let mut best = VoxelMaterialKind::Stone;
    let mut best_dist = u32::MAX;
    for m in candidates {
        let c = m.props().color;
        let dr = rgb[0].abs_diff(c[0]) as u32;
        let dg = rgb[1].abs_diff(c[1]) as u32;
        let db = rgb[2].abs_diff(c[2]) as u32;
        let d = dr * dr + dg * dg + db * db;
        if d < best_dist {
            best_dist = d;
            best = m;
        }
    }
    best
}

fn read_vox_dict(buf: &[u8], cur: &mut usize) -> Option<HashMap<String, String>> {
    if *cur + 4 > buf.len() {
        return None;
    }
    let count = u32::from_le_bytes(buf[*cur..*cur + 4].try_into().ok()?) as usize;
    *cur += 4;
    if count > 256 {
        return None;
    }
    let mut map = HashMap::with_capacity(count);
    for _ in 0..count {
        let k = read_vox_string(buf, cur)?;
        let v = read_vox_string(buf, cur)?;
        map.insert(k, v);
    }
    Some(map)
}

fn read_vox_string(buf: &[u8], cur: &mut usize) -> Option<String> {
    if buf.len().saturating_sub(*cur) < 4 {
        return None;
    }
    let len = u32::from_le_bytes(buf[*cur..*cur + 4].try_into().ok()?) as usize;
    *cur += 4;
    if len > 4096 || buf.len().saturating_sub(*cur) < len {
        return None;
    }
    let s = String::from_utf8_lossy(&buf[*cur..*cur + len]).to_string();
    *cur += len;
    Some(s)
}

fn parse_ntrn(buf: &[u8]) -> Option<(i32, SceneNode)> {
    let mut cur = 0usize;
    if buf.len() < 28 {
        return None;
    }
    let nid = i32::from_le_bytes(buf[0..4].try_into().ok()?);
    cur += 4;
    let _attrs = read_vox_dict(buf, &mut cur)?;
    if cur + 16 > buf.len() {
        return None;
    }
    let child_id = i32::from_le_bytes(buf[cur..cur + 4].try_into().ok()?);
    let _reserved = i32::from_le_bytes(buf[cur + 4..cur + 8].try_into().ok()?);
    let _layer = i32::from_le_bytes(buf[cur + 8..cur + 12].try_into().ok()?);
    let num_frames = u32::from_le_bytes(buf[cur + 12..cur + 16].try_into().ok()?) as usize;
    cur += 16;
    let mut translation = IVec3::ZERO;
    let mut rotation = 0x04u8; // identity MagicaVoxel bit-packed rotation
    if num_frames > 0 {
        if let Some(frame0) = read_vox_dict(buf, &mut cur) {
            if let Some(t_str) = frame0.get("_t") {
                let nums: Vec<i32> = t_str
                    .split_whitespace()
                    .filter_map(|s| s.parse::<i32>().ok())
                    .collect();
                if nums.len() == 3 {
                    translation = IVec3::new(nums[0], nums[1], nums[2]);
                }
            }
            if let Some(r_str) = frame0.get("_r") {
                if let Ok(r) = r_str.parse::<u8>() {
                    rotation = r;
                }
            }
        }
    }
    Some((
        nid,
        SceneNode::Transform {
            child_id,
            translation,
            rotation,
        },
    ))
}

fn parse_ngrp(buf: &[u8]) -> Option<(i32, SceneNode)> {
    let mut cur = 0usize;
    if buf.len() < 12 {
        return None;
    }
    let nid = i32::from_le_bytes(buf[0..4].try_into().ok()?);
    cur += 4;
    let _attrs = read_vox_dict(buf, &mut cur)?;
    if cur + 4 > buf.len() {
        return None;
    }
    let num = u32::from_le_bytes(buf[cur..cur + 4].try_into().ok()?) as usize;
    cur += 4;
    if num > 4096 || cur + num * 4 > buf.len() {
        return None;
    }
    let mut children = Vec::with_capacity(num);
    for i in 0..num {
        let off = cur + i * 4;
        children.push(i32::from_le_bytes(buf[off..off + 4].try_into().ok()?));
    }
    Some((nid, SceneNode::Group { children }))
}

fn parse_nshp(buf: &[u8]) -> Option<(i32, SceneNode)> {
    let mut cur = 0usize;
    if buf.len() < 12 {
        return None;
    }
    let nid = i32::from_le_bytes(buf[0..4].try_into().ok()?);
    cur += 4;
    let _attrs = read_vox_dict(buf, &mut cur)?;
    if cur + 4 > buf.len() {
        return None;
    }
    let num = u32::from_le_bytes(buf[cur..cur + 4].try_into().ok()?) as usize;
    cur += 4;
    let mut model_ids = Vec::with_capacity(num.min(64));
    for _ in 0..num.min(64) {
        if cur + 4 > buf.len() {
            break;
        }
        let mid = u32::from_le_bytes(buf[cur..cur + 4].try_into().ok()?) as usize;
        cur += 4;
        let _ = read_vox_dict(buf, &mut cur);
        model_ids.push(mid);
    }
    Some((nid, SceneNode::Shape { model_ids }))
}

fn decode_vox_rotation(r: u8) -> [[i32; 3]; 3] {
    let i0 = (r & 0x3) as usize;
    let i1 = ((r >> 2) & 0x3) as usize;
    if i0 >= 3 || i1 >= 3 || i0 == i1 {
        return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    }
    let i2 = 3 - i0 - i1;
    let s0 = if (r & (1 << 4)) != 0 { -1 } else { 1 };
    let s1 = if (r & (1 << 5)) != 0 { -1 } else { 1 };
    let s2 = if (r & (1 << 6)) != 0 { -1 } else { 1 };
    let mut m = [[0i32; 3]; 3];
    m[0][i0] = s0;
    m[1][i1] = s1;
    m[2][i2] = s2;
    m
}

fn mul_mat3_i32(a: [[i32; 3]; 3], b: [[i32; 3]; 3]) -> [[i32; 3]; 3] {
    let mut out = [[0i32; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

fn traverse_vox_scene(
    nodes: &HashMap<i32, SceneNode>,
    nid: i32,
    pos: IVec3,
    rot: [[i32; 3]; 3],
    visits: &mut u32,
    out: &mut Vec<(usize, IVec3, [[i32; 3]; 3])>,
) {
    if *visits > 2048 {
        return;
    }
    *visits += 1;
    let Some(node) = nodes.get(&nid) else {
        return;
    };
    match node {
        SceneNode::Transform {
            child_id,
            translation,
            rotation,
        } => {
            let tx = (rot[0][0] as i64 * translation.x as i64
                + rot[0][1] as i64 * translation.y as i64
                + rot[0][2] as i64 * translation.z as i64)
                .clamp(-1_000_000, 1_000_000) as i32;
            let ty = (rot[1][0] as i64 * translation.x as i64
                + rot[1][1] as i64 * translation.y as i64
                + rot[1][2] as i64 * translation.z as i64)
                .clamp(-1_000_000, 1_000_000) as i32;
            let tz = (rot[2][0] as i64 * translation.x as i64
                + rot[2][1] as i64 * translation.y as i64
                + rot[2][2] as i64 * translation.z as i64)
                .clamp(-1_000_000, 1_000_000) as i32;
            let next_pos = IVec3::new(
                (pos.x as i64 + tx as i64).clamp(-1_000_000, 1_000_000) as i32,
                (pos.y as i64 + ty as i64).clamp(-1_000_000, 1_000_000) as i32,
                (pos.z as i64 + tz as i64).clamp(-1_000_000, 1_000_000) as i32,
            );
            let r_local = decode_vox_rotation(*rotation);
            traverse_vox_scene(
                nodes,
                *child_id,
                next_pos,
                mul_mat3_i32(rot, r_local),
                visits,
                out,
            );
        }
        SceneNode::Group { children } => {
            for &ch in children {
                traverse_vox_scene(nodes, ch, pos, rot, visits, out);
            }
        }
        SceneNode::Shape { model_ids } => {
            for &mid in model_ids {
                out.push((mid, pos, rot));
            }
        }
    }
}

/// Official MagicaVoxel default 256-color palette (used when a `.vox` omits the optional `RGBA` chunk).
pub fn default_magicavoxel_palette() -> [[u8; 4]; 256] {
    let mut pal = [[200u8, 200, 200, 255]; 256];
    pal[0] = [0, 0, 0, 0];
    // 6×6×6 RGB cube (indices 1..=216) + 39 grayscale/accent ramp entries (217..=255)
    let steps: [u8; 6] = [255, 204, 153, 102, 51, 0];
    let mut idx = 1usize;
    for &r in &steps {
        for &g in &steps {
            for &b in &steps {
                if idx < 217 {
                    pal[idx] = [r, g, b, 255];
                    idx += 1;
                }
            }
        }
    }
    for i in 0..39 {
        let g = (255u32.saturating_sub((i as u32) * 6)) as u8;
        pal[217 + i] = [g, g, g, 255];
    }
    pal
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::asset_server::AssetServer;

    #[test]
    fn vox_255_palette_matl_and_spxm_lossless_roundtrip() {
        let mut pal = VoxelPalette::default();
        let mut plasma =
            VoxelMaterialDef::from_rgb_and_kind("PlasmaGlass", [40, 240, 255], VoxelMaterialKind::Glass);
        plasma.hardness = 1.25;
        plasma.splat_density = 0.72;
        plasma.inner_color = [180, 255, 255];
        pal.set(42, plasma);

        let mut c4 =
            VoxelMaterialDef::from_rgb_and_kind("MicroC4", [250, 195, 25], VoxelMaterialKind::Explosive);
        c4.hardness = 0.35;
        c4.explosive_radius = 3.8;
        c4.explosive_power = 12.0;
        c4.flammability = 0.95;
        pal.set(200, c4);

        let mut vol = VoxelVolume::new_empty([6, 6, 6], 0.2, AnchorPolicy::BottomLayer);
        vol.palette = pal;
        vol.set_id(1, 0, 1, 42);
        vol.set_id(2, 1, 2, 200);
        vol.set_id(3, 2, 3, VoxelMaterialKind::Metal as u8);

        let vox_bytes = encode_voxel_volume_to_vox(&vol).expect("export .vox must succeed");
        let parsed = parse_vox_bytes(&vox_bytes).expect("parse exported .vox must succeed");
        assert!(parsed.materials.get(&42).map(|m| m.mat_type.as_str()) == Some("_glass"));
        assert!(parsed.splax_palette.is_some(), "SPXM chunk must be parsed back");

        let mut restored = decode_vox_to_destructible(&vox_bytes, 0.2).expect("re-import .vox");
        assert!(matches!(restored.recipe, VoxelRecipe::SparseCompressed { .. }));
        let rvol = restored.ensure_volume();
        assert_eq!(rvol.solid_count(), 3);
        let r_plasma = rvol.material_def(42);
        assert_eq!(r_plasma.name, "PlasmaGlass");
        assert_eq!(r_plasma.color, [40, 240, 255]);
        assert_eq!(r_plasma.inner_color, [180, 255, 255]);
        assert!((r_plasma.hardness - 1.25).abs() < 1e-5);
        let r_c4 = rvol.material_def(200);
        assert_eq!(r_c4.name, "MicroC4");
        assert!((r_c4.explosive_radius - 3.8).abs() < 1e-5);
        assert!((r_c4.explosive_power - 12.0).abs() < 1e-5);
    }

    #[test]
    fn asset_ref_hydration_and_entity_palette_override() {
        let dir = std::env::temp_dir().join("splax_vox_asset_ref_hydration_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let mut base = VoxelVolume::new_empty([4, 4, 4], 0.2, AnchorPolicy::BottomLayer);
        base.palette.set(
            50,
            VoxelMaterialDef::from_rgb_and_kind("RoofTile", [180, 60, 50], VoxelMaterialKind::Brick),
        );
        for x in 0..4 {
            base.set_id(x, 0, 1, 50);
        }
        let vox_path = dir.join("house.vox");
        std::fs::write(&vox_path, encode_voxel_volume_to_vox(&base).unwrap()).unwrap();

        let mut server = AssetServer::new();
        server.set_base_dir(Some(dir.clone()));
        assert_eq!(server.path_to_project_uri(&vox_path), "res://house.vox");

        // Create an unhydrated AssetRef component with an entity-level palette override on slot 50!
        let mut comp = DestructibleVoxelComp::new(
            VoxelRecipe::AssetRef {
                uri: "res://house.vox".to_string(),
                max_dim: 128,
                preserve_palette: true,
            },
            0.2,
        );
        let mut override_def = VoxelMaterialDef::from_rgb_and_kind(
            "EmeraldRoof",
            [25, 210, 120],
            VoxelMaterialKind::Glass,
        );
        override_def.hardness = 0.5;
        comp.palette.set(50, override_def);

        assert!(comp.needs_asset_hydration().is_some());
        let hydrated = server.hydrate_destructible_comp(&mut comp).unwrap();
        assert!(hydrated);
        assert!(comp.needs_asset_hydration().is_none());

        let vol = comp.ensure_volume();
        assert_eq!(vol.solid_count(), 4);
        let eff = vol.material_def(50);
        assert_eq!(eff.name, "EmeraldRoof");
        assert_eq!(eff.color, [25, 210, 120]);
        assert_eq!(eff.base_kind, VoxelMaterialKind::Glass);

        // Update the underlying .vox file on disk (add 2 more voxels) -> re-hydration refreshes automatically!
        base.set_id(0, 1, 1, 50);
        base.set_id(1, 1, 1, 50);
        std::fs::write(&vox_path, encode_voxel_volume_to_vox(&base).unwrap()).unwrap();
        let reloaded = server.hydrate_destructible_comp(&mut comp).unwrap();
        assert!(reloaded);
        assert_eq!(comp.ensure_volume().solid_count(), 6);
        // Entity override MUST remain intact after external asset reload!
        assert_eq!(comp.ensure_volume().material_def(50).color, [25, 210, 120]);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
