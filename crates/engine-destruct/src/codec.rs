use crate::palette::VoxelPalette;
use crate::voxel::{
    AnchorPolicy, BRICK_SIZE, MAX_VOLUME_DIM, SparseVoxelBrick, VoxelVolume, sanitize_dims,
    sanitize_voxel_size,
};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as B64;

const SPXV_MAGIC: &[u8; 4] = b"SPXV";
const SPXV_VERSION: u8 = 1;
const HEADER_LEN: usize = 24;
const BRICK_RECORD_LEN: usize = 4 + SparseVoxelBrick::LEN; // (bx, by, bz, flags) + 512 bytes
const MAX_BRICK_AXIS: u32 = MAX_VOLUME_DIM / BRICK_SIZE; // 16
const MAX_SPXV_BRICKS: usize = (MAX_BRICK_AXIS * MAX_BRICK_AXIS * MAX_BRICK_AXIS) as usize; // 4096
const MAX_DECOMPRESSED_BYTES: usize = HEADER_LEN + MAX_SPXV_BRICKS * BRICK_RECORD_LEN;
const MAX_B64_INPUT_BYTES: usize = (MAX_DECOMPRESSED_BYTES * 2) + 1024;

/// Encode a `VoxelVolume`'s non-empty sparse `8×8×8` bricks into a compact LZ4+Base64 string.
///
/// Only non-empty bricks are serialized (material slot IDs `0..=255`; transient damage bits are
/// intentionally omitted and re-derived from `sparse_overrides`).
pub fn encode_sparse_bricks_b64(vol: &VoxelVolume) -> String {
    let active_bricks: Vec<(&(u8, u8, u8), &SparseVoxelBrick)> = vol
        .bricks
        .iter()
        .filter(|(_, b)| b.solid_count > 0 && b.data.len() >= SparseVoxelBrick::LEN)
        .collect();

    let mut raw = Vec::with_capacity(HEADER_LEN + active_bricks.len() * BRICK_RECORD_LEN);
    raw.extend_from_slice(SPXV_MAGIC);
    raw.push(SPXV_VERSION);
    raw.extend_from_slice(&[0u8; 3]);
    raw.extend_from_slice(&vol.dims[0].to_le_bytes());
    raw.extend_from_slice(&vol.dims[1].to_le_bytes());
    raw.extend_from_slice(&vol.dims[2].to_le_bytes());
    raw.extend_from_slice(&(active_bricks.len() as u32).to_le_bytes());

    for (&(bx, by, bz), brick) in active_bricks {
        raw.push(bx);
        raw.push(by);
        raw.push(bz);
        raw.push(0u8); // reserved flags
        raw.extend_from_slice(&brick.data[..SparseVoxelBrick::LEN]);
    }

    let compressed = lz4_flex::compress_prepend_size(&raw);
    B64.encode(compressed)
}

/// Decode a `SparseCompressed` LZ4+Base64 payload into a sanitized `VoxelVolume`.
pub fn decode_sparse_bricks_b64(
    payload_b64: &str,
    expected_dims: [u32; 3],
    voxel_size: f32,
    anchor_policy: AnchorPolicy,
    palette: VoxelPalette,
) -> Result<VoxelVolume, String> {
    let trimmed = payload_b64.trim();
    if trimmed.len() > MAX_B64_INPUT_BYTES {
        return Err(format!(
            "SparseCompressed payload exceeds safety cap ({} > {} bytes)",
            trimmed.len(),
            MAX_B64_INPUT_BYTES
        ));
    }

    let dims_fallback = sanitize_dims(expected_dims);
    let vs = sanitize_voxel_size(voxel_size);
    if trimmed.is_empty() {
        let mut vol = VoxelVolume::new_empty(dims_fallback, vs, anchor_policy);
        vol.palette = palette;
        return Ok(vol);
    }

    let compressed = B64
        .decode(trimmed)
        .map_err(|e| format!("Invalid Base64 in SparseCompressed voxel payload: {e}"))?;
    if compressed.len() < 4 {
        return Err("SparseCompressed LZ4 stream too short".to_string());
    }

    // Validate prepended uncompressed size BEFORE allocating to guard against decompression bombs.
    let declared_len = u32::from_le_bytes(compressed[0..4].try_into().unwrap()) as usize;
    if declared_len < HEADER_LEN || declared_len > MAX_DECOMPRESSED_BYTES {
        return Err(format!(
            "SparseCompressed uncompressed size {declared_len} outside valid bounds [{HEADER_LEN}..={MAX_DECOMPRESSED_BYTES}]"
        ));
    }

    let raw = lz4_flex::decompress_size_prepended(&compressed)
        .map_err(|e| format!("Failed to decompress SparseCompressed voxel payload: {e}"))?;
    if raw.len() < HEADER_LEN || &raw[0..4] != SPXV_MAGIC {
        return Err("Invalid SPXV magic header in SparseCompressed payload".to_string());
    }
    let version = raw[4];
    if version != SPXV_VERSION {
        return Err(format!(
            "Unsupported SPXV version {version} (expected {SPXV_VERSION})"
        ));
    }

    let dx = u32::from_le_bytes(raw[8..12].try_into().unwrap());
    let dy = u32::from_le_bytes(raw[12..16].try_into().unwrap());
    let dz = u32::from_le_bytes(raw[16..20].try_into().unwrap());
    let brick_count = u32::from_le_bytes(raw[20..24].try_into().unwrap()) as usize;
    if brick_count > MAX_SPXV_BRICKS {
        return Err(format!(
            "SPXV brick_count {brick_count} exceeds maximum {MAX_SPXV_BRICKS}"
        ));
    }
    let expected_raw_len = HEADER_LEN + brick_count * BRICK_RECORD_LEN;
    if raw.len() < expected_raw_len {
        return Err(format!(
            "SPXV payload truncated: got {} bytes, expected at least {}",
            raw.len(),
            expected_raw_len
        ));
    }

    let dims = sanitize_dims([
        if dx > 0 { dx } else { dims_fallback[0] },
        if dy > 0 { dy } else { dims_fallback[1] },
        if dz > 0 { dz } else { dims_fallback[2] },
    ]);
    let mut vol = VoxelVolume::new_empty(dims, vs, anchor_policy);
    vol.palette = palette;

    let [max_bx, max_by, max_bz] = vol.brick_counts();
    let mut off = HEADER_LEN;
    for _ in 0..brick_count {
        let bx = raw[off];
        let by = raw[off + 1];
        let bz = raw[off + 2];
        let _flags = raw[off + 3];
        let cells = &raw[off + 4..off + BRICK_RECORD_LEN];
        off += BRICK_RECORD_LEN;

        if (bx as u32) >= max_bx || (by as u32) >= max_by || (bz as u32) >= max_bz {
            continue;
        }

        let ox = (bx as u32) * BRICK_SIZE;
        let oy = (by as u32) * BRICK_SIZE;
        let oz = (bz as u32) * BRICK_SIZE;

        let mut brick = SparseVoxelBrick::new_empty();
        let mut solid_count = 0u16;
        for lz in 0..BRICK_SIZE {
            let z = oz + lz;
            if z >= dims[2] {
                continue;
            }
            for ly in 0..BRICK_SIZE {
                let y = oy + ly;
                if y >= dims[1] {
                    continue;
                }
                let row_base = ((ly as usize) << 3) + ((lz as usize) << 6);
                for lx in 0..BRICK_SIZE {
                    let x = ox + lx;
                    if x >= dims[0] {
                        continue;
                    }
                    let id = cells[row_base + lx as usize];
                    if id != 0 {
                        brick.data[row_base + lx as usize] = id;
                        solid_count += 1;
                    }
                }
            }
        }
        if solid_count > 0 {
            brick.solid_count = solid_count;
            vol.bricks.insert((bx, by, bz), brick);
        }
    }

    Ok(vol)
}
