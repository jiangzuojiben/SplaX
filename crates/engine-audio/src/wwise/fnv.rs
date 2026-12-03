/// Audiokinetic Wwise 32-bit FNV-1 hash (`AK::SoundEngine::GetIDFromString`).
///
/// Specification (Audiokinetic SDK `AkFNVHash.h`):
/// - ASCII uppercase characters `A..=Z` are converted to lowercase `a..=z`.
/// - Offset basis: `2166136261` (`0x811C9DC5`).
/// - Prime: `16777619` (`0x01000193`).
/// - FNV-1 order: **multiply first, then XOR** (`hash = (hash * prime) ^ byte`).
pub fn wwise_fnv1_hash(name: &str) -> u32 {
    const OFFSET_BASIS: u32 = 2_166_136_261;
    const PRIME: u32 = 16_777_619;

    if name.is_empty() {
        return 0;
    }
    let mut hash = OFFSET_BASIS;
    for b in name.bytes() {
        let lower = b.to_ascii_lowercase();
        hash = hash.wrapping_mul(PRIME);
        hash ^= lower as u32;
    }
    hash
}
