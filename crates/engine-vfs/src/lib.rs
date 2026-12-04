pub mod manifest;
pub mod pak;
pub mod sha256;
pub mod vfs;

pub use manifest::{
    AudioCueRoute, ENGINE_VERSION_STR, GameplayConventions, InputActionMap,
    PROJECT_MANIFEST_FILENAME, PROJECT_MANIFEST_SCHEMA_VERSION, ProjectAudioConfig,
    ProjectDebugConfig, ProjectManifest, ProjectPaths, ProjectScriptConfig, ProjectVfxConfig,
    RtpcBindingDef, ShippingConfig, WindowConfig,
};
pub use pak::{
    CLAWPAK_MAGIC, ClawPakArchive, ClawPakEntry, ClawPakIndex, ClawPakReport, normalize_rel_path,
    pack_directory_to_clawpak,
};
pub use sha256::{sha256_bytes, sha256_hex};
pub use vfs::{ClawPakVfs, DirVfs, ProjectContext, Vfs, find_ancestor_project_root};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_standard_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn dir_vfs_clawpak_roundtrip_integrity_and_sandbox() {
        let tmp = std::env::temp_dir().join(format!("codeclaw_vfs_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let proj = tmp.join("my_game");
        std::fs::create_dir_all(proj.join("scenes")).unwrap();
        std::fs::create_dir_all(proj.join("scripts")).unwrap();

        let mut manifest = ProjectManifest::default();
        manifest.name = "MyPixelAdventure".to_string();
        manifest.window.title = "My Pixel Adventure".to_string();
        manifest
            .save_ron(&proj.join(PROJECT_MANIFEST_FILENAME))
            .unwrap();
        std::fs::write(proj.join("scenes/main.ron"), "/* test scene */").unwrap();
        std::fs::write(
            proj.join("scripts/hero.luau"),
            "return { on_ready = function(ctx, self) end }",
        )
        .unwrap();

        // 1. DirVfs discovery + portable res:// relativization + traversal guard
        let ctx = ProjectContext::discover(Some(&proj.join("scenes/main.ron"))).unwrap();
        assert_eq!(ctx.manifest.name, "MyPixelAdventure");
        assert!(!ctx.vfs.is_shipping());
        assert_eq!(
            ctx.to_portable_uri(&proj.join("scripts/hero.luau")),
            "res://scripts/hero.luau"
        );
        assert!(ctx.vfs.exists_res("res://scenes/main.ron"));
        assert!(ctx.vfs.read_res_bytes("res://../escape.txt").is_err());
        assert!(ctx.vfs.read_res_bytes("C:/Windows/System32/drivers/etc/hosts").is_err());

        // 2. Pack into .clawpak and verify ClawPakVfs shipping read + SHA-256 tamper detection
        let pak_path = tmp.join("game.clawpak");
        let rep = pack_directory_to_clawpak(&proj, &pak_path).unwrap();
        assert_eq!(rep.file_count, 3);
        let pak_ctx = ProjectContext::open_pak(&pak_path).unwrap();
        assert!(pak_ctx.vfs.is_shipping());
        assert_eq!(pak_ctx.manifest.name, "MyPixelAdventure");
        assert!(
            pak_ctx
                .vfs
                .read_res_string("res://scripts/hero.luau")
                .unwrap()
                .contains("on_ready")
        );

        // Tamper one byte inside the payload -> SHA-256 check must reject!
        let mut raw_pak = std::fs::read(&pak_path).unwrap();
        raw_pak[26] ^= 0xFF;
        let tampered_pak = tmp.join("tampered.clawpak");
        std::fs::write(&tampered_pak, &raw_pak).unwrap();
        let bad_arch = ClawPakArchive::open_file(&tampered_pak).unwrap();
        assert!(
            bad_arch.read_bytes("claw.project.ron").is_err()
                || bad_arch.read_bytes("scenes/main.ron").is_err()
                || bad_arch.read_bytes("scripts/hero.luau").is_err(),
            "SHA-256 verification must detect payload corruption"
        );

        // 3. Sandboxed user:// write/read/list/delete
        pak_ctx
            .vfs
            .write_user_bytes("user://saves/slot1.json", br#"{"hp":99}"#)
            .unwrap();
        assert!(pak_ctx.vfs.exists_user("user://saves/slot1.json"));
        assert_eq!(
            pak_ctx.vfs.read_user_bytes("user://saves/slot1.json").unwrap(),
            br#"{"hp":99}"#
        );
        assert!(pak_ctx.vfs.write_user_bytes("user://../evil.txt", b"x").is_err());
        assert!(pak_ctx.vfs.delete_user("user://saves/slot1.json").unwrap());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
