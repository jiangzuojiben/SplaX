pub mod export;
pub mod manifest;
pub mod pak;
pub mod sha256;
pub mod vfs;

pub use export::{
    BilibiliH5Preset, BilibiliMiniGamePreset, CanvasMode, ChunkStrategy, CommonExportConfig,
    CompressionProfile, DesktopPreset, EXPORT_PRESETS_FILENAME, EXPORT_PRESETS_SCHEMA_VERSION,
    ExportPreset, ExportPresetsFile, MobilePreset, PackMode, ScreenOrientation, ShippingOverrides,
    TouchControlMode, WebPreset, XhsMiniToolPreset, glob_matches,
};
pub use manifest::{
    AudioCueRoute, ENGINE_VERSION_STR, GameplayConventions, InputActionMap,
    PROJECT_MANIFEST_FILENAME, PROJECT_MANIFEST_SCHEMA_VERSION, ProjectAudioConfig,
    ProjectDebugConfig, ProjectManifest, ProjectPaths, ProjectScriptConfig, ProjectVfxConfig,
    RtpcBindingDef, ShippingConfig, WindowConfig,
};
pub use pak::{
    CHUNKS_MANIFEST_FILENAME, ChunkManifest, ChunkManifestEntry, SPLAXPAK_MAGIC,
    SPLAXPAK_MAGIC_V2, SPLAXPAK_TRAILER_MAGIC, SplaxPakArchive, SplaxPakCookOptions,
    SplaxPakEntry, SplaxPakIndex, SplaxPakMetadata, SplaxPakReport,
    embed_splaxpak_into_executable, is_precompressed_extension, normalize_rel_path,
    pack_directory_to_splaxpak, pack_directory_with_options,
};
pub use sha256::{sha256_bytes, sha256_hex};
pub use vfs::{
    SplaxPakVfs, DirVfs, FsUserStorage, MemoryUserStorage, ProjectContext, UserStorage, Vfs,
    find_ancestor_project_root,
};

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
    fn dir_vfs_splaxpak_roundtrip_integrity_and_sandbox() {
        let tmp = std::env::temp_dir().join(format!("splax_vfs_test_{}", std::process::id()));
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

        // 2. Pack into .splaxpak and verify SplaxPakVfs shipping read + SHA-256 tamper detection
        let pak_path = tmp.join("game.splaxpak");
        let rep = pack_directory_to_splaxpak(&proj, &pak_path).unwrap();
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
        let tampered_pak = tmp.join("tampered.splaxpak");
        std::fs::write(&tampered_pak, &raw_pak).unwrap();
        let bad_arch = SplaxPakArchive::open_file(&tampered_pak).unwrap();
        assert!(
            bad_arch.read_bytes("splax.project.ron").is_err()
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

        // 4. Upward project root discovery from a nested file path (including non-existent child)
        let detected = find_ancestor_project_root(&proj.join("scenes/main.ron")).unwrap();
        assert_eq!(
            std::fs::canonicalize(&detected).unwrap(),
            std::fs::canonicalize(&proj).unwrap()
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn splaxpak_v2_cooking_globs_shipping_overrides_memory_storage_and_exe_trailer() {
        let tmp = std::env::temp_dir().join(format!("splax_pakv2_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let proj = tmp.join("cooked_game");
        std::fs::create_dir_all(proj.join("scenes")).unwrap();
        std::fs::create_dir_all(proj.join("tests")).unwrap();
        std::fs::create_dir_all(proj.join("art")).unwrap();

        let mut manifest = ProjectManifest::default();
        manifest.name = "CookedDemo".to_string();
        manifest.shipping.ipc_enabled = true;
        manifest.debug.allow_cheats_in_shipping = true;
        manifest
            .save_ron(&proj.join(PROJECT_MANIFEST_FILENAME))
            .unwrap();
        std::fs::write(
            proj.join("scenes/main.ron"),
            "// header comment\n/* block */\n(name: \"Main\", url: \"https://example.com\")\n",
        )
        .unwrap();
        std::fs::write(proj.join("tests/scratch.txt"), "excluded test").unwrap();
        std::fs::write(proj.join("art/hero.psd"), "raw photoshop file").unwrap();

        let presets = ExportPresetsFile::default();
        let opts = SplaxPakCookOptions {
            include_globs: Vec::new(),
            exclude_globs: presets.common.exclude_globs.clone(),
            shipping_overrides: Some(ShippingOverrides {
                ipc_enabled: false,
                allow_cheats: false,
                hot_reload: false,
                log_to_file: Some(false),
            }),
            strip_ron_comments: true,
            target_label: Some("web".into()),
            app_version: Some("1.2.3".into()),
            format_version: 2,
            ..Default::default()
        };
        let pak_path = tmp.join("cooked.splaxpak");
        let rep = pack_directory_with_options(&proj, &pak_path, &opts).unwrap();
        assert_eq!(rep.format_version, 2);
        assert_eq!(rep.file_count, 2);
        assert_eq!(rep.excluded_count, 2);
        assert!(rep.size_by_extension.contains_key(".ron"));
        assert!(!rep.pak_sha256.is_empty());

        // Boot strictly from memory bytes + MemoryUserStorage (WebAssembly / Mobile pattern)
        let pak_bytes = std::fs::read(&pak_path).unwrap();
        let mem_storage = std::sync::Arc::new(MemoryUserStorage::new());
        let ctx = ProjectContext::from_pak_bytes(pak_bytes, mem_storage).unwrap();
        assert!(ctx.vfs.is_shipping());
        assert!(!ctx.manifest.shipping.ipc_enabled);
        assert!(!ctx.manifest.debug.allow_cheats_in_shipping);
        assert!(!ctx.manifest.debug.log_to_file);
        assert!(!ctx.vfs.exists_res("res://tests/scratch.txt"));
        assert!(!ctx.vfs.exists_res("res://art/hero.psd"));
        let cooked_scene = ctx.vfs.read_res_string("res://scenes/main.ron").unwrap();
        assert!(!cooked_scene.contains("header comment"));
        assert!(cooked_scene.contains("https://example.com"));

        // Verify MemoryUserStorage roundtrip
        ctx.vfs.write_user_bytes("user://slot0.bin", b"SAVE42").unwrap();
        assert_eq!(ctx.vfs.read_user_bytes("user://slot0.bin").unwrap(), b"SAVE42");
        assert_eq!(ctx.vfs.list_user("user://"), vec!["slot0.bin".to_string()]);

        // Verify single-file executable trailer embedding (`SPLXTRL1`)
        let fake_exe = tmp.join("template.exe");
        let bundled_exe = tmp.join("CookedDemo.exe");
        std::fs::write(&fake_exe, b"MZ_FAKE_PE_HEADER_0123456789ABCDEF").unwrap();
        embed_splaxpak_into_executable(&fake_exe, &pak_path, &bundled_exe).unwrap();
        let arch = SplaxPakArchive::open_from_exe_trailer(&bundled_exe)
            .unwrap()
            .expect("embedded trailer must be detected");
        assert_eq!(arch.format_version(), 2);
        assert_eq!(arch.metadata().target.as_deref(), Some("web"));
        assert!(arch.exists("scenes/main.ron"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn find_bundled_pak_supports_sibling_and_macos_app_resources() {
        let tmp = std::env::temp_dir().join(format!(
            "splax_vfs_bundle_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);

        // 1. Windows / Linux sibling layout: <dir>/game.splaxpak
        let flat_dir = tmp.join("flat");
        std::fs::create_dir_all(&flat_dir).unwrap();
        let flat_exe = flat_dir.join("MyGame");
        let flat_pak = flat_dir.join("game.splaxpak");
        std::fs::write(&flat_exe, b"bin").unwrap();
        std::fs::write(&flat_pak, b"pak").unwrap();
        assert_eq!(
            ProjectContext::find_bundled_pak_near_exe(&flat_exe).as_deref(),
            Some(flat_pak.as_path())
        );

        // 2. macOS .app layout: MyGame.app/Contents/MacOS/MyGame -> ../Resources/game.splaxpak
        let macos_dir = tmp.join("MyGame.app/Contents/MacOS");
        let res_dir = tmp.join("MyGame.app/Contents/Resources");
        std::fs::create_dir_all(&macos_dir).unwrap();
        std::fs::create_dir_all(&res_dir).unwrap();
        let macos_exe = macos_dir.join("MyGame");
        let macos_pak = res_dir.join("game.splaxpak");
        std::fs::write(&macos_exe, b"macho").unwrap();
        std::fs::write(&macos_pak, b"pak").unwrap();
        assert_eq!(
            ProjectContext::find_bundled_pak_near_exe(&macos_exe).as_deref(),
            Some(macos_pak.as_path())
        );

        // 3. Persistent user_data_dir ends with SplaXGames/<sanitized_slug>
        let user_dir = ProjectContext::default_user_data_dir("My Space Game!");
        assert!(user_dir.ends_with(std::path::Path::new("SplaXGames").join("My_Space_Game_")));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn splaxpak_dedup_precompressed_bypass_incremental_cache_and_multipak_chunk_mount() {
        let tmp = std::env::temp_dir().join(format!(
            "splax_vfs_l3_pack_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        let proj = tmp.join("proj");
        std::fs::create_dir_all(proj.join("scenes")).unwrap();
        std::fs::create_dir_all(proj.join("assets")).unwrap();

        ProjectManifest::default()
            .save_ron(&proj.join(PROJECT_MANIFEST_FILENAME))
            .unwrap();
        let dup_body = "SplaX_Repeated_Payload_Block_0123456789\n".repeat(400);
        std::fs::write(proj.join("scenes/a.ron"), &dup_body).unwrap();
        std::fs::write(proj.join("scenes/b.ron"), &dup_body).unwrap();
        std::fs::write(proj.join("assets/icon.png"), vec![0x89u8; 256]).unwrap();

        let cache_dir = tmp.join("cook_cache");
        let base_pak = tmp.join("out/game.splaxpak");
        let opts = SplaxPakCookOptions {
            explicit_files: Some(vec![
                PROJECT_MANIFEST_FILENAME.into(),
                "scenes/a.ron".into(),
                "scenes/b.ron".into(),
                "assets/icon.png".into(),
            ]),
            deduplicate_blobs: true,
            compression_level: 6,
            cache_dir: Some(cache_dir.clone()),
            ..Default::default()
        };
        let rep1 = pack_directory_with_options(&proj, &base_pak, &opts).unwrap();
        assert_eq!(rep1.file_count, 4);
        assert_eq!(rep1.dedup_count, 1);
        assert!(rep1.dedup_saved_bytes > 0);
        assert_eq!(rep1.precompressed_bypassed, 1);
        assert_eq!(rep1.cache_hits, 0);
        assert!(rep1.cache_misses >= 2);

        let rep2 = pack_directory_with_options(&proj, &base_pak, &opts).unwrap();
        assert_eq!(rep2.pak_sha256, rep1.pak_sha256);
        assert!(rep2.cache_hits >= 2);
        assert_eq!(rep2.cache_misses, 0);

        let chunk_dir = tmp.join("out/chunks");
        std::fs::create_dir_all(&chunk_dir).unwrap();
        let chunk_pak = chunk_dir.join("chunk_level2.splaxpak");
        let mut chunk_opts = SplaxPakCookOptions::default();
        chunk_opts.explicit_files = Some(vec!["scenes/level2.ron".into(), "scenes/b.ron".into()]);
        chunk_opts
            .cooked_overrides
            .insert("scenes/level2.ron".into(), b"LEVEL2_DATA".to_vec());
        chunk_opts
            .cooked_overrides
            .insert("scenes/b.ron".into(), b"PATCHED_B".to_vec());
        let crep = pack_directory_with_options(&proj, &chunk_pak, &chunk_opts).unwrap();

        let cm = ChunkManifest {
            schema_version: 1,
            base_file: "game.splaxpak".into(),
            base_sha256: rep1.pak_sha256.clone(),
            base_bytes: rep1.packed_bytes,
            chunks: vec![ChunkManifestEntry {
                name: "level2".into(),
                entry_scene: "res://scenes/level2.ron".into(),
                file: "chunks/chunk_level2.splaxpak".into(),
                sha256: crep.pak_sha256,
                packed_bytes: crep.packed_bytes,
                file_count: crep.file_count,
                preload: true,
                files: vec!["scenes/level2.ron".into(), "scenes/b.ron".into()],
            }],
        };
        std::fs::write(
            tmp.join("out").join(CHUNKS_MANIFEST_FILENAME),
            serde_json::to_string_pretty(&cm).unwrap(),
        )
        .unwrap();

        let vfs = SplaxPakVfs::open(&base_pak, tmp.join("user")).unwrap();
        assert_eq!(vfs.mounted_pak_count(), 2);
        assert_eq!(vfs.read_res_string("res://scenes/a.ron").unwrap(), dup_body);
        assert_eq!(vfs.read_res_string("res://scenes/b.ron").unwrap(), "PATCHED_B");
        assert_eq!(
            vfs.read_res_string("res://scenes/level2.ron").unwrap(),
            "LEVEL2_DATA"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
