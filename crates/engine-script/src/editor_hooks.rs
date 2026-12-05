//! Generic, decoupled Luau Editor Script Host (`scripts/editor/*.luau`).
//!
//! Allows project-level Luau scripts to react to Studio editor lifecycle events
//! (such as `on_scene_loaded`) and declare related-asset navigation buttons
//! (`related_assets`) without hardcoding project folder conventions inside the engine.

use engine_vfs::Vfs;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RelatedAssetAction {
    View,
    LoadScene,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelatedAssetLink {
    pub label: String,
    pub path: String,
    pub action: RelatedAssetAction,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EditorScriptAction {
    OpenAsset {
        rel_path: String,
        focus: bool,
    },
    ReplaceViewerAsset {
        old_rel: String,
        new_rel: String,
        focus: bool,
    },
    LoadScene {
        uri: String,
    },
    Log {
        source: String,
        message: String,
    },
}

#[derive(Clone, Debug, Default)]
pub struct EditorViewerSnapshot {
    pub current_scene_uri: String,
    pub open_viewer_assets: Vec<String>,
    pub active_viewer_asset: Option<String>,
    pub is_viewer_open: bool,
}

#[cfg(feature = "mlua-native")]
mod native_impl {
    use super::*;
    use mlua::{Error as LuaError, Function, Lua, RegistryKey, StdLib, Table, Value, VmState};
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const EDITOR_LUA_MEM_LIMIT_BYTES: usize = 16 * 1024 * 1024;
    const EDITOR_LUA_INTERRUPT_BUDGET: usize = 200_000;
    const EDITOR_SCRIPTS_DIR: &str = "scripts/editor";

    fn log_editor_msg(level: engine_debug::LogLevel, message: String) {
        engine_debug::global_log_hub().push_structured(
            level,
            engine_debug::LogCategory::Script,
            None,
            "editor_script",
            message,
            None,
            None,
            None,
        );
    }

    struct LoadedEditorModule {
        rel_path: String,
        table_key: RegistryKey,
    }

    pub struct EditorScriptHost {
        lua: Option<Lua>,
        modules: Vec<LoadedEditorModule>,
        loaded_names: Vec<String>,
        loaded: bool,
        interrupt_counter: Arc<AtomicUsize>,
    }

    impl Default for EditorScriptHost {
        fn default() -> Self {
            Self::new()
        }
    }

    impl EditorScriptHost {
        pub fn new() -> Self {
            Self {
                lua: None,
                modules: Vec::new(),
                loaded_names: Vec::new(),
                loaded: false,
                interrupt_counter: Arc::new(AtomicUsize::new(0)),
            }
        }

        pub fn invalidate(&mut self) {
            self.loaded = false;
        }

        pub fn loaded_modules(&self) -> &[String] {
            &self.loaded_names
        }

        pub fn ensure_loaded(&mut self, vfs: &dyn Vfs) {
            if !self.loaded {
                self.reload(vfs);
            }
        }

        pub fn reload(&mut self, vfs: &dyn Vfs) {
            self.modules.clear();
            self.loaded_names.clear();
            self.lua = None;
            self.loaded = true;

            let mut script_paths: Vec<String> = vfs
                .list_res_dir(EDITOR_SCRIPTS_DIR)
                .into_iter()
                .filter(|p| p.to_ascii_lowercase().ends_with(".luau"))
                .collect();
            script_paths.sort();
            if script_paths.is_empty() {
                return;
            }

            let Ok(lua) = Lua::new_with(StdLib::ALL_SAFE, mlua::LuaOptions::default()) else {
                return;
            };
            let _ = lua.set_memory_limit(EDITOR_LUA_MEM_LIMIT_BYTES);
            let _ = lua.sandbox(true);

            let counter = self.interrupt_counter.clone();
            lua.set_interrupt(move |_| {
                let n = counter.fetch_add(1, Ordering::Relaxed) + 1;
                if n > EDITOR_LUA_INTERRUPT_BUDGET {
                    Err(LuaError::RuntimeError(
                        "editor script instruction budget exceeded".to_string(),
                    ))
                } else {
                    Ok(VmState::Continue)
                }
            });

            for rel_path in script_paths {
                let uri = format!("res://{rel_path}");
                let Ok(src) = vfs.read_res_string(&uri) else {
                    continue;
                };
                self.interrupt_counter.store(0, Ordering::Relaxed);
                match lua.load(&src).set_name(&uri).eval::<Value>() {
                    Ok(Value::Table(tbl)) => {
                        if let Ok(key) = lua.create_registry_value(tbl) {
                            self.loaded_names.push(rel_path.clone());
                            self.modules.push(LoadedEditorModule {
                                rel_path,
                                table_key: key,
                            });
                        }
                    }
                    Ok(_) => {
                        log_editor_msg(
                            engine_debug::LogLevel::Warn,
                            format!("Editor script '{uri}' did not return a module table; skipped"),
                        );
                    }
                    Err(err) => {
                        log_editor_msg(
                            engine_debug::LogLevel::Error,
                            format!("Failed loading editor script '{uri}': {err}"),
                        );
                    }
                }
            }

            self.lua = Some(lua);
        }

        pub fn dispatch_scene_loaded(
            &mut self,
            vfs: &dyn Vfs,
            snapshot: &EditorViewerSnapshot,
            scene_uri: &str,
        ) -> Vec<EditorScriptAction> {
            self.ensure_loaded(vfs);
            let Some(lua) = self.lua.as_ref() else {
                return Vec::new();
            };
            if self.modules.is_empty() {
                return Vec::new();
            }

            let mut all_actions = Vec::new();
            for module in &self.modules {
                let Ok(tbl) = lua.registry_value::<Table>(&module.table_key) else {
                    continue;
                };
                let Ok(func) = tbl.get::<Function>("on_scene_loaded") else {
                    continue;
                };

                let actions = Rc::new(RefCell::new(Vec::<EditorScriptAction>::new()));
                self.interrupt_counter.store(0, Ordering::Relaxed);
                let call_res = lua.scope(|scope| {
                    let editor_tbl = build_editor_api_table(
                        lua,
                        scope,
                        vfs,
                        snapshot,
                        &module.rel_path,
                        actions.clone(),
                    )?;
                    func.call::<()>((editor_tbl, scene_uri))
                });
                if let Err(err) = call_res {
                    log_editor_msg(
                        engine_debug::LogLevel::Error,
                        format!(
                            "Editor script '{}' on_scene_loaded error: {err}",
                            module.rel_path
                        ),
                    );
                }
                all_actions.extend(actions.borrow_mut().drain(..));
            }
            all_actions
        }

        pub fn query_related_assets(
            &mut self,
            vfs: &dyn Vfs,
            snapshot: &EditorViewerSnapshot,
            rel_path: &str,
        ) -> Vec<RelatedAssetLink> {
            self.ensure_loaded(vfs);
            let Some(lua) = self.lua.as_ref() else {
                return Vec::new();
            };
            if self.modules.is_empty() {
                return Vec::new();
            }

            let mut out = Vec::new();
            for module in &self.modules {
                let Ok(tbl) = lua.registry_value::<Table>(&module.table_key) else {
                    continue;
                };
                let Ok(func) = tbl.get::<Function>("related_assets") else {
                    continue;
                };

                let actions = Rc::new(RefCell::new(Vec::<EditorScriptAction>::new()));
                self.interrupt_counter.store(0, Ordering::Relaxed);
                let call_res = lua.scope(|scope| {
                    let editor_tbl = build_editor_api_table(
                        lua,
                        scope,
                        vfs,
                        snapshot,
                        &module.rel_path,
                        actions.clone(),
                    )?;
                    func.call::<Value>((editor_tbl, rel_path))
                });
                match call_res {
                    Ok(Value::Table(arr)) => {
                        for item in arr.sequence_values::<Table>().flatten() {
                            let Ok(label) = item.get::<String>("label") else {
                                continue;
                            };
                            let Ok(path) = item.get::<String>("path") else {
                                continue;
                            };
                            let action_str = item
                                .get::<String>("action")
                                .unwrap_or_else(|_| "view".to_string());
                            let action = match action_str.to_ascii_lowercase().as_str() {
                                "load_scene" | "scene" => RelatedAssetAction::LoadScene,
                                _ => RelatedAssetAction::View,
                            };
                            if !label.trim().is_empty() && !path.trim().is_empty() {
                                out.push(RelatedAssetLink {
                                    label,
                                    path,
                                    action,
                                });
                            }
                        }
                    }
                    Ok(Value::Nil) => {}
                    Ok(_) => {}
                    Err(err) => {
                        log_editor_msg(
                            engine_debug::LogLevel::Error,
                            format!(
                                "Editor script '{}' related_assets error: {err}",
                                module.rel_path
                            ),
                        );
                    }
                }
            }
            out
        }
    }

    fn normalize_res_rel(raw: &str) -> String {
        raw.trim()
            .strip_prefix("res://")
            .unwrap_or(raw.trim())
            .replace('\\', "/")
            .trim_start_matches('/')
            .to_string()
    }

    fn build_editor_api_table<'lua, 'scope>(
        lua: &'lua Lua,
        scope: &'lua mlua::Scope<'lua, 'scope>,
        vfs: &'scope dyn Vfs,
        snapshot: &'scope EditorViewerSnapshot,
        source_script: &'scope str,
        actions: Rc<RefCell<Vec<EditorScriptAction>>>,
    ) -> mlua::Result<Table> {
        let t = lua.create_table()?;

        let a_open = actions.clone();
        t.set(
            "open_asset",
            scope.create_function(move |_, (rel_path, focus): (String, Option<bool>)| {
                let clean = normalize_res_rel(&rel_path);
                if !clean.is_empty() {
                    a_open.borrow_mut().push(EditorScriptAction::OpenAsset {
                        rel_path: clean,
                        focus: focus.unwrap_or(true),
                    });
                }
                Ok(())
            })?,
        )?;

        let a_replace = actions.clone();
        t.set(
            "replace_viewer_asset",
            scope.create_function(
                move |_, (old_rel, new_rel, focus): (String, String, Option<bool>)| {
                    let old_clean = normalize_res_rel(&old_rel);
                    let new_clean = normalize_res_rel(&new_rel);
                    if !old_clean.is_empty() && !new_clean.is_empty() {
                        a_replace
                            .borrow_mut()
                            .push(EditorScriptAction::ReplaceViewerAsset {
                                old_rel: old_clean,
                                new_rel: new_clean,
                                focus: focus.unwrap_or(false),
                            });
                    }
                    Ok(())
                },
            )?,
        )?;

        let a_load = actions.clone();
        t.set(
            "load_scene",
            scope.create_function(move |_, uri: String| {
                let clean = uri.trim().to_string();
                if !clean.is_empty() {
                    let resolved = if clean.starts_with("res://") {
                        clean
                    } else {
                        format!("res://{}", normalize_res_rel(&clean))
                    };
                    a_load
                        .borrow_mut()
                        .push(EditorScriptAction::LoadScene { uri: resolved });
                }
                Ok(())
            })?,
        )?;

        let a_log = actions;
        t.set(
            "log",
            scope.create_function(move |_, message: String| {
                a_log.borrow_mut().push(EditorScriptAction::Log {
                    source: source_script.to_string(),
                    message,
                });
                Ok(())
            })?,
        )?;

        t.set(
            "active_viewer_asset",
            scope.create_function(move |_, ()| Ok(snapshot.active_viewer_asset.clone()))?,
        )?;

        t.set(
            "open_viewer_assets",
            scope.create_function(move |lua_inner, ()| {
                let arr = lua_inner.create_table()?;
                for (idx, p) in snapshot.open_viewer_assets.iter().enumerate() {
                    arr.set(idx + 1, p.as_str())?;
                }
                Ok(arr)
            })?,
        )?;

        t.set(
            "is_viewer_open",
            scope.create_function(move |_, ()| Ok(snapshot.is_viewer_open))?,
        )?;

        t.set(
            "current_scene",
            scope.create_function(move |_, ()| Ok(snapshot.current_scene_uri.clone()))?,
        )?;

        t.set(
            "asset_exists",
            scope.create_function(move |_, uri_or_rel: String| {
                let trimmed = uri_or_rel.trim();
                let uri = if trimmed.starts_with("res://") {
                    trimmed.to_string()
                } else {
                    format!("res://{}", normalize_res_rel(trimmed))
                };
                Ok(vfs.exists_res(&uri))
            })?,
        )?;

        Ok(t)
    }
}

#[cfg(not(feature = "mlua-native"))]
mod stub_impl {
    use super::*;

    #[derive(Default)]
    pub struct EditorScriptHost;

    impl EditorScriptHost {
        pub fn new() -> Self {
            Self
        }
        pub fn invalidate(&mut self) {}
        pub fn loaded_modules(&self) -> &[String] {
            &[]
        }
        pub fn ensure_loaded(&mut self, _vfs: &dyn Vfs) {}
        pub fn reload(&mut self, _vfs: &dyn Vfs) {}
        pub fn dispatch_scene_loaded(
            &mut self,
            _vfs: &dyn Vfs,
            _snapshot: &EditorViewerSnapshot,
            _scene_uri: &str,
        ) -> Vec<EditorScriptAction> {
            Vec::new()
        }
        pub fn query_related_assets(
            &mut self,
            _vfs: &dyn Vfs,
            _snapshot: &EditorViewerSnapshot,
            _rel_path: &str,
        ) -> Vec<RelatedAssetLink> {
            Vec::new()
        }
    }
}

#[cfg(feature = "mlua-native")]
pub use native_impl::EditorScriptHost;
#[cfg(not(feature = "mlua-native"))]
pub use stub_impl::EditorScriptHost;

#[cfg(all(test, feature = "mlua-native"))]
mod tests {
    use super::*;
    use engine_vfs::DirVfs;
    use std::path::PathBuf;

    fn make_temp_project(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "splax_editor_hooks_{name}_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("scripts/editor")).unwrap();
        std::fs::create_dir_all(dir.join("scenes")).unwrap();
        std::fs::create_dir_all(dir.join("Contents/scenes")).unwrap();
        dir
    }

    #[test]
    fn scene_doc_sync_script_implements_strategy_a_and_related_assets() {
        let dir = make_temp_project("strategy_a");
        let repo_script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("scripts")
            .join("editor")
            .join("scene_doc_sync.luau");
        let script_src = std::fs::read_to_string(&repo_script)
            .expect("scripts/editor/scene_doc_sync.luau must exist");
        std::fs::write(dir.join("scripts/editor/scene_doc_sync.luau"), script_src).unwrap();
        std::fs::write(dir.join("scenes/floating_island.ron"), "()").unwrap();
        std::fs::write(dir.join("scenes/gas_arena.ron"), "()").unwrap();
        std::fs::write(dir.join("scenes/retro_monolith.json"), "{}").unwrap();
        std::fs::write(dir.join("Contents/scenes/floating_island.md"), "# Island").unwrap();
        std::fs::write(dir.join("Contents/scenes/gas_arena.md"), "# GAS").unwrap();
        std::fs::write(dir.join("Contents/scenes/retro_monolith.md"), "# Monolith").unwrap();
        std::fs::write(dir.join("README.md"), "# Root README").unwrap();

        let vfs = DirVfs::new(dir.clone(), dir.join(".user"));
        let mut host = EditorScriptHost::new();

        // 1. Strategy A: when Asset Viewer is showing a scene doc, switching scene silently swaps it
        let snap_with_doc = EditorViewerSnapshot {
            current_scene_uri: "res://scenes/gas_arena.ron".into(),
            open_viewer_assets: vec![
                "README.md".into(),
                "Contents/scenes/floating_island.md".into(),
            ],
            active_viewer_asset: Some("Contents/scenes/floating_island.md".into()),
            is_viewer_open: true,
        };
        let actions = host.dispatch_scene_loaded(&vfs, &snap_with_doc, "res://scenes/gas_arena.ron");
        assert_eq!(
            actions,
            vec![EditorScriptAction::ReplaceViewerAsset {
                old_rel: "Contents/scenes/floating_island.md".into(),
                new_rel: "Contents/scenes/gas_arena.md".into(),
                focus: false,
            }]
        );

        // 2. When Asset Viewer only has README.md open, switching scene leaves it untouched
        let snap_no_scene_doc = EditorViewerSnapshot {
            current_scene_uri: "res://scenes/gas_arena.ron".into(),
            open_viewer_assets: vec!["README.md".into()],
            active_viewer_asset: Some("README.md".into()),
            is_viewer_open: true,
        };
        let actions_noop =
            host.dispatch_scene_loaded(&vfs, &snap_no_scene_doc, "res://scenes/gas_arena.ron");
        assert!(actions_noop.is_empty());

        // 3. Related assets: scene -> Scene Doc, doc -> Open Scene (including .json)
        let scene_links = host.query_related_assets(&vfs, &snap_with_doc, "scenes/gas_arena.ron");
        assert_eq!(
            scene_links,
            vec![RelatedAssetLink {
                label: "Scene Doc".into(),
                path: "Contents/scenes/gas_arena.md".into(),
                action: RelatedAssetAction::View,
            }]
        );

        let doc_links =
            host.query_related_assets(&vfs, &snap_with_doc, "Contents/scenes/retro_monolith.md");
        assert_eq!(
            doc_links,
            vec![RelatedAssetLink {
                label: "Open Scene".into(),
                path: "scenes/retro_monolith.json".into(),
                action: RelatedAssetAction::LoadScene,
            }]
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
