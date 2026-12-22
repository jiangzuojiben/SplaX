#!/usr/bin/env bash
set -euo pipefail

# A stale cargo filter succeeds with zero tests. Require every named test to pass.
run_exact() {
  local package=$1
  shift
  local log
  log=$(mktemp)
  cargo test --locked --color never -p "$package" --lib -- --exact --test-threads=1 "$@" | tee "$log"
  grep -Fq "test result: ok. $# passed;" "$log" || {
    echo "Expected $# passing tests in $package. Check the test names and features." >&2
    exit 1
  }
  rm -f "$log"
}

runtime=()
if [[ $CORE == true ]]; then
  # The boundary gate runs offline cargo metadata for all targets. Host builds
  # alone leave dependencies for platforms such as Android out of a cold cache.
  cargo fetch --locked
  runtime+=(scene_matrix_tests::workspace_engine_script_boundary_and_stub_sync_gate)
  node --test tools/ci/luau-bridge.test.mjs
fi
if [[ $SCENES == true ]]; then
  runtime+=(scene_matrix_tests::all_scenes_discoverable_and_editor_scripts_load
            scene_matrix_tests::all_builtin_presets_load_and_ron_roundtrip)
fi
if (( ${#runtime[@]} )); then
  run_exact engine-runtime "${runtime[@]}"
fi
if [[ $EDITOR == true ]]; then
  run_exact engine-ui font::tests::cjk_font_validator_accepts_embedded_and_rejects_invalid_bytes
  run_exact engine-editor \
    layout::tests::all_workspace_presets_contain_viewport_and_roundtrip_ron \
    actor_catalog::tests::actor_catalog_templates_are_unique_and_build_cleanly \
    i18n::tests::editor_i18n_defaults_to_zh_and_switches_live_across_core_tables \
    i18n::tests::i18n_embedded_json_tables_are_valid_symmetric_and_collision_free \
    i18n::tests::i18n_locale_table_integrity_gate \
    i18n::tests::i18n_integrity_scanner_catches_ast_and_edge_cases \
    fonts::tests::studio_font_definitions_install_smiley_sans_and_preserve_monospace_and_emoji \
    fonts::tests::cjk_font_fallback_handles_missing_and_malformed_candidates
fi
