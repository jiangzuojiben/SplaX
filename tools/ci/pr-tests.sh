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
  runtime+=(scene_matrix_tests::workspace_engine_script_boundary_and_stub_sync_gate)
fi
if [[ $SCENES == true ]]; then
  runtime+=(scene_matrix_tests::all_scenes_have_matching_contents_docs
            scene_matrix_tests::all_builtin_presets_load_and_ron_roundtrip)
fi
if (( ${#runtime[@]} )); then
  run_exact engine-runtime "${runtime[@]}"
fi
if [[ $EDITOR == true ]]; then
  run_exact engine-editor layout::tests::all_workspace_presets_contain_viewport_and_roundtrip_ron \
    actor_catalog::tests::actor_catalog_templates_are_unique_and_build_cleanly
fi
