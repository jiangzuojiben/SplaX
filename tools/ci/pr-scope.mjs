import { execFileSync } from 'node:child_process';
import { appendFileSync, readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const modelingGuide = 'docs/AGENT_MODELING_SKILL.md';
const ordinaryDocs = new Set([
  'README.md', 'AGENTS.md', 'native/wwise_capi/README.md',
  'docs/API_REFERENCE.md', 'docs/ARCHITECTURE.md', 'docs/BUILD_AND_PACKAGING.md',
  'docs/CLI_AND_DEBUGGING.md', 'docs/I18N_GUIDE.md', 'docs/PR_REVIEW.md',
  'docs/SCRIPTING_GUIDE.md',
]);

// Use the merge base, including earlier commits in the PR. Renames count on both
// sides, even when a source file is moved into the ordinary docs allowlist.
export function changedPaths(base, head, cwd = process.cwd()) {
  for (const sha of [base, head]) {
    if (!/^[a-f0-9]{40}$/.test(sha)) throw new Error('Expected a full commit SHA');
  }
  return execFileSync('git', [
    'diff', '--no-renames', '--name-only', '-z', base + '...' + head, '--',
  ], { cwd, encoding: 'utf8', maxBuffer: 32 * 1024 * 1024 }).split('\0').filter(Boolean);
}

export function selectChecks(paths) {
  let core = false, scenes = false, editor = false;
  for (const path of paths) {
    if (ordinaryDocs.has(path)) continue;
    if (path === 'Contents/README.md' || path.startsWith('Contents/scenes/')) {
      scenes = true;
      continue;
    }
    core = true;
    if (/(^|\/)Cargo\.(toml|lock)$/.test(path) ||
        /^(\.cargo|\.github|tools\/ci)\//.test(path)) {
      scenes = editor = true;
    } else if (/^(apps\/(studio|harness)|crates\/engine-editor)\//.test(path) ||
        /^assets\/i18n\//.test(path)) {
      editor = true;
    } else if (path === 'crates/engine-core/src/i18n.rs' ||
        /^crates\/engine-ui\/(src\/font\.rs|src\/lib\.rs|assets\/)/.test(path)) {
      scenes = editor = true;
    } else if (/^(scenes|scripts|assets|crates)\//.test(path)) {
      // Scene serialization depends on components across the engine crates.
      scenes = true;
    } else if (path !== modelingGuide && !/^(apps|native|templates|tools)\//.test(path)) {
      // Unknown inputs, including new Markdown files, get both suites.
      scenes = editor = true;
    }
  }
  return { core, scenes, editor, rust: core || scenes || editor };
}

export function validateModelingGuide(bytes) {
  // The MCP fallback uses Rust's read_to_string, which requires valid UTF-8.
  const text = new TextDecoder('utf-8', { fatal: true }).decode(bytes);
  if (!/^# \S[^\n]*\n\s*\S/.test(text)) {
    throw new Error(modelingGuide + ' must include a title and nonempty instructions');
  }
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  const paths = changedPaths(process.env.BASE_SHA, process.env.HEAD_SHA);
  if (paths.includes(modelingGuide)) validateModelingGuide(readFileSync(modelingGuide));
  const checks = selectChecks(paths);
  console.log('Selected checks:', checks);
  for (const [name, enabled] of Object.entries(checks)) {
    appendFileSync(process.env.GITHUB_OUTPUT, name + '=' + enabled + '\n');
  }
}
