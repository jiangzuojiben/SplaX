import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { changedPaths, selectChecks, validateModelingGuide } from './pr-scope.mjs';

const docs = { core: false, scenes: false, editor: false, rust: false };
const core = { ...docs, core: true, rust: true };
const all = { ...core, scenes: true, editor: true };

test('only known non-runtime docs skip Cargo', () => {
  assert.deepEqual(selectChecks(['README.md', 'docs/ARCHITECTURE.md', 'AGENTS.md']), docs);
  assert.deepEqual(selectChecks(['docs/new-runtime-guide.md']), all);
  assert.deepEqual(selectChecks(['README.md', 'apps/cli/src/main.rs']), core);
});

test('MCP modeling instructions are checked as runtime input', () => {
  const guide = 'docs/AGENT_MODELING_SKILL.md';
  assert.deepEqual(selectChecks([guide]), core);
  validateModelingGuide(readFileSync(guide));
  assert.throws(() => validateModelingGuide(Buffer.from('# Title\n\n')));
  assert.throws(() => validateModelingGuide(Buffer.from([0xff])));
});

test('scene guides require the scene tests even without Rust changes', () => {
  for (const path of ['Contents/README.md', 'Contents/scenes/demo.md']) {
    assert.deepEqual(selectChecks([path]), { ...docs, scenes: true, rust: true });
  }
  for (const path of ['scenes/demo.ron', 'scripts/editor/sync.luau', 'crates/engine-scene/src/lib.rs']) {
    assert.deepEqual(selectChecks([path]), { ...core, scenes: true });
  }
});

test('scene documentation and CLI changes keep both checks regardless of order', () => {
  const paths = ['README.md', 'Contents/scenes/demo.md', 'apps/cli/src/main.rs'];
  const expected = { ...core, scenes: true };
  assert.deepEqual(selectChecks(paths), expected);
  assert.deepEqual(selectChecks(paths.reverse()), expected);
});

test('UI changes select the editor suite and mixed PRs take the union', () => {
  for (const path of ['assets/i18n/en_us/studio.json', 'apps/studio/src/main.rs',
    'apps/harness/src/main.rs', 'crates/engine-editor/src/i18n.rs', 'crates/engine-core/src/i18n.rs']) {
    assert.deepEqual(selectChecks([path]), { ...core, editor: true });
    assert.deepEqual(selectChecks([path, 'Contents/README.md']), all);
  }
});

test('shared dependencies, CI changes and unfamiliar inputs get all checks', () => {
  for (const path of ['Cargo.lock', 'Cargo.toml', 'apps/studio/Cargo.toml', '.cargo/config.toml',
    '.github/workflows/pr-ci.yml', 'tools/ci/pr-tests.sh', 'new/input']) {
    assert.deepEqual(selectChecks([path]), all);
  }
});

test('PR diff includes old paths and earlier commits, excluding base-only changes', (t) => {
  const cwd = mkdtempSync(join(tmpdir(), 'splax-scope-'));
  t.after(() => rmSync(cwd, { recursive: true, force: true }));
  const git = (...args) => execFileSync('git', ['-c', 'user.name=CI', '-c',
    'user.email=ci@example.invalid', '-c', 'commit.gpgsign=false', ...args], { cwd, encoding: 'utf8' }).trim();
  git('init', '-q');
  const original = join(cwd, 'old file.rs');
  writeFileSync(original, 'first');
  git('add', '.');
  git('commit', '-qm', 'base');
  const start = git('rev-parse', 'HEAD');
  renameSync(original, join(cwd, 'README.md'));
  git('add', '-A');
  git('commit', '-qm', 'rename');
  writeFileSync(join(cwd, 'README.md'), 'second');
  git('commit', '-qam', 'update');
  const head = git('rev-parse', 'HEAD');
  git('checkout', '-q', '--detach', start);
  writeFileSync(join(cwd, 'Cargo.lock'), 'base only');
  git('add', '.');
  git('commit', '-qm', 'advance base');
  const paths = changedPaths(git('rev-parse', 'HEAD'), head, cwd);
  assert.deepEqual(paths.sort(), ['README.md', 'old file.rs']);
  assert.deepEqual(selectChecks(paths), all);
});
