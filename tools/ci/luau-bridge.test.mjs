import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { LuauWebRuntime } from '../../templates/web_shell/luau_bridge.js';

test('B01: templates/web_shell/luau_bridge.js parses cleanly as an ES module', () => {
  const src = readFileSync(new URL('../../templates/web_shell/luau_bridge.js', import.meta.url), 'utf8');
  execFileSync(process.execPath, ['--input-type=module', '--check'], {
    input: src,
    stdio: ['pipe', 'pipe', 'pipe'],
  });
});

test('H05: checkSyntax, infinite-loop interrupt budget, recursion cap, and memory budget enforce sandbox', () => {
  const rt = new LuauWebRuntime();
  assert.equal(rt.checkSyntax('local x = 1\nreturn x', 'ok'), '');
  assert.notEqual(rt.checkSyntax('if true then', 'bad'), '');

  // Infinite loop hits interrupt_limit cleanly without hanging
  rt.registerModule('inf', 'local M = {}\nfunction M.on_physics_tick(ctx, self, dt)\n  while true do end\nend\nreturn M');
  const infOut = JSON.parse(rt.stepJson(JSON.stringify({
    phase: 'physics_tick', dt: 0.016, sim_time: 0, keys_pressed: [], keys_just_pressed: [],
    snapshot: {}, autoloads: ['inf'], entities: [],
    extra: { limits: { interrupt_limit: 5000, memory_limit_bytes: 1048576, max_step_ms: 50 } },
  })));
  assert.ok(
    infOut.logs.some((l) => l.level === 'error' && l.message.includes('budget exceeded')),
    `Expected budget exceeded error, got ${JSON.stringify(infOut.logs)}`,
  );

  // Runaway table allocation hits memory_limit_bytes
  rt.registerModule('mem', [
    'local M = {}',
    'function M.on_physics_tick(ctx, self, dt)',
    '  local bag = {}',
    '  for i = 1, 5000 do bag[i] = {1, 2, 3, 4, 5, 6, 7, 8} end',
    'end',
    'return M',
  ].join('\n'));
  const memOut = JSON.parse(rt.stepJson(JSON.stringify({
    phase: 'physics_tick', dt: 0.016, sim_time: 0, keys_pressed: [], keys_just_pressed: [],
    snapshot: {}, autoloads: ['mem'], entities: [],
    extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
  })));
  assert.ok(
    memOut.logs.some((l) => l.level === 'error' && l.message.includes('memory budget exceeded')),
    `Expected memory budget exceeded error, got ${JSON.stringify(memOut.logs)}`,
  );
});

test('H02 + M06 + M07 + M08: contact sequences, Replace/required_tags, strict anim, active & on_ready self-destroy', () => {
  const rt = new LuauWebRuntime();
  rt.registerModule('suite', [
    'local M = {}',
    'function M.on_ready(ctx, self)',
    '  ctx.contact.emit({ surface_a = "boot", surface_b = "stone", kind = "footstep", tags = {"wet", "fast"} })',
    '  ctx.contact.set_rule("rt_layer", { surface_a = "*", surface_b = "stone", kind = "footstep", required_tags = {"wet"} })',
    '  ctx.contact.unmount_matrix("engine_default")',
    '  local ok2 = ctx.anim.set_bone_pose(2, "Arm", { pos = {1, 2} })',
    '  local okBadMode = ctx.anim.set_bone_pose(2, "Arm", { pos = {1, 2, 3}, mode = "bogus" })',
    '  local okGood = ctx.anim.set_bone_pose(2, "Arm", { pos = {1, 2, 3}, mode = "additive" })',
    '  local p1 = ctx.contact.preview({ surface_a = "boot", surface_b = "stone", kind = "footstep", tags = {"wet"} })',
    '  local p2 = ctx.contact.preview({ surface_a = "boot", surface_b = "stone", kind = "footstep", tags = {} })',
    '  ctx.log("res=" .. tostring(ok2) .. "," .. tostring(okBadMode) .. "," .. tostring(okGood) .. "," .. tostring(p1 and p1.audio_event) .. "," .. tostring(p2))',
    '  ctx.world.destroy(22)',
    'end',
    'function M.on_frame(ctx, self, dt)',
    '  ctx.world.destroy(22)',
    'end',
    'return M',
  ].join('\n'));

  const out = JSON.parse(rt.stepJson(JSON.stringify({
    phase: 'frame', dt: 0.016, sim_time: 0, keys_pressed: [], keys_just_pressed: [],
    snapshot: {}, autoloads: [],
    entities: [
      { id: 22, active: true, name: 'SelfDel', tags: [], children: [], pos: [0, 0, 0], rot_deg: [0, 0, 0], scale: [1, 1, 1], script_path: 'suite', params: {} },
      { id: 23, active: false, name: 'Inactive', tags: [], children: [], pos: [0, 0, 0], rot_deg: [0, 0, 0], scale: [1, 1, 1], script_path: 'suite', params: {} },
    ],
    extra: {
      contact_matrix_version: 2,
      contact_layers: [
        { id: 'base', priority: 0, is_runtime: false, asset: { name: 'B', merge_mode: 'overlay', rules: [{ surface_a: '*', surface_b: 'stone', kind: 'footstep', audio_event: 'OLD' }] } },
        { id: 'rep', priority: 100, is_runtime: false, asset: { name: 'R', merge_mode: 'replace', rules: [{ surface_a: '*', surface_b: 'stone', kind: 'footstep', required_tags: ['wet'], audio_event: 'WET_STEP' }] } },
      ],
    },
  })));

  assert.equal(out.commands.filter((c) => c.op === 'destroy_entity').length, 1);
  const emitCmd = out.commands.find((c) => c.op === 'contact_emit');
  assert.deepEqual(emitCmd.event.tags, ['wet', 'fast']);
  const ruleCmd = out.commands.find((c) => c.op === 'contact_set_rule');
  assert.deepEqual(ruleCmd.rule.required_tags, ['wet']);
  assert.equal(out.commands.some((c) => c.op === 'contact_unmount_matrix'), false);
  assert.ok(out.logs.some((l) => l.message === 'res=false,false,true,WET_STEP,nil'));
});

test('H04 + M05 + M06: gameplay_events delivery and WASM spatial cast / surface resolver delegation', () => {
  const rt = new LuauWebRuntime();
  globalThis.__splaxSpatialCast = () => JSON.stringify({ entity: 77, pos: [1, 2, 3], normal: [0, 1, 0], distance: 4.5 });
  globalThis.__splaxResolveSurface = () => 'water';
  try {
    rt.registerModule('ev_and_cast', [
      'local M = {}',
      'function M.on_event(ctx, self, ev)',
      '  ctx.log("ev=" .. tostring(ev.tag))',
      'end',
      'function M.on_physics_tick(ctx, self, dt)',
      '  local h = ctx.world.sphere_cast({0, 2, 0}, {0, 0, -1}, 10, 0.25, { ignore_tags = {"player"} })',
      '  local surf = ctx.contact.resolve_surface({0, 0, 0}, nil)',
      '  ctx.log("cast=" .. tostring(h and h.entity) .. "," .. tostring(h and h.distance) .. "," .. tostring(surf))',
      'end',
      'return M',
    ].join('\n'));
    const out = JSON.parse(rt.stepJson(JSON.stringify({
      phase: 'physics_tick', dt: 0.016, sim_time: 0, keys_pressed: [], keys_just_pressed: [],
      snapshot: {}, autoloads: ['ev_and_cast'], entities: [],
      extra: {
        gameplay_events: [
          { tag: 'contact.dispatched', instigator: 1, target: 2, magnitude: 1.0, payload: {} },
        ],
      },
    })));
    assert.ok(out.logs.some((l) => l.message === 'ev=contact.dispatched'));
    assert.ok(out.logs.some((l) => l.message === 'cast=77,4.5,water'));
  } finally {
    delete globalThis.__splaxSpatialCast;
    delete globalThis.__splaxResolveSurface;
  }
});
