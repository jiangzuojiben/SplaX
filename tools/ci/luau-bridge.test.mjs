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

test('H05: checkSyntax, interrupt cap, dynamic table growth (self.a[i]=i), and cross-step heap retention enforce sandbox', () => {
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

  // Dynamic indexed table growth (`self.a[i] = i` for 20,000 entries) MUST hit memory_limit_bytes!
  const rtDyn = new LuauWebRuntime();
  rtDyn.registerModule('dyn', [
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  self.a = {}',
    '  for i = 1, 20000 do self.a[i] = i end',
    '  ctx.log("survived:" .. tostring(#self.a))',
    'end',
    'return M',
  ].join('\n'));
  const dynOut = JSON.parse(rtDyn.stepJson(JSON.stringify({
    phase: 'frame', dt: 0.016, sim_time: 0, keys_pressed: [], keys_just_pressed: [],
    snapshot: {}, autoloads: [],
    entities: [{ id: 1, active: true, script_path: 'dyn' }],
    extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
  })));
  assert.ok(
    dynOut.logs.some((l) => l.level === 'error' && l.message.includes('memory budget exceeded')),
    `Expected memory budget exceeded on self.a[i]=i, got ${JSON.stringify(dynOut.logs)}`,
  );
  assert.equal(dynOut.logs.some((l) => l.message.startsWith('survived:')), false);

  // F02: Long-running script creating ONLY temporary locals (`local v = {1, 2, 3}`) MUST NOT trip
  // the 65536-byte memory budget even across 500+ frames (dead temporaries reclaimed every step!)
  const rtTemp = new LuauWebRuntime();
  rtTemp.registerModule('temp_vec', [
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  local v = {1, 2, 3}',
    '  local s = v[1] + v[2] + v[3]',
    'end',
    'return M',
  ].join('\n'));
  for (let frame = 0; frame < 500; frame++) {
    const out = JSON.parse(rtTemp.stepJson(JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: frame * 0.016, keys_pressed: [], keys_just_pressed: [],
      snapshot: {}, autoloads: [],
      entities: [{ id: 1, active: true, script_path: 'temp_vec' }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    })));
    assert.equal(
      out.logs.some((l) => l.level === 'error'),
      false,
      `F02: temporary local vec must never exceed memory budget (failed at frame ${frame}): ${JSON.stringify(out.logs)}`,
    );
  }

  // F02: Rejected oversized temporary allocation must roll back cleanly so next frame succeeds!
  rtTemp.registerModule('spike', [
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  if not self.done then',
    '    self.done = true',
    '    local big = {}',
    '    for i = 1, 5000 do big[i] = i end',
    '  else',
    '    local ok_vec = {1, 2, 3}',
    '    ctx.log("recovered:" .. tostring(ok_vec[2]))',
    '  end',
    'end',
    'return M',
  ].join('\n'));
  const spike1 = JSON.parse(rtTemp.stepJson(JSON.stringify({
    phase: 'frame', dt: 0.016, sim_time: 0,
    entities: [{ id: 9, active: true, script_path: 'spike' }],
    extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
  })));
  assert.ok(spike1.logs.some((l) => l.level === 'error' && l.message.includes('memory budget exceeded')));
  const spike2 = JSON.parse(rtTemp.stepJson(JSON.stringify({
    phase: 'frame', dt: 0.016, sim_time: 0.016,
    entities: [{ id: 9, active: true, script_path: 'spike' }],
    extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
  })));
  assert.ok(spike2.logs.some((l) => l.message === 'recovered:2'), `Expected clean recovery, got ${JSON.stringify(spike2.logs)}`);

  // Cross-step persistent heap retention MUST accumulate across steps (not reset to 0 each step!)
  const rtPersist = new LuauWebRuntime();
  rtPersist.registerModule('leak', [
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  if not self.bag then self.bag = {} end',
    '  local base = #self.bag',
    '  for i = 1, 300 do self.bag[base + i] = i end',
    'end',
    'return M',
  ].join('\n'));
  let hitPersistentBudget = false;
  for (let step = 0; step < 10; step++) {
    const out = JSON.parse(rtPersist.stepJson(JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: step * 0.016, keys_pressed: [], keys_just_pressed: [],
      snapshot: {}, autoloads: [],
      entities: [{ id: 1, active: true, script_path: 'leak' }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    })));
    if (out.logs.some((l) => l.level === 'error' && l.message.includes('memory budget exceeded'))) {
      hitPersistentBudget = true;
      break;
    }
  }
  assert.ok(hitPersistentBudget, 'Cross-step retained allocations must eventually exceed persistent memory_limit_bytes');

  // R3-02: Module-level closure-captured local table (`local secret = {}`) MUST also be counted
  // across frames and hit 65536 bytes (not drop to 400 bytes!)
  const rtClosure = new LuauWebRuntime();
  rtClosure.registerModule('closure_leak', [
    'local secret = {}',
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  local base = #secret',
    '  for i = 1, 100 do secret[base + i] = i end',
    'end',
    'return M',
  ].join('\n'));
  let hitClosureBudget = false;
  for (let step = 0; step < 20; step++) {
    const out = JSON.parse(rtClosure.stepJson(JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: step * 0.016,
      entities: [{ id: 1, active: true, script_path: 'closure_leak' }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    })));
    if (out.logs.some((l) => l.level === 'error' && l.message.includes('memory budget exceeded'))) {
      hitClosureBudget = true;
      break;
    }
  }
  assert.ok(hitClosureBudget, 'R3-02: module-level closure-retained table must exceed memory_limit_bytes');

  // R4-01: Factory-returned closure retaining a local table (`function make() local h={} return function() ... end end`)
  // MUST also be accounted for and hit 65536 bytes on frame 11 (identical to `self` and top-level locals)!
  const rtFactory = new LuauWebRuntime();
  rtFactory.registerModule('factory_leak', [
    'local function make_counter()',
    '  local hist = {}',
    '  return function()',
    '    local base = #hist',
    '    for i = 1, 100 do hist[base + i] = i end',
    '    return #hist',
    '  end',
    'end',
    'local bump = make_counter()',
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  bump()',
    'end',
    'return M',
  ].join('\n'));
  let hitFactoryBudget = false;
  for (let step = 0; step < 20; step++) {
    const out = JSON.parse(rtFactory.stepJson(JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: step * 0.016,
      entities: [{ id: 1, active: true, script_path: 'factory_leak' }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    })));
    if (out.logs.some((l) => l.level === 'error' && l.message.includes('memory budget exceeded'))) {
      hitFactoryBudget = true;
      break;
    }
  }
  assert.ok(hitFactoryBudget, 'R4-01: factory-returned closure retained table must exceed memory_limit_bytes');

  // R4-02: Rebinding/releasing a large module table (`bag = nil`) without any other table write
  // MUST reclaim liveHeapBytes immediately so subsequent frames allocating temporary tables succeed!
  const rtRebind = new LuauWebRuntime();
  rtRebind.registerModule('rebind_mod', [
    'local bag = {}',
    'local step_n = 0',
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  step_n = step_n + 1',
    '  if step_n == 1 then',
    '    for i = 1, 1000 do bag[i] = i end',
    '  elseif step_n == 2 then',
    '    bag = nil',
    '    ctx.log("cleared:" .. tostring(bag))',
    '  else',
    '    local tmp = {}',
    '    for i = 1, 20 do tmp[i] = i end',
    '    ctx.log("ok:" .. tostring(#tmp))',
    '  end',
    'end',
    'return M',
  ].join('\n'));
  for (let s = 1; s <= 5; s++) {
    const out = JSON.parse(rtRebind.stepJson(JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: s * 0.016,
      entities: [{ id: 1, active: true, script_path: 'rebind_mod' }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    })));
    assert.equal(
      out.logs.some((l) => l.level === 'error'),
      false,
      `R4-02: step ${s} failed unexpectedly after releasing bag=nil: ${JSON.stringify(out.logs)}`,
    );
    if (s >= 3) {
      assert.ok(out.logs.some((l) => l.message === 'ok:20'));
    }
  }
  assert.ok(rtRebind.liveHeapBytes < 2048, `R4-02: liveHeapBytes should drop after bag=nil, got ${rtRebind.liveHeapBytes}`);

  // R3-05 + R4-03: 512 active entities allocating ONLY temporary vectors must execute ZERO full-heap scans
  // per steady-state frame, AND 512 distinct cold-loaded modules must perform only 1 unified scan (NOT 513!),
  // AND 32 entities writing 100-item / 10000-item local temporary tables must perform 0 mid-step scans!
  const rtMany = new LuauWebRuntime();
  rtMany.registerModule('many_tmp', [
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  local v = {1, 2, 3}',
    'end',
    'return M',
  ].join('\n'));
  const manyEntities = Array.from({ length: 512 }, (_, i) => ({ id: i + 1, active: true, script_path: 'many_tmp' }));
  const manyReq = JSON.stringify({
    phase: 'frame', dt: 0.016, sim_time: 0,
    entities: manyEntities,
  });
  // Warmup step initializes entities & compiles module
  rtMany.stepJson(manyReq);
  const scansBefore = rtMany.heapScanCount;
  const t0 = performance.now();
  for (let f = 0; f < 5; f++) {
    const out = JSON.parse(rtMany.stepJson(manyReq));
    assert.equal(out.logs.some((l) => l.level === 'error'), false);
  }
  const avgMs = (performance.now() - t0) / 5;
  assert.equal(
    rtMany.heapScanCount - scansBefore,
    0,
    `R3-05: steady-state 512-entity temporary-only frames must perform 0 full-heap scans, got ${rtMany.heapScanCount - scansBefore}`,
  );
  assert.ok(avgMs < 20, `R3-05: 512-entity steady-state step should stay fast (got ${avgMs.toFixed(2)}ms)`);

  // R4-03a: 512 distinct modules cold-loaded in one step -> 1 total scan (NOT 513!)
  const rtCold = new LuauWebRuntime();
  const coldEntities = [];
  for (let i = 1; i <= 512; i++) {
    const mName = `cold_m_${i}`;
    rtCold.registerModule(mName, 'local M = {}\nfunction M.on_frame(ctx, self, dt)\n  local v = {1, 2, 3}\nend\nreturn M');
    coldEntities.push({ id: i, active: true, script_path: mName });
  }
  const coldOut = JSON.parse(rtCold.stepJson(JSON.stringify({
    phase: 'frame', dt: 0.016, sim_time: 0, entities: coldEntities,
  })));
  assert.equal(coldOut.logs.some((l) => l.level === 'error'), false);
  assert.equal(rtCold.heapScanCount, 1, `R4-03: 512 distinct cold-loaded modules should run 1 unified scan, got ${rtCold.heapScanCount}`);

  // R4-03b: 32 entities writing 100-item local temp tables & 32 entities blowing up 10000-item local tables -> 0 scans!
  const rtPress = new LuauWebRuntime();
  rtPress.registerModule('local_100', 'local M = {}\nfunction M.on_frame(ctx, self, dt)\n  local t = {}\n  for i = 1, 100 do t[i] = i end\nend\nreturn M');
  rtPress.registerModule('local_10k', 'local M = {}\nfunction M.on_frame(ctx, self, dt)\n  local t = {}\n  for i = 1, 10000 do t[i] = i end\nend\nreturn M');
  const ents100 = Array.from({ length: 32 }, (_, i) => ({ id: i + 1, active: true, script_path: 'local_100' }));
  const ents10k = Array.from({ length: 32 }, (_, i) => ({ id: i + 1, active: true, script_path: 'local_10k' }));
  // Warmup
  rtPress.stepJson(JSON.stringify({ phase: 'frame', dt: 0.016, sim_time: 0, entities: ents100, extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } } }));
  const pScans0 = rtPress.heapScanCount;
  const out100 = JSON.parse(rtPress.stepJson(JSON.stringify({ phase: 'frame', dt: 0.016, sim_time: 0.016, entities: ents100, extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } } })));
  assert.equal(out100.logs.some((l) => l.level === 'error'), false);
  assert.equal(rtPress.heapScanCount - pScans0, 0, `R4-03: 32 entities writing 100-item local temp tables should run 0 scans, got ${rtPress.heapScanCount - pScans0}`);
  // Warmup module load for local_10k then measure steady-state blowup step
  rtPress.stepJson(JSON.stringify({ phase: 'frame', dt: 0.016, sim_time: 0.032, entities: ents10k, extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } } }));
  const pScans1 = rtPress.heapScanCount;
  const out10k = JSON.parse(rtPress.stepJson(JSON.stringify({ phase: 'frame', dt: 0.016, sim_time: 0.048, entities: ents10k, extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } } })));
  assert.equal(out10k.logs.filter((l) => l.level === 'error').length, 32);
  assert.equal(rtPress.heapScanCount - pScans1, 0, `R4-03: 32 entities blowing up 10k local temp tables should run 0 scans, got ${rtPress.heapScanCount - pScans1}`);

  // R5-01: Generic `for _, history in ipairs({{}}) do return function() ... end end` captures loop var!
  const rtLoopCap = new LuauWebRuntime();
  rtLoopCap.registerModule('loop_cap', [
    'local function make_loop_counter()',
    '  for _, history in ipairs({ {} }) do',
    '    return function()',
    '      local base = #history',
    '      for i = 1, 100 do history[base + i] = i end',
    '      return #history',
    '    end',
    '  end',
    'end',
    'local bump = make_loop_counter()',
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  bump()',
    'end',
    'return M',
  ].join('\n'));
  let hitLoopCap = false;
  for (let s = 0; s < 20; s++) {
    const out = JSON.parse(rtLoopCap.stepJson(JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: s * 0.016,
      entities: [{ id: 1, active: true, script_path: 'loop_cap' }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    })));
    if (out.logs.some((l) => l.level === 'error' && l.message.includes('memory budget exceeded'))) {
      hitLoopCap = true;
      break;
    }
  }
  assert.ok(hitLoopCap, 'R5-01: generic-for captured table in returned closure must hit 65536 budget');

  // R5-03: Uncaptured factory scratch table (1000 items) must NOT be retained by returned closure!
  const rtScratch = new LuauWebRuntime();
  rtScratch.registerModule('scratch_mod', [
    'local function make_reader()',
    '  local scratch = {}',
    '  for i = 1, 1000 do scratch[i] = i end',
    '  local n = #scratch',
    '  return function() return n end',
    'end',
    'local read_n = make_reader()',
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  local tmp = {}',
    '  for i = 1, 20 do tmp[i] = i end',
    '  ctx.log("n=" .. tostring(read_n()) .. ",t=" .. tostring(#tmp))',
    'end',
    'return M',
  ].join('\n'));
  for (let s = 0; s < 5; s++) {
    const out = JSON.parse(rtScratch.stepJson(JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: s * 0.016,
      entities: [{ id: 1, active: true, script_path: 'scratch_mod' }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    })));
    assert.equal(out.logs.some((l) => l.level === 'error'), false, `R5-03: uncaptured scratch blocked step ${s}: ${JSON.stringify(out.logs)}`);
    assert.ok(out.logs.some((l) => l.message === 'n=1000,t=20'));
  }
  assert.ok(rtScratch.liveHeapBytes < 2048, `R5-03: uncaptured scratch must not inflate liveHeapBytes (${rtScratch.liveHeapBytes})`);

  // R5-04: Shadowed inner `do local bag = 1 end` must NOT suppress outer `bag = nil` reclaim!
  const rtShadow = new LuauWebRuntime();
  rtShadow.registerModule('shadow_rebind', [
    'local bag = {}',
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  do local bag = 1 end',
    '  if bag == nil then',
    '    local tmp = {}',
    '    for i = 1, 20 do tmp[i] = i end',
    '    ctx.log("ok:" .. tostring(#tmp))',
    '  elseif #bag == 0 then',
    '    for i = 1, 1000 do bag[i] = i end',
    '  else',
    '    bag = nil',
    '    ctx.log("cleared:" .. tostring(bag))',
    '  end',
    'end',
    'return M',
  ].join('\n'));
  for (let s = 1; s <= 5; s++) {
    const out = JSON.parse(rtShadow.stepJson(JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: s * 0.016,
      entities: [{ id: 1, active: true, script_path: 'shadow_rebind' }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    })));
    assert.equal(out.logs.some((l) => l.level === 'error'), false, `R5-04: step ${s} failed: ${JSON.stringify(out.logs)}`);
    if (s >= 3) assert.ok(out.logs.some((l) => l.message === 'ok:20'));
  }

  // R5-02 + R5-05 + R5-06: Mixed persistent writes (`self.i = (self.i or 0) + 1`) + 100-item local table,
  // `string.split` local table, `count = count + 1` + 10k blowup, `insert+remove` + 10k blowup,
  // AND string literal `"/*SPLAX_ENV_1:bag*/"` preserved verbatim!
  const rtMixed = new LuauWebRuntime();
  rtMixed.registerModule('mixed_self', [
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  self.i = (self.i or 0) + 1',
    '  local t = {}',
    '  for k = 1, 100 do t[k] = k end',
    '  local parts = string.split("x,y", ",")',
    '  for k = 1, 50 do parts[k + 2] = k end',
    '  ctx.log("done:" .. tostring(ctx.owner) .. ":" .. "/*SPLAX_ENV_1:bag*/")',
    'end',
    'return M',
  ].join('\n'));
  const mixedEnts = Array.from({ length: 32 }, (_, i) => ({ id: i + 1, active: true, script_path: 'mixed_self' }));
  const mixedReq = JSON.stringify({
    phase: 'frame', dt: 0.016, sim_time: 0, entities: mixedEnts,
    extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
  });
  // Step 1 initializes `self.i`, Step 2+ is steady-state: ALL 32 entities must complete with 0 errors!
  for (let s = 0; s < 3; s++) {
    const sc0 = rtMixed.heapScanCount;
    const out = JSON.parse(rtMixed.stepJson(mixedReq));
    assert.equal(out.logs.some((l) => l.level === 'error'), false, `R5-02: mixed step ${s} errors: ${JSON.stringify(out.logs.filter((l) => l.level === 'error'))}`);
    assert.equal(out.logs.filter((l) => l.message.endsWith(':/*SPLAX_ENV_1:bag*/')).length, 32, 'R5-02/R5-06: all 32 entities must reach end with literal marker intact');
    if (s >= 1) {
      assert.equal(rtMixed.heapScanCount - sc0, 0, `R5-02/R5-05: steady-state mixed scalar+local must run 0 scans, got ${rtMixed.heapScanCount - sc0}`);
    }
  }

  // R5-05: 64 entities doing `count = count + 1` + 10k local blowup -> 0 scans;
  // 64 entities doing `table.insert(p,1)` + `table.remove(p)` + 10k local blowup -> 1 scan total (NOT 65!)
  const rtCntOnly = new LuauWebRuntime();
  rtCntOnly.registerModule('cnt_only_10k', [
    'local count = 0',
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  count = count + 1',
    '  local t = {}',
    '  for i = 1, 10000 do t[i] = i end',
    'end',
    'return M',
  ].join('\n'));
  const cntOnlyEnts = Array.from({ length: 64 }, (_, i) => ({ id: i + 1, active: true, script_path: 'cnt_only_10k' }));
  const cntOnlyReq = JSON.stringify({
    phase: 'frame', dt: 0.016, sim_time: 0, entities: cntOnlyEnts,
    extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
  });
  rtCntOnly.stepJson(cntOnlyReq); // warmup
  const cntOnlyScans0 = rtCntOnly.heapScanCount;
  const cntOnlyOut = JSON.parse(rtCntOnly.stepJson(cntOnlyReq));
  assert.equal(cntOnlyOut.logs.filter((l) => l.level === 'error').length, 64);
  assert.equal(rtCntOnly.heapScanCount - cntOnlyScans0, 0, `R5-05: scalar counter + 10k blowup must run 0 scans, got ${rtCntOnly.heapScanCount - cntOnlyScans0}`);

  const rtCnt = new LuauWebRuntime();
  rtCnt.registerModule('cnt_10k', [
    'local count = 0',
    'local p = {}',
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  count = count + 1',
    '  table.insert(p, 1)',
    '  table.remove(p)',
    '  local t = {}',
    '  for i = 1, 10000 do t[i] = i end',
    'end',
    'return M',
  ].join('\n'));
  const cntEnts = Array.from({ length: 64 }, (_, i) => ({ id: i + 1, active: true, script_path: 'cnt_10k' }));
  const cntReq = JSON.stringify({
    phase: 'frame', dt: 0.016, sim_time: 0, entities: cntEnts,
    extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
  });
  rtCnt.stepJson(cntReq); // warmup
  const cntScans0 = rtCnt.heapScanCount;
  const cntOut = JSON.parse(rtCnt.stepJson(cntReq));
  assert.equal(cntOut.logs.filter((l) => l.level === 'error').length, 64);
  assert.equal(rtCnt.heapScanCount - cntScans0, 1, `R5-05: counter + primitive insert/remove + 10k blowup must run at most 1 unified finishStep scan, got ${rtCnt.heapScanCount - cntScans0}`);

  // R6-01: Module-level generic `for _, history in ipairs({{}}) do count = function() ... end end` MUST hit 65536!
  const rtModFor = new LuauWebRuntime();
  rtModFor.registerModule('mod_for_cap', [
    'local count',
    'for _, history in ipairs({ {} }) do',
    '  count = function()',
    '    local base = #history',
    '    for i = 1, 100 do history[base + i] = i end',
    '    return #history',
    '  end',
    'end',
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  count()',
    'end',
    'return M',
  ].join('\n'));
  let hitModFor = false;
  for (let s = 0; s < 20; s++) {
    const out = JSON.parse(rtModFor.stepJson(JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: s * 0.016,
      entities: [{ id: 1, active: true, script_path: 'mod_for_cap' }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    })));
    if (out.logs.some((l) => l.level === 'error' && l.message.includes('memory budget exceeded'))) {
      hitModFor = true;
      break;
    }
  }
  assert.ok(hitModFor, 'R6-01: module-level generic-for captured table must hit 65536 memory limit');

  // R6-02: Repeated `self.once = nil` MUST delete key once and NEVER double-credit budget!
  const rtNil = new LuauWebRuntime();
  rtNil.registerModule('nil_repeat', [
    'local bag = {}',
    'local step_n = 0',
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  step_n = step_n + 1',
    '  if step_n == 1 then',
    '    for i = 1, 1000 do bag[i] = i end',
    '    self.once = 1',
    '  elseif step_n <= 20 then',
    '    self.once = nil',
    '  else',
    '    local tmp = {}',
    '    for i = 1, 30 do tmp[i] = i end',
    '    ctx.log("unexpected_ok")',
    '  end',
    'end',
    'return M',
  ].join('\n'));
  for (let s = 1; s <= 20; s++) {
    const out = JSON.parse(rtNil.stepJson(JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: s * 0.016,
      entities: [{ id: 1, active: true, script_path: 'nil_repeat' }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    })));
    assert.equal(out.logs.some((l) => l.level === 'error'), false);
  }
  assert.equal(rtNil.liveHeapBytes, rtNil._measureReachableHeap(), 'R6-02: cached liveHeapBytes must match exact reachable heap after repeated nil');
  const nil21 = JSON.parse(rtNil.stepJson(JSON.stringify({
    phase: 'frame', dt: 0.016, sim_time: 21 * 0.016,
    entities: [{ id: 1, active: true, script_path: 'nil_repeat' }],
    extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
  })));
  assert.ok(nil21.logs.some((l) => l.level === 'error' && l.message.includes('memory budget exceeded')), 'R6-02: repeated nil must not grant phantom headroom');

  // R6-03: Replacing persistent `bag = {}`, filling 600 items, then allocating 100-item temp table (~45 KiB < 64 KiB) MUST succeed!
  const rtMix600 = new LuauWebRuntime();
  rtMix600.registerModule('mix_600', [
    'local bag = {}',
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  bag = {}',
    '  for i = 1, 600 do bag[i] = i end',
    '  local tmp = {}',
    '  for i = 1, 100 do tmp[i] = i end',
    '  ctx.log("mix_ok:" .. tostring(#bag) .. ":" .. tostring(#tmp))',
    'end',
    'return M',
  ].join('\n'));
  for (let s = 1; s <= 5; s++) {
    const out = JSON.parse(rtMix600.stepJson(JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: s * 0.016,
      entities: [{ id: 1, active: true, script_path: 'mix_600' }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    })));
    assert.equal(out.logs.some((l) => l.level === 'error'), false, `R6-03: step ${s} failed: ${JSON.stringify(out.logs)}`);
    assert.ok(out.logs.some((l) => l.message === 'mix_ok:600:100'));
  }

  // R6-04: Dead sibling helper `build` capturing `scratch` must NOT pin `scratch` on surviving `reader`!
  const rtSib = new LuauWebRuntime();
  rtSib.registerModule('sibling_closure', [
    'local function make_with_helper()',
    '  local scratch = {}',
    '  local function build()',
    '    for i = 1, 1000 do scratch[i] = i end',
    '  end',
    '  build()',
    '  local n = #scratch',
    '  return function() return n end',
    'end',
    'local reader = make_with_helper()',
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  local tmp = {}',
    '  for i = 1, 20 do tmp[i] = i end',
    '  ctx.log("sib=" .. tostring(reader()) .. ":" .. tostring(#tmp))',
    'end',
    'return M',
  ].join('\n'));
  for (let s = 1; s <= 4; s++) {
    const out = JSON.parse(rtSib.stepJson(JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: s * 0.016,
      entities: [{ id: 1, active: true, script_path: 'sibling_closure' }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    })));
    assert.equal(out.logs.some((l) => l.level === 'error'), false, `R6-04: step ${s} failed: ${JSON.stringify(out.logs)}`);
    assert.ok(out.logs.some((l) => l.message === 'sib=1000:20'));
  }
  assert.ok(rtSib.liveHeapBytes < 2048, `R6-04: dead sibling scratch must not inflate liveHeapBytes (${rtSib.liveHeapBytes})`);

  // R6-05: 256 entities rotating `bag = {}; for i=1,100 do bag[i]=i end` under 64 KiB MUST complete 256/256 with 1 scan/step!
  const rtRot = new LuauWebRuntime();
  rtRot.registerModule('rotate_bag', [
    'local bag = {}',
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  bag = {}',
    '  for i = 1, 100 do bag[i] = i end',
    '  ctx.log("rot:" .. tostring(ctx.owner))',
    'end',
    'return M',
  ].join('\n'));
  const rotEnts = Array.from({ length: 256 }, (_, i) => ({ id: i + 1, active: true, script_path: 'rotate_bag' }));
  const rotReq = JSON.stringify({
    phase: 'frame', dt: 0.016, sim_time: 0, entities: rotEnts,
    extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
  });
  rtRot.stepJson(rotReq); // warmup
  const rotScans0 = rtRot.heapScanCount;
  const rotOut = JSON.parse(rtRot.stepJson(rotReq));
  assert.equal(rotOut.logs.some((l) => l.level === 'error'), false, `R6-05: rotate_bag errors: ${JSON.stringify(rotOut.logs.filter((l) => l.level === 'error').slice(0, 5))}`);
  assert.equal(rotOut.logs.filter((l) => l.message.startsWith('rot:')).length, 256, 'R6-05: all 256 entities must complete');
  assert.equal(rtRot.heapScanCount - rotScans0, 1, `R6-05: 256-entity bag rotation must perform 1 unified finishStep scan, got ${rtRot.heapScanCount - rotScans0}`);

  // R6-06: Block-local shadowing `do local bag = bag ... end` (no TDZ!) AND `repeat local done = true until done` + `continue`!
  const rtLex = new LuauWebRuntime();
  rtLex.registerModule('lex_sem', [
    'local bag = 41',
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  local sum = 0',
    '  do',
    '    local bag = bag + 1',
    '    sum = bag',
    '  end',
    '  local iters = 0',
    '  repeat',
    '    iters = iters + 1',
    '    local done = (iters >= 3)',
    '    if iters == 2 then continue end',
    '  until done',
    '  ctx.log("lex=" .. tostring(sum) .. ":" .. tostring(bag) .. ":" .. tostring(iters))',
    'end',
    'return M',
  ].join('\n'));
  const lexOut = JSON.parse(rtLex.stepJson(JSON.stringify({
    phase: 'frame', dt: 0.016, sim_time: 0, entities: [{ id: 1, active: true, script_path: 'lex_sem' }],
  })));
  assert.equal(lexOut.logs.some((l) => l.level === 'error'), false, `R6-06 errors: ${JSON.stringify(lexOut.logs)}`);
  assert.ok(lexOut.logs.some((l) => l.message === 'lex=42:41:3'), `R6-06 output mismatch: ${JSON.stringify(lexOut.logs)}`);

  // R7-01: Callback held ONLY by `ctx.bus.on` (after installer cleared) MUST be counted as a live root!
  const rtBus = new LuauWebRuntime();
  rtBus.registerModule('bus_cap', [
    'local install',
    'do',
    '  local history = {}',
    '  install = function(ctx)',
    '    ctx.bus.on("ping", function()',
    '      local base = #history',
    '      for i = 1, 100 do history[base + i] = i end',
    '    end)',
    '  end',
    'end',
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  if install then',
    '    install(ctx)',
    '    install = nil',
    '  end',
    '  ctx.bus.emit("ping", {})',
    'end',
    'return M',
  ].join('\n'));
  let hitBusCap = false;
  for (let s = 0; s < 20; s++) {
    const out = JSON.parse(rtBus.stepJson(JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: s * 0.016,
      entities: [{ id: 1, active: true, script_path: 'bus_cap' }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    })));
    if (out.logs.some((l) => l.level === 'error' && l.message.includes('memory budget exceeded'))) {
      hitBusCap = true;
      break;
    }
  }
  assert.ok(hitBusCap, 'R7-01: closure retained only by ctx.bus.on must hit 65536 memory budget');
  rtBus.reset(true, 1);
  assert.ok(rtBus.liveHeapBytes < 2048, `R7-01: reset(true) must drop non-persistent bus listeners (${rtBus.liveHeapBytes})`);

  // R7-02: Overlapping wrap (`bag = { inner = bag }`), selfwrap (`self.x = { inner = self.x }`),
  // and unwrap (`bag = bag.child`) MUST NOT prematurely credit live child bytes!
  for (const [name, src] of [
    ['wrap', [
      'local bag = {}',
      'local step_n = 0',
      'local M = {}',
      'function M.on_frame(ctx, self, dt)',
      '  step_n = step_n + 1',
      '  if step_n == 1 then',
      '    for i = 1, 900 do bag[i] = i end',
      '  else',
      '    bag = { inner = bag }',
      '    for i = 1, 200 do bag[i] = i end',
      '  end',
      'end',
      'return M',
    ].join('\n')],
    ['selfwrap', [
      'local M = {}',
      'function M.on_frame(ctx, self, dt)',
      '  if not self.x then',
      '    self.x = {}',
      '    for i = 1, 900 do self.x[i] = i end',
      '  else',
      '    self.x = { inner = self.x }',
      '    for i = 1, 200 do self.x[i] = i end',
      '  end',
      'end',
      'return M',
    ].join('\n')],
    ['unwrap', [
      'local bag = {}',
      'local step_n = 0',
      'local M = {}',
      'function M.on_frame(ctx, self, dt)',
      '  step_n = step_n + 1',
      '  if step_n == 1 then',
      '    local c = {}',
      '    for i = 1, 900 do c[i] = i end',
      '    bag = { child = c }',
      '  else',
      '    bag = bag.child',
      '    for i = 901, 1100 do bag[i] = i end',
      '  end',
      'end',
      'return M',
    ].join('\n')],
  ]) {
    const rtOv = new LuauWebRuntime();
    rtOv.registerModule(name, src);
    const req = JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: 0,
      entities: [{ id: 1, active: true, script_path: name }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    });
    const o1 = JSON.parse(rtOv.stepJson(req));
    assert.equal(o1.logs.some((l) => l.level === 'error'), false, `R7-02 ${name} step 1 failed`);
    const o2 = JSON.parse(rtOv.stepJson(req));
    assert.ok(
      o2.logs.some((l) => l.level === 'error' && l.message.includes('memory budget exceeded')),
      `R7-02 ${name}: overlapping replacement must NOT bypass 65536 budget (live=${rtOv.liveHeapBytes})`,
    );
  }

  // R7-03: 128 entities rotating via `table.clear(bag)`, self-cycle (`t.self = t`), or closure capture
  // MUST all complete 128/128 with 0 errors and 1 scan/step!
  for (const [label, src] of [
    ['clear128', [
      'local bag = {}',
      'local M = {}',
      'function M.on_frame(ctx, self, dt)',
      '  table.clear(bag)',
      '  for i = 1, 100 do bag[i] = i end',
      '  ctx.log("ok:" .. tostring(ctx.owner))',
      'end',
      'return M',
    ].join('\n')],
    ['cycle128', [
      'local bag = {}',
      'local M = {}',
      'function M.on_frame(ctx, self, dt)',
      '  local t = {}',
      '  t.self = t',
      '  for i = 1, 100 do t[i] = i end',
      '  bag = t',
      '  ctx.log("ok:" .. tostring(ctx.owner))',
      'end',
      'return M',
    ].join('\n')],
    ['closure128', [
      'local fn = nil',
      'local M = {}',
      'function M.on_frame(ctx, self, dt)',
      '  local t = {}',
      '  for i = 1, 100 do t[i] = i end',
      '  fn = function() return #t end',
      '  ctx.log("ok:" .. tostring(ctx.owner))',
      'end',
      'return M',
    ].join('\n')],
  ]) {
    const rtFb = new LuauWebRuntime();
    rtFb.registerModule(label, src);
    const ents128 = Array.from({ length: 128 }, (_, i) => ({ id: i + 1, active: true, script_path: label }));
    const req128 = JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: 0, entities: ents128,
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    });
    rtFb.stepJson(req128); // warmup
    for (let s = 0; s < 2; s++) {
      const sc0 = rtFb.heapScanCount;
      const out = JSON.parse(rtFb.stepJson(req128));
      assert.equal(out.logs.some((l) => l.level === 'error'), false, `R7-03 ${label} errors: ${JSON.stringify(out.logs.filter((l) => l.level === 'error').slice(0, 3))}`);
      assert.equal(out.logs.filter((l) => l.message.startsWith('ok:')).length, 128, `R7-03 ${label} must complete 128/128`);
      assert.equal(rtFb.heapScanCount - sc0, 1, `R7-03 ${label} must perform 1 unified scan, got ${rtFb.heapScanCount - sc0}`);
    }
  }

  // R7-04: Compiler-generated `$`-prefixed shadow names NEVER collide with user `_bag0` identifiers!
  const rtCol = new LuauWebRuntime();
  rtCol.registerModule('no_collision', [
    'local bag = 41',
    'local _bag0 = 99',
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  local out1, out2',
    '  do',
    '    local bag = 42',
    '    out1 = _bag0',
    '  end',
    '  do',
    '    local _bag0 = 77',
    '    local bag = 43',
    '    out2 = _bag0',
    '  end',
    '  ctx.log("col=" .. tostring(out1) .. ":" .. tostring(out2) .. ":" .. tostring(bag))',
    'end',
    'return M',
  ].join('\n'));
  const colOut = JSON.parse(rtCol.stepJson(JSON.stringify({
    phase: 'frame', dt: 0.016, sim_time: 0, entities: [{ id: 1, active: true, script_path: 'no_collision' }],
  })));
  assert.equal(colOut.logs.some((l) => l.level === 'error'), false, `R7-04 errors: ${JSON.stringify(colOut.logs)}`);
  assert.ok(colOut.logs.some((l) => l.message === 'col=99:77:41'), `R7-04 mismatch: ${JSON.stringify(colOut.logs)}`);

  // R8-01: Two closures sharing a mutable upvalue (`fill` + `append`, both direct & via `ctx.bus.on`):
  // rebinding `history = {}`, then releasing `fill = nil` MUST keep `history` fully charged!
  for (const useBus of [false, true]) {
    const rtCell = new LuauWebRuntime();
    rtCell.registerModule('shared_cell', [
      'local function make_pair()',
      '  local history = {}',
      '  local function fill()',
      '    history = {}',
      '    for i = 1, 900 do history[i] = i end',
      '  end',
      '  local function append()',
      '    local base = #history',
      '    for i = 1, 200 do history[base + i] = i end',
      '    return #history',
      '  end',
      '  return fill, append',
      'end',
      'local fill, append = make_pair()',
      'local step_n = 0',
      'local M = {}',
      'function M.on_frame(ctx, self, dt)',
      '  step_n = step_n + 1',
      '  if step_n == 1 then',
      useBus ? '    ctx.bus.on("go", append); append = nil' : '',
      '    fill()',
      '  else',
      '    fill = nil',
      useBus ? '    ctx.bus.emit("go", {})' : '    append()',
      '  end',
      'end',
      'return M',
    ].join('\n'));
    const req = JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: 0,
      entities: [{ id: 1, active: true, script_path: 'shared_cell' }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    });
    const o1 = JSON.parse(rtCell.stepJson(req));
    assert.equal(o1.logs.some((l) => l.level === 'error'), false, `R8-01(bus=${useBus}) step 1 failed`);
    const o2 = JSON.parse(rtCell.stepJson(req));
    assert.ok(
      o2.logs.some((l) => l.level === 'error' && l.message.includes('memory budget exceeded')),
      `R8-01(bus=${useBus}): releasing 1 of 2 closures sharing mutable upvalue must NOT free live table! logs=${JSON.stringify(o2.logs)}`,
    );
  }

  // R8-02: Reviving a detached 0-ref 900-item table MUST NOT deduct unrelated 100-item `tempBytes` (both orders reject!)
  for (const tempFirst of [false, true]) {
    const rtRev = new LuauWebRuntime();
    rtRev.registerModule('revive_order', [
      'local bag = {}',
      'local step_n = 0',
      'local M = {}',
      'function M.on_frame(ctx, self, dt)',
      '  step_n = step_n + 1',
      '  if step_n == 1 then',
      '    for i = 1, 900 do bag[i] = i end',
      '  else',
      '    local t = bag',
      '    bag = nil',
      tempFirst
        ? '    local tmp = {}\n    for i = 1, 100 do tmp[i] = i end\n    bag = t'
        : '    bag = t\n    local tmp = {}\n    for i = 1, 100 do tmp[i] = i end',
      '    for i = 901, 960 do bag[i] = i end',
      '    ctx.log("both=" .. tostring(#tmp) .. ":" .. tostring(#bag))',
      '  end',
      'end',
      'return M',
    ].join('\n'));
    const req = JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: 0,
      entities: [{ id: 1, active: true, script_path: 'revive_order' }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    });
    const o1 = JSON.parse(rtRev.stepJson(req));
    assert.equal(o1.logs.some((l) => l.level === 'error'), false);
    const o2 = JSON.parse(rtRev.stepJson(req));
    assert.ok(
      o2.logs.some((l) => l.level === 'error' && l.message.includes('memory budget exceeded')),
      `R8-02(tempFirst=${tempFirst}): reviving old table must NOT wipe tempBytes! logs=${JSON.stringify(o2.logs)}`,
    );
  }

  // R8-03: Exactly 256 unique cyclic nodes WITH duplicate alias edge (`root.alias = root.child`) across 32 entities
  // MUST complete 32/32 with 0 errors and 1 unified scan per step!
  const rt256 = new LuauWebRuntime();
  rt256.registerModule('cycle_256_alias', [
    'local bag = nil',
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  bag = nil',
    '  local root = {}',
    '  local cur = root',
    '  for i = 2, 256 do',
    '    local nxt = {}',
    '    cur.child = nxt',
    '    cur = nxt',
    '  end',
    '  cur.child = root',
    '  root.alias = root.child',
    '  bag = root',
    '  ctx.log("c256:" .. tostring(ctx.owner))',
    'end',
    'return M',
  ].join('\n'));
  const ents32 = Array.from({ length: 32 }, (_, i) => ({ id: i + 1, active: true, script_path: 'cycle_256_alias' }));
  const req256 = JSON.stringify({
    phase: 'frame', dt: 0.016, sim_time: 0, entities: ents32,
    extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
  });
  rt256.stepJson(req256); // warmup
  const sc256 = rt256.heapScanCount;
  const out256 = JSON.parse(rt256.stepJson(req256));
  assert.equal(out256.logs.some((l) => l.level === 'error'), false, `R8-03 errors: ${JSON.stringify(out256.logs.filter((l) => l.level === 'error').slice(0, 3))}`);
  assert.equal(out256.logs.filter((l) => l.message.startsWith('c256:')).length, 32, 'R8-03: all 32 entities must complete');
  assert.equal(rt256.heapScanCount - sc256, 1, `R8-03: 256-node cyclic alias must run 1 unified scan, got ${rt256.heapScanCount - sc256}`);

  // R9-01: Rejected over-budget revival MUST roll back atomically across module var, existing self field,
  // shared upvalue cell, and missing self field — next frame MUST read original value and liveHeap <= 65536!
  for (const [kind, src, expectedRead] of [
    ['modvar', [
      'local bag = {}',
      'local step_n = 0',
      'local M = {}',
      'function M.on_frame(ctx, self, dt)',
      '  step_n = step_n + 1',
      '  if step_n == 1 then',
      '    for i = 1, 900 do bag[i] = i end',
      '  elseif step_n == 2 then',
      '    local t = bag',
      '    bag = nil',
      '    self.side = {}',
      '    for i = 1, 200 do self.side[i] = i end',
      '    bag = t',
      '  else',
      '    ctx.log("read=" .. tostring(bag == nil and "nil" or #bag))',
      '  end',
      'end',
      'return M',
    ].join('\n'), 'read=nil'],
    ['existing_field', [
      'local step_n = 0',
      'local M = {}',
      'function M.on_frame(ctx, self, dt)',
      '  step_n = step_n + 1',
      '  if step_n == 1 then',
      '    self.x = {}',
      '    for i = 1, 900 do self.x[i] = i end',
      '  elseif step_n == 2 then',
      '    local t = self.x',
      '    self.x = 1',
      '    self.side = {}',
      '    for i = 1, 200 do self.side[i] = i end',
      '    self.x = t',
      '  else',
      '    ctx.log("read=" .. tostring(type(self.x) == "table" and #self.x or self.x))',
      '  end',
      'end',
      'return M',
    ].join('\n'), 'read=1'],
    ['shared_cell', [
      'local function make_box()',
      '  local holder = {}',
      '  local function get() return holder end',
      '  local function set(v) holder = v end',
      '  return get, set',
      'end',
      'local get, set = make_box()',
      'local step_n = 0',
      'local M = {}',
      'function M.on_frame(ctx, self, dt)',
      '  step_n = step_n + 1',
      '  if step_n == 1 then',
      '    local h = get()',
      '    for i = 1, 900 do h[i] = i end',
      '  elseif step_n == 2 then',
      '    local t = get()',
      '    set(nil)',
      '    self.side = {}',
      '    for i = 1, 200 do self.side[i] = i end',
      '    set(t)',
      '  else',
      '    local cur = get()',
      '    ctx.log("read=" .. tostring(cur == nil and "nil" or #cur))',
      '  end',
      'end',
      'return M',
    ].join('\n'), 'read=nil'],
    ['missing_field', [
      'local bag = {}',
      'local step_n = 0',
      'local M = {}',
      'function M.on_frame(ctx, self, dt)',
      '  step_n = step_n + 1',
      '  if step_n == 1 then',
      '    for i = 1, 900 do bag[i] = i end',
      '  elseif step_n == 2 then',
      '    local t = bag',
      '    bag = nil',
      '    self.side = {}',
      '    for i = 1, 200 do self.side[i] = i end',
      '    self.fresh_key = t',
      '  else',
      '    ctx.log("read=" .. tostring(self.fresh_key == nil and "nil" or #self.fresh_key))',
      '  end',
      'end',
      'return M',
    ].join('\n'), 'read=nil'],
  ]) {
    const rtRej = new LuauWebRuntime();
    rtRej.registerModule(`r9_rej_${kind}`, src);
    const reqRej = JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: 0,
      entities: [{ id: 1, active: true, script_path: `r9_rej_${kind}` }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    });
    const r1 = JSON.parse(rtRej.stepJson(reqRej));
    assert.equal(r1.logs.some((l) => l.level === 'error'), false, `R9-01 ${kind} step 1 failed`);
    const r2 = JSON.parse(rtRej.stepJson(reqRej));
    assert.ok(
      r2.logs.some((l) => l.level === 'error' && l.message.includes('memory budget exceeded')),
      `R9-01 ${kind} step 2 must reject over-budget revival`,
    );
    const fullHeap = rtRej._measureReachableHeap(10 * 1024 * 1024);
    assert.ok(fullHeap <= 65536, `R9-01 ${kind}: rejected write must NOT leave over-budget heap (${fullHeap})`);
    const r3 = JSON.parse(rtRej.stepJson(reqRej));
    assert.equal(r3.logs.some((l) => l.level === 'error'), false, `R9-01 ${kind} step 3 failed: ${JSON.stringify(r3.logs)}`);
    assert.ok(
      r3.logs.some((l) => l.message === expectedRead),
      `R9-01 ${kind}: step 3 must read original value '${expectedRead}', got ${JSON.stringify(r3.logs)}`,
    );
  }

  // R9-02: Reviving old string via closure/cell, standalone closure, direct string, or table field
  // MUST NOT deduct unrelated `tempBytes` (both orders reject), while fresh string.rep assignment still succeeds!
  for (const [mode, tempFirst] of [
    ['closure_in_table', true],
    ['closure_in_table', false],
    ['standalone_closure', true],
    ['direct_string', true],
    ['field_string', true],
  ]) {
    const rtStr = new LuauWebRuntime();
    let initCode;
    let bodySetup;
    let reattachCode;
    if (mode === 'closure_in_table') {
      initCode = 'local s = string.rep("a", 29000); bag = { read = function() return s end }';
      bodySetup = 'local t = bag; bag = nil';
      reattachCode = 'bag = t';
    } else if (mode === 'standalone_closure') {
      initCode = 'local s = string.rep("a", 29000); bag = function() return s end';
      bodySetup = 'local t = bag; bag = nil';
      reattachCode = 'bag = t';
    } else if (mode === 'direct_string') {
      initCode = 'bag = string.rep("a", 29000)';
      bodySetup = 'local t = bag; bag = nil';
      reattachCode = 'bag = t';
    } else {
      initCode = 'bag = { s = string.rep("a", 29000) }';
      bodySetup = 'local t = bag; bag = nil';
      reattachCode = 'bag = t';
    }
    rtStr.registerModule(`r9_str_${mode}_${tempFirst}`, [
      'local bag = nil',
      'local step_n = 0',
      'local M = {}',
      'function M.on_frame(ctx, self, dt)',
      '  step_n = step_n + 1',
      '  if step_n == 1 then',
      `    ${initCode}`,
      '  else',
      `    ${bodySetup}`,
      tempFirst
        ? `    local tmp = {}\n    for i = 1, 100 do tmp[i] = i end\n    ${reattachCode}`
        : `    ${reattachCode}\n    local tmp = {}\n    for i = 1, 100 do tmp[i] = i end`,
      '    for i = 101, 160 do tmp[i] = i end',
      '    ctx.log("leaked=" .. tostring(#tmp))',
      '  end',
      'end',
      'return M',
    ].join('\n'));
    const reqStr = JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: 0,
      entities: [{ id: 1, active: true, script_path: `r9_str_${mode}_${tempFirst}` }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    });
    const s1 = JSON.parse(rtStr.stepJson(reqStr));
    assert.equal(s1.logs.some((l) => l.level === 'error'), false, `R9-02 ${mode}(${tempFirst}) step 1 failed: ${JSON.stringify(s1.logs)}`);
    const s2 = JSON.parse(rtStr.stepJson(reqStr));
    assert.ok(
      s2.logs.some((l) => l.level === 'error' && l.message.includes('memory budget exceeded')),
      `R9-02 ${mode}(tempFirst=${tempFirst}): revived string must NOT wipe unrelated tempBytes! logs=${JSON.stringify(s2.logs)}`,
    );
  }

  // R9-03: Direct replacement of 200-item persistent root/field/cell with revived 900-item table
  // MUST settle on net delta (58192 <= 65536) and succeed identically to `root = nil; root = t`!
  for (const [kind, src] of [
    ['swap_modvar', [
      'local bag = {}',
      'local step_n = 0',
      'local M = {}',
      'function M.on_frame(ctx, self, dt)',
      '  step_n = step_n + 1',
      '  if step_n == 1 then',
      '    for i = 1, 900 do bag[i] = i end',
      '  elseif step_n == 2 then',
      '    local t = bag',
      '    bag = {}',
      '    for i = 1, 200 do bag[i] = i end',
      '    bag = t',
      '    ctx.log("swapped=" .. tostring(#bag))',
      '  else',
      '    ctx.log("next=" .. tostring(#bag))',
      '  end',
      'end',
      'return M',
    ].join('\n')],
    ['swap_field', [
      'local step_n = 0',
      'local M = {}',
      'function M.on_frame(ctx, self, dt)',
      '  step_n = step_n + 1',
      '  if step_n == 1 then',
      '    self.x = {}',
      '    for i = 1, 900 do self.x[i] = i end',
      '  elseif step_n == 2 then',
      '    local t = self.x',
      '    self.x = {}',
      '    for i = 1, 200 do self.x[i] = i end',
      '    self.x = t',
      '    ctx.log("swapped=" .. tostring(#self.x))',
      '  else',
      '    ctx.log("next=" .. tostring(#self.x))',
      '  end',
      'end',
      'return M',
    ].join('\n')],
    ['swap_cell', [
      'local function make_box()',
      '  local holder = {}',
      '  return function() return holder end, function(v) holder = v end',
      'end',
      'local get, set = make_box()',
      'local step_n = 0',
      'local M = {}',
      'function M.on_frame(ctx, self, dt)',
      '  step_n = step_n + 1',
      '  if step_n == 1 then',
      '    local h = get()',
      '    for i = 1, 900 do h[i] = i end',
      '  elseif step_n == 2 then',
      '    local t = get()',
      '    set({})',
      '    local cur = get()',
      '    for i = 1, 200 do cur[i] = i end',
      '    set(t)',
      '    ctx.log("swapped=" .. tostring(#get()))',
      '  else',
      '    ctx.log("next=" .. tostring(#get()))',
      '  end',
      'end',
      'return M',
    ].join('\n')],
  ]) {
    const rtSwap = new LuauWebRuntime();
    rtSwap.registerModule(`r9_${kind}`, src);
    const reqSwap = JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: 0,
      entities: [{ id: 1, active: true, script_path: `r9_${kind}` }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    });
    const w1 = JSON.parse(rtSwap.stepJson(reqSwap));
    assert.equal(w1.logs.some((l) => l.level === 'error'), false, `R9-03 ${kind} step 1 failed`);
    const w2 = JSON.parse(rtSwap.stepJson(reqSwap));
    assert.equal(w2.logs.some((l) => l.level === 'error'), false, `R9-03 ${kind} step 2 must succeed on net delta: ${JSON.stringify(w2.logs)}`);
    assert.ok(w2.logs.some((l) => l.message === 'swapped=900'), `R9-03 ${kind} step 2 mismatch: ${JSON.stringify(w2.logs)}`);
    const fullHeap = rtSwap._measureReachableHeap(10 * 1024 * 1024);
    assert.ok(fullHeap <= 65536, `R9-03 ${kind}: final heap must be <= 65536, got ${fullHeap}`);
    const w3 = JSON.parse(rtSwap.stepJson(reqSwap));
    assert.ok(w3.logs.some((l) => l.message === 'next=900'), `R9-03 ${kind} step 3 mismatch: ${JSON.stringify(w3.logs)}`);
  }

  // R9-01/03 bonus: pcall rollback -> free -> retry, table.insert/ctx.bus.on rollback, and hybrid overlap+revival rollback!
  const rtAtom = new LuauWebRuntime();
  rtAtom.registerModule('r9_atom', [
    'local bag = {}',
    'local step_n = 0',
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  step_n = step_n + 1',
    '  if step_n == 1 then',
    '    self.list = {}',
    '    for i = 1, 900 do bag[i] = i end',
    '  elseif step_n == 2 then',
    '    local t = bag',
    '    bag = nil',
    '    self.side = {}',
    '    for i = 1, 200 do self.side[i] = i end',
    '    local ok1 = pcall(function() table.insert(self.list, t) end)',
    '    local ok2 = pcall(function() ctx.bus.on("e", function() return #t end) end)',
    '    local ok3 = pcall(function() self.side = { old = self.side, rev = t } end)',
    '    self.side = nil',
    '    bag = t',
    '    ctx.log("atom=" .. tostring(ok1) .. ":" .. tostring(ok2) .. ":" .. tostring(ok3) .. ":" .. tostring(#self.list) .. ":" .. tostring(#bag))',
    '  else',
    '    bag = nil',
    '    ctx.log("cleared")',
    '  end',
    'end',
    'return M',
  ].join('\n'));
  const reqAtom = JSON.stringify({
    phase: 'frame', dt: 0.016, sim_time: 0,
    entities: [{ id: 1, active: true, script_path: 'r9_atom' }],
    extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
  });
  assert.equal(JSON.parse(rtAtom.stepJson(reqAtom)).logs.length, 0);
  const a2 = JSON.parse(rtAtom.stepJson(reqAtom));
  assert.deepEqual(a2.logs.map((l) => l.message), ['atom=false:false:false:0:900']);
  assert.equal(rtAtom.busListeners.length, 0);
  assert.ok(rtAtom._measureReachableHeap(10 * 1024 * 1024) <= 65536);
  const a3 = JSON.parse(rtAtom.stepJson(reqAtom));
  assert.deepEqual(a3.logs.map((l) => l.message), ['cleared']);
  assert.ok(rtAtom._measureReachableHeap(10 * 1024 * 1024) < 2048);

  // R10-01: Unpaid bridge tables (ctx.input.mouse_pos, ctx.camera.get_basis_xz) and Vector3.new
  // MUST NEVER deduct unrelated `tempBytes` (table literal, Vector3.new, mouse_pos, get_basis_xz all reject!)
  for (const [label, expr] of [
    ['table', '{1, 2, 3}'],
    ['vector', 'Vector3.new(1, 2, 3)'],
    ['mouse', 'ctx.input.mouse_pos()'],
    ['basis', 'ctx.camera.get_basis_xz()'],
  ]) {
    const rtVec = new LuauWebRuntime();
    rtVec.registerModule(`r10_vec_${label}`, [
      'local bag = {}',
      'local M = {}',
      'function M.on_frame(ctx, self, dt)',
      '  if not self.init then',
      '    self.init = true',
      '  else',
      '    local v = {}',
      '    for i = 1, 500 do v[i] = i end',
      `    for i = 1, 150 do bag[i] = ${expr} end`,
      '    ctx.log("leaked=" .. tostring(#v) .. ":" .. tostring(#bag))',
      '  end',
      'end',
      'return M',
    ].join('\n'));
    const reqVec = JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: 0,
      entities: [{ id: 1, active: true, script_path: `r10_vec_${label}` }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    });
    assert.equal(JSON.parse(rtVec.stepJson(reqVec)).logs.length, 0);
    const v2 = JSON.parse(rtVec.stepJson(reqVec));
    assert.ok(
      v2.logs.some((l) => l.level === 'error' && l.message.includes('memory budget exceeded')),
      `R10-01 ${label}: must NOT deduct unrelated tempBytes! logs=${JSON.stringify(v2.logs)}`,
    );
  }

  // R10-02: Failed multi-root module load MUST roll back ALL earlier root refcounts so owner's net swap succeeds!
  const rtMod = new LuauWebRuntime();
  rtMod.registerModule('owner', [
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  if not M.data then',
    '    M.data = {}',
    '    for i = 1, 900 do M.data[i] = i end',
    '  elseif self.swap then',
    `    M.data = "${'y'.repeat(5000)}"`,
    '    ctx.log("swapped=" .. tostring(#M.data))',
    '  else',
    '    self.swap = true',
    '  end',
    'end',
    'return M',
  ].join('\n'));
  rtMod.registerModule('bad_mod', `local copy = require("owner").data\nlocal oversized = "${'x'.repeat(5000)}"\nreturn {}`);
  const modStep = (withBad) => JSON.parse(rtMod.stepJson(JSON.stringify({
    phase: 'frame', dt: 0.016, sim_time: 0,
    entities: withBad
      ? [{ id: 1, active: true, script_path: 'owner' }, { id: 2, active: true, script_path: 'bad_mod' }]
      : [{ id: 1, active: true, script_path: 'owner' }],
    extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
  })));
  assert.equal(modStep(false).logs.length, 0);
  const badStep = modStep(true);
  assert.ok(badStep.logs.some((l) => l.level === 'error' && l.message.includes('memory budget exceeded')));
  assert.equal(rtMod.loadedModules.has('bad_mod'), false);
  const ownerStep = modStep(false);
  assert.deepEqual(ownerStep.logs.map((l) => l.message), ['swapped=5000'], `R10-02: leaked refcount blocked owner swap: ${JSON.stringify(ownerStep.logs)}`);

  // R10-03: Detached old table edited with fresh string.rep / 600 numeric keys / 600 table.insert
  // MUST NOT double-charge paid temp bytes on reattach, while STILL preserving R9-02 against unrelated temp!
  for (const [label, init, body, expected] of [
    ['detach_str', 'local bag = {}', 'local t = bag; bag = nil; t.s = string.rep("x", 29000); bag = t; ctx.log("ok=" .. tostring(#bag.s))', 'ok=29000'],
    ['detach_overwrite', 'local bag = { s = 0 }', 'local t = bag; bag = nil; t.s = string.rep("x", 29000); bag = t; ctx.log("ok=" .. tostring(#bag.s))', 'ok=29000'],
    ['detach_numeric', 'local bag = {}', 'local t = bag; bag = nil; for i = 1, 600 do t[i] = i end; bag = t; ctx.log("ok=" .. tostring(#bag))', 'ok=600'],
    ['detach_insert', 'local bag = {}', 'local t = bag; bag = nil; for i = 1, 600 do table.insert(t, i) end; bag = t; ctx.log("ok=" .. tostring(#bag))', 'ok=600'],
  ]) {
    const rtDet = new LuauWebRuntime();
    rtDet.registerModule(`r10_${label}`, [
      init,
      'local M = {}',
      'function M.on_frame(ctx, self, dt)',
      '  if self.phase == nil then self.phase = 1',
      `  elseif self.phase == 1 then self.phase = 2; ${body}`,
      '  end',
      'end',
      'return M',
    ].join('\n'));
    const reqDet = JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: 0,
      entities: [{ id: 1, active: true, script_path: `r10_${label}` }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    });
    assert.equal(JSON.parse(rtDet.stepJson(reqDet)).logs.length, 0);
    const d2 = JSON.parse(rtDet.stepJson(reqDet));
    assert.deepEqual(d2.logs.map((l) => l.message), [expected], `R10-03 ${label} failed: ${JSON.stringify(d2.logs)}`);
  }

  // R10-04: Replacing a cyclic child with a back-pointer to parent (`slot` or `self`) or mutual cycle
  // MUST estimate reclaimable bytes accurately while still rejecting external aliases and overlapping writes!
  for (const [label, init, hold, repl, shouldPass] of [
    ['loopBack', 'local slot = {}', 'slot.side = {}; slot.side.owner = slot; slot.side.loop = slot.side', 'slot.side = t', true],
    ['loopSelf', 'local slot = {}', 'slot.side = {}; slot.side.owner = self; slot.side.loop = slot.side', 'slot.side = t', true],
    ['mutualBack', 'local slot = {}', 'slot.side = {}; slot.side.owner = slot; slot.side.peer = { x = slot.side }', 'slot.side = t', true],
    ['holdShared', 'local slot = {}; local peer = nil', 'slot.side = {}; slot.side.owner = slot; slot.side.loop = slot.side; peer = slot.side', 'slot.side = t', false],
    ['overlapCycle', 'local slot = {}', 'slot.side = {}; slot.side.loop = slot.side', 'slot.side = { old = slot.side, rev = t }', false],
  ]) {
    const rtNet = new LuauWebRuntime();
    rtNet.registerModule(`r10_net_${label}`, [
      'local bag = {}',
      init,
      'local M = {}',
      'function M.on_frame(ctx, self, dt)',
      '  if not self.stage then',
      '    self.stage = 1',
      '    for i = 1, 900 do bag[i] = i end',
      '  elseif self.stage == 1 then',
      '    self.stage = 2',
      '    local t = bag; bag = nil',
      `    ${hold}`,
      '    for i = 1, 200 do slot.side[i] = i end',
      `    ${repl}`,
      '    ctx.log("ok")',
      '  else',
      '    ctx.log("len=" .. tostring(#slot.side))',
      '  end',
      'end',
      'return M',
    ].join('\n'));
    const reqNet = JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: 0,
      entities: [{ id: 1, active: true, script_path: `r10_net_${label}` }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    });
    assert.equal(JSON.parse(rtNet.stepJson(reqNet)).logs.length, 0);
    const n2 = JSON.parse(rtNet.stepJson(reqNet));
    const n3 = JSON.parse(rtNet.stepJson(reqNet));
    if (shouldPass) {
      assert.deepEqual(n2.logs.map((l) => l.message), ['ok'], `R10-04 ${label} must succeed: ${JSON.stringify(n2.logs)}`);
      assert.deepEqual(n3.logs.map((l) => l.message), ['len=900']);
    } else {
      assert.ok(n2.logs.some((l) => l.level === 'error' && l.message.includes('memory budget exceeded')), `R10-04 ${label} must reject`);
      assert.deepEqual(n3.logs.map((l) => l.message), ['len=200']);
    }
  }

  // R11-01: table.sort on detached old table MUST move written-key markers with sorted elements
  // (ascending, descending, duplicates) without double-charging fresh strings or forgiving old strings!
  for (const [label, sortLine, expectedNext] of [
    ['asc', 'table.sort(t)', '29000/1'],
    ['desc', 'table.sort(t, function(a, b) return a > b end)', '1/29000'],
    ['dup', 't[3] = "z"; table.sort(t)', '29000/1'],
  ]) {
    const rtSort = new LuauWebRuntime();
    rtSort.registerModule(`r11_sort_${label}`, [
      'local keep = {"z"}',
      'local M = {}',
      'function M.on_frame(ctx, self, dt)',
      '  if self.phase == nil then',
      '    self.phase = 1',
      '  elseif self.phase == 1 then',
      '    self.phase = 2',
      '    local t = keep; keep = nil',
      '    t[2] = string.rep("a", 29000)',
      `    ${sortLine}`,
      '    keep = t',
      '    ctx.log("attached")',
      '  else',
      '    ctx.log(tostring(#keep[1]) .. "/" .. tostring(#keep[2]))',
      '  end',
      'end',
      'return M',
    ].join('\n'));
    const reqSort = JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: 0,
      entities: [{ id: 1, active: true, script_path: `r11_sort_${label}` }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    });
    assert.equal(JSON.parse(rtSort.stepJson(reqSort)).logs.length, 0);
    const s2 = JSON.parse(rtSort.stepJson(reqSort));
    assert.deepEqual(s2.logs.map((l) => l.message), ['attached'], `R11-01 ${label} failed: ${JSON.stringify(s2.logs)}`);
    const s3 = JSON.parse(rtSort.stepJson(reqSort));
    assert.deepEqual(s3.logs.map((l) => l.message), [expectedNext]);
  }

  // R12-01: Leading-zero string keys ("01", "002", "003") and sparse keys (> n, e.g. 8)
  // MUST be preserved untouched by table.sort (asc/desc), table.insert, and table.remove,
  // while old big string + 100-item unrelated temp table STILL rejects on overflow!
  for (const [label, keyExpr, opLine, expectedNext] of [
    ['sort_asc_01', '"01"', 'table.sort(t)', 'az29000'],
    ['sort_asc_002', '"002"', 'table.sort(t)', 'az29000'],
    ['sort_asc_003', '"003"', 'table.sort(t)', 'az29000'],
    ['sort_desc_01', '"01"', 'table.sort(t, function(a, b) return a > b end)', 'za29000'],
    ['sort_sparse_8', '8', 'table.sort(t)', 'az29000'],
    ['insert_01', '"01"', 'table.insert(t, 1, "p")', 'pz29000'],
    ['insert_sparse_8', '8', 'table.insert(t, 1, "p")', 'pz29000'],
    ['remove_01', '"01"', 'table.remove(t, 1)', 'a_29000'],
    ['remove_sparse_8', '8', 'table.remove(t, 1)', 'a_29000'],
  ]) {
    const rtKey = new LuauWebRuntime();
    rtKey.registerModule(`r12_${label}`, [
      'local keep = {"z", "a"}',
      'local M = {}',
      'function M.on_frame(ctx, self, dt)',
      '  if not self.phase then',
      '    self.phase = 1',
      '  elseif self.phase == 1 then',
      '    self.phase = 2',
      '    local t = keep; keep = nil',
      `    t[${keyExpr}] = string.rep("x", 29000)`,
      `    ${opLine}`,
      '    keep = t',
      '    ctx.log("attached")',
      '  else',
      `    ctx.log((keep[1] or "_") .. (keep[2] or "_") .. tostring(#keep[${keyExpr}]))`,
      '  end',
      'end',
      'return M',
    ].join('\n'));
    const reqKey = JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: 0,
      entities: [{ id: 1, active: true, script_path: `r12_${label}` }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    });
    assert.equal(JSON.parse(rtKey.stepJson(reqKey)).logs.length, 0);
    const k2 = JSON.parse(rtKey.stepJson(reqKey));
    assert.deepEqual(k2.logs.map((l) => l.message), ['attached'], `R12-01 ${label} failed: ${JSON.stringify(k2.logs)}`);
    const fullHeap = rtKey._measureReachableHeap(10 * 1024 * 1024);
    assert.equal(rtKey.liveHeapBytes, fullHeap, `R12-01 ${label}: liveHeapBytes must match independent full scan`);
    const k3 = JSON.parse(rtKey.stepJson(reqKey));
    assert.deepEqual(k3.logs.map((l) => l.message), [expectedNext], `R12-01 ${label} next-frame mismatch`);
  }
  // R12-01 negative control: old big string at "01" sorted/shifted alongside 100-item temp table MUST still reject at 29500 chars!
  const rtKeyNeg = new LuauWebRuntime();
  rtKeyNeg.registerModule('r12_old01_neg', [
    'local keep = {"z", "a"}',
    'keep["01"] = string.rep("x", 29500)',
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  local t = keep; keep = nil',
    '  local v = {}; for i = 1, 100 do v[i] = i end',
    '  table.sort(t)',
    '  keep = t',
    '  ctx.log("leaked=" .. tostring(#v) .. ":" .. tostring(#keep["01"]))',
    'end',
    'return M',
  ].join('\n'));
  const negOut = JSON.parse(rtKeyNeg.stepJson(JSON.stringify({
    phase: 'frame', dt: 0.016, sim_time: 0,
    entities: [{ id: 1, active: true, script_path: 'r12_old01_neg' }],
    extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
  })));
  assert.ok(negOut.logs.some((l) => l.level === 'error' && l.message.includes('memory budget exceeded')), 'R12-01 negative control must reject');

  // R11-02: table.clone MUST NOT share internal Symbol metadata with source table — mutating/deleting
  // keys on the clone MUST NOT affect the original detached table's written-key accounting!
  for (const [label, cloneMut] of [
    ['del2', 'local c = table.clone(t); c[2] = nil'],
    ['overwrite2', 'local c = table.clone(t); c[2] = 10'],
  ]) {
    const rtClone = new LuauWebRuntime();
    rtClone.registerModule(`r11_clone_${label}`, [
      'local keep = {"z"}',
      'local M = {}',
      'function M.on_frame(ctx, self, dt)',
      '  if self.phase == nil then',
      '    self.phase = 1',
      '  elseif self.phase == 1 then',
      '    self.phase = 2',
      '    local t = keep; keep = nil',
      '    t[2] = string.rep("a", 29000)',
      `    ${cloneMut}`,
      '    keep = t',
      '    ctx.log("attached")',
      '  else',
      '    ctx.log(tostring(#keep[1]) .. "/" .. tostring(#keep[2]))',
      '  end',
      'end',
      'return M',
    ].join('\n'));
    const reqClone = JSON.stringify({
      phase: 'frame', dt: 0.016, sim_time: 0,
      entities: [{ id: 1, active: true, script_path: `r11_clone_${label}` }],
      extra: { limits: { interrupt_limit: 500000, memory_limit_bytes: 65536, max_step_ms: 200 } },
    });
    assert.equal(JSON.parse(rtClone.stepJson(reqClone)).logs.length, 0);
    const c2 = JSON.parse(rtClone.stepJson(reqClone));
    assert.deepEqual(c2.logs.map((l) => l.message), ['attached'], `R11-02 ${label} failed: ${JSON.stringify(c2.logs)}`);
    const c3 = JSON.parse(rtClone.stepJson(reqClone));
    assert.deepEqual(c3.logs.map((l) => l.message), ['1/29000']);
  }

  // R11-03 + R10 bonus: JS reserved words (`try`, `class`, `switch`, `null`, `undefined`) as Luau identifiers
  const rtKw = new LuauWebRuntime();
  rtKw.registerModule('js_reserved', [
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  local function try() local class = 40; local switch = 2; return class + switch end',
    '  local function null() local undefined = 10; local x = nil; return undefined + (x == nil and 32 or 0) end',
    '  local null_val = nil',
    '  do local null = 7; null_val = null end',
    '  ctx.log("kw=" .. tostring(try()) .. ":" .. tostring(null()) .. ":" .. tostring(null_val))',
    'end',
    'return M',
  ].join('\n'));
  const kwOut = JSON.parse(rtKw.stepJson(JSON.stringify({
    phase: 'frame', dt: 0.016, sim_time: 0,
    entities: [{ id: 1, active: true, script_path: 'js_reserved' }],
  })));
  assert.deepEqual(kwOut.logs.map((l) => l.message), ['kw=42:42:7']);
});

test('H04 + N03 + F05: exact Native signatures and 1-based nested payload arrays for on_event, on_cue, and on_trigger_*', () => {
  // H04 + F05: on_event(ctx, tag, mag, payload) goes ONLY to active ev.target (entity 1) with 1-based arrays!
  const rtEv = new LuauWebRuntime();
  rtEv.registerModule('ev_mod', [
    'local M = {}',
    'function M.on_event(ctx, tag, mag, payload)',
    '  ctx.log(tostring(ctx.owner) .. ":" .. type(tag) .. ":" .. tostring(tag) .. ":" .. type(mag) .. ":" .. type(payload) .. ":" .. tostring(payload.tags[1]) .. ":" .. tostring(payload.tags[2]) .. ":" .. tostring(payload.pos[1]))',
    'end',
    'return M',
  ].join('\n'));
  const evOut = JSON.parse(rtEv.stepJson(JSON.stringify({
    phase: 'physics_tick', dt: 0.016, sim_time: 0,
    entities: [
      { id: 1, active: true, script_path: 'ev_mod' },
      { id: 2, active: true, script_path: 'ev_mod' },
    ],
    extra: {
      gameplay_events: [
        { tag: 'contact.dispatched', target: 1, instigator: 2, magnitude: 1.5, payload: { tags: ['wet', 'ice'], pos: [10, 20, 30] } },
      ],
    },
  })));
  assert.deepEqual(
    evOut.logs.map((l) => l.message),
    ['1:string:contact.dispatched:number:table:wet:ice:10'],
  );

  // N03a + F05: on_cue(ctx, cue) sets ctx.owner = source_entity, ctx.target = target_entity, preserves cue.cue_tag & 1-based payload arrays
  const rtCue = new LuauWebRuntime();
  rtCue.registerModule('cue_mod', [
    'local M = {}',
    'function M.on_cue(ctx, cue)',
    '  ctx.log(tostring(ctx.owner) .. ":" .. tostring(ctx.target) .. ":" .. tostring(cue.cue_tag) .. ":" .. tostring(cue.payload.tags[1]) .. ":" .. tostring(cue.payload.tags[2]))',
    'end',
    'return M',
  ].join('\n'));
  const cueOut = JSON.parse(rtCue.stepJson(JSON.stringify({
    phase: 'gameplay_cue', dt: 0.016, sim_time: 0,
    entities: [
      { id: 1, active: true, script_path: 'cue_mod' },
      { id: 2, active: true, script_path: 'cue_mod' },
    ],
    extra: {
      cue_handlers: ['cue_mod'],
      cue: { tag: 'test.cue', target: 2, instigator: 1, magnitude: 1, payload: { tags: ['wet', 'ice'] } },
    },
  })));
  assert.deepEqual(cueOut.logs.map((l) => l.message), ['1:2:test.cue:wet:ice']);

  // N03b: dual-sided on_trigger_stay(ctx, counterparty, trigger_id, dt) + inactive on_trigger_exit
  const rtTrig = new LuauWebRuntime();
  rtTrig.registerModule('trig_mod', [
    'local M = {}',
    'function M.on_trigger_stay(ctx, other, id, dt)',
    '  ctx.log("stay:" .. tostring(ctx.owner) .. ":" .. type(other) .. ":" .. tostring(other) .. ":" .. tostring(id) .. ":" .. type(dt))',
    'end',
    'function M.on_trigger_exit(ctx, other, id)',
    '  ctx.log("exit:" .. tostring(ctx.owner) .. ":" .. tostring(other) .. ":" .. tostring(id))',
    'end',
    'return M',
  ].join('\n'));
  const stayOut = JSON.parse(rtTrig.stepJson(JSON.stringify({
    phase: 'trigger_events', dt: 0.016, sim_time: 0,
    entities: [
      { id: 1, active: true, script_path: 'trig_mod' },
      { id: 2, active: true, script_path: 'trig_mod' },
    ],
    extra: {
      trigger_events: [{ trigger_entity: 1, other_entity: 2, kind: 'stay', dt: 0.016 }],
    },
  })));
  assert.deepEqual(stayOut.logs.map((l) => l.message), [
    'stay:1:number:2:1:number',
    'stay:2:number:1:1:number',
  ]);

  const exitOut = JSON.parse(rtTrig.stepJson(JSON.stringify({
    phase: 'trigger_events', dt: 0.016, sim_time: 0.032,
    entities: [
      { id: 1, active: false, script_path: 'trig_mod' },
      { id: 2, active: true, script_path: 'trig_mod' },
    ],
    extra: {
      trigger_events: [{ trigger_id: 1, other_id: 2, kind: 'Exit', dt: 0 }],
    },
  })));
  assert.deepEqual(exitOut.logs.map((l) => l.message), [
    'exit:1:2:1',
    'exit:2:1:1',
  ]);
});

test('N02 + M07 + M08: set_ik_target/set_aim_target, strict mode/weight, active & on_ready self-destroy', () => {
  const rt = new LuauWebRuntime();
  rt.registerModule('anim_suite', [
    'local M = {}',
    'function M.on_ready(ctx, self)',
    '  ctx.anim.set_ik_target(1, "hand", {1, 2, 3})',
    '  ctx.anim.set_aim_target(1, "head", {4, 5, 6})',
    '  ctx.anim.set_ik_target(1, "hand", {1, 2})',
    '  local mOverride = ctx.anim.set_bone_pose(1, "hand", { pos = {1, 2, 3}, mode = "override" })',
    '  local mEmpty = ctx.anim.set_bone_pose(1, "hand", { pos = {1, 2, 3}, mode = "" })',
    '  local mBogus = ctx.anim.set_bone_pose(1, "hand", { pos = {1, 2, 3}, mode = "bogus" })',
    '  local wBool = ctx.anim.set_bone_pose(1, "hand", { pos = {1, 2, 3}, weight = true })',
    '  local wNum = ctx.anim.set_bone_pose(1, "hand", { pos = {1, 2, 3}, mode = "additive", weight = 0.5 })',
    '  ctx.log("anim=" .. tostring(mOverride) .. "," .. tostring(mEmpty) .. "," .. tostring(mBogus) .. "," .. tostring(wBool) .. "," .. tostring(wNum))',
    '  ctx.world.destroy(1)',
    'end',
    'function M.on_frame(ctx, self, dt)',
    '  ctx.log("should_not_run_after_self_destroy")',
    'end',
    'return M',
  ].join('\n'));

  const out = JSON.parse(rt.stepJson(JSON.stringify({
    phase: 'frame', dt: 0.016, sim_time: 0,
    entities: [
      { id: 1, active: true, script_path: 'anim_suite' },
      { id: 2, active: false, script_path: 'anim_suite' },
    ],
  })));
  assert.equal(out.logs.some((l) => l.level === 'error'), false, `Unexpected error logs: ${JSON.stringify(out.logs)}`);
  assert.ok(out.logs.some((l) => l.message === 'anim=true,false,false,false,true'), `Got logs: ${JSON.stringify(out.logs)}`);
  assert.equal(out.logs.some((l) => l.message === 'should_not_run_after_self_destroy'), false);
  assert.equal(out.commands.filter((c) => c.op === 'anim_set_ik_target').length, 1);
  assert.equal(out.commands.filter((c) => c.op === 'anim_set_aim_target').length, 1);
  assert.equal(out.commands.filter((c) => c.op === 'anim_set_bone_pose').length, 2);
});

test('H02 + M05 + M06: contact empty required_tags=[], Curve1D preview, [0.1,2.0] clamp, and WASM cast/preview delegation', () => {
  const rt = new LuauWebRuntime();
  rt.registerModule('contact_suite', [
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  ctx.contact.set_rule("runtime", { surface_a = "*", surface_b = "stone", kind = "footstep", required_tags = {} })',
    '  ctx.contact.unmount_matrix("engine_default")',
    '  local pCurve = ctx.contact.preview({ surface_a = "boot", surface_b = "stone", kind = "footstep", impulse = 5.0, tags = {"wet"} })',
    '  local pClamp = ctx.contact.preview({ surface_a = "boot", surface_b = "stone", kind = "footstep", impulse = 10.0, tags = {"wet"} })',
    '  local pMiss = ctx.contact.preview({ surface_a = "boot", surface_b = "stone", kind = "footstep", impulse = 5.0, tags = {} })',
    '  ctx.log("curve=" .. tostring(pCurve and pCurve.intensity) .. "," .. tostring(pCurve and pCurve.surface_switch_state) .. "," .. tostring(pClamp and pClamp.intensity) .. "," .. tostring(pMiss))',
    'end',
    'return M',
  ].join('\n'));

  const out = JSON.parse(rt.stepJson(JSON.stringify({
    phase: 'frame', dt: 0.016, sim_time: 0,
    entities: [{ id: 1, active: true, script_path: 'contact_suite' }],
    extra: {
      contact_matrix_version: 3,
      contact_layers: [
        { id: 'base', priority: 0, is_runtime: false, asset: { name: 'B', merge_mode: 'overlay', rules: [{ surface_a: '*', surface_b: 'stone', kind: 'footstep', audio_event: 'OLD' }] } },
        {
          id: 'rep', priority: 100, is_runtime: false,
          asset: {
            name: 'R', merge_mode: 'replace',
            rules: [{
              surface_a: '*', surface_b: 'stone', kind: 'footstep',
              required_tags: ['wet'],
              audio_event: 'WET_STEP',
              min_impulse: 0.0,
              max_impulse: 10.0,
              intensity_curve: { keys: [{ time: 0.0, value: 0.2, interp: 'linear' }, { time: 0.5, value: 0.8, interp: 'linear' }, { time: 1.0, value: 3.0, interp: 'linear' }] },
            }],
          },
        },
      ],
    },
  })));

  // Empty Lua table `{}` for `required_tags` MUST serialize as JSON array `[]`, NOT `{}`!
  const ruleCmd = out.commands.find((c) => c.op === 'contact_set_rule');
  assert.ok(Array.isArray(ruleCmd.rule.required_tags), `required_tags must be Array, got ${JSON.stringify(ruleCmd.rule.required_tags)}`);
  assert.deepEqual(ruleCmd.rule.required_tags, []);
  // Persistent layer unmount blocked in JS too
  assert.equal(out.commands.some((c) => c.op === 'contact_unmount_matrix'), false);
  // Offline fallback evaluates Curve1D (impulse=5 -> t=0.5 -> 0.8), capitalizes surface_switch_state ("Stone"), clamps 3.0 -> 2.0
  assert.ok(
    out.logs.some((l) => l.message === 'curve=0.8,Stone,2,nil'),
    `Unexpected curve log: ${JSON.stringify(out.logs)}`,
  );

  // F09: Offline rumble full-intensity scaling (`[0.3,0.4,2.0]` * intensity 2 -> `[0.6,0.8,1.5]`) & 0.1 denom floor
  const rtRumble = new LuauWebRuntime();
  rtRumble.registerModule('rumble_mod', [
    'local M = {}',
    'function M.on_frame(ctx, self, dt)',
    '  local p = ctx.contact.preview({ surface_a = "boot", surface_b = "stone", kind = "footstep", impulse = 10.0 })',
    '  local pTiny = ctx.contact.preview({ surface_a = "boot", surface_b = "wood", kind = "footstep", impulse = 0.05 })',
    '  ctx.log("f09=" .. tostring(p.intensity) .. ":" .. tostring(p.rumble[1]) .. ":" .. tostring(p.rumble[2]) .. ":" .. tostring(p.rumble[3]) .. ":" .. tostring(p.surface_switch_state) .. ":" .. tostring(pTiny.intensity))',
    'end',
    'return M',
  ].join('\n'));
  const rumbleOut = JSON.parse(rtRumble.stepJson(JSON.stringify({
    phase: 'frame', dt: 0.016, sim_time: 0,
    entities: [{ id: 1, active: true, script_path: 'rumble_mod' }],
    extra: {
      contact_matrix_version: 4,
      contact_layers: [{
        id: 'proj', priority: 100, is_runtime: false,
        asset: {
          name: 'P', merge_mode: 'overlay',
          rules: [
            {
              surface_a: 'boot', surface_b: 'stone', kind: 'footstep',
              min_impulse: 0.0, max_impulse: 10.0,
              intensity_curve: { keys: [{ time: 0.0, value: 2.0 }, { time: 1.0, value: 2.0 }] },
              rumble: [0.3, 0.4, 2.0],
            },
            {
              surface_a: 'boot', surface_b: 'wood', kind: 'footstep',
              min_impulse: 0.0, max_impulse: 0.001,
              intensity_curve: { keys: [{ time: 0.0, value: 0.2 }, { time: 1.0, value: 1.0 }] },
            },
          ],
        },
      }],
    },
  })));
  const f09Log = rumbleOut.logs.find((l) => l.message.startsWith('f09='));
  assert.ok(f09Log, `Missing f09 log: ${JSON.stringify(rumbleOut.logs)}`);
  const [intensityStr, rLow, rHigh, rDur, swState, tinyStr] = f09Log.message.slice(4).split(':');
  assert.equal(`${intensityStr}:${rLow}:${rHigh}:${rDur}:${swState}`, '2:0.6:0.8:1.5:Stone');
  assert.ok(Math.abs(Number(tinyStr) - 0.6) < 1e-6, `Expected tiny intensity ~0.6, got ${tinyStr}`);

  // M05 + M06: WASM envelope `{available: true, hit: ...}` (both hit and true-miss) + `__splaxPreviewContact`
  const rtWasm = new LuauWebRuntime();
  let castCall = 0;
  globalThis.__splaxSpatialCast = () => {
    castCall += 1;
    if (castCall === 1) {
      return JSON.stringify({ available: true, hit: { entity: 77, pos: [1, 2, 3], normal: [0, 1, 0], distance: 4.5 } });
    }
    return JSON.stringify({ available: true, hit: null });
  };
  globalThis.__splaxResolveSurface = () => 'water';
  globalThis.__splaxPreviewContact = () => JSON.stringify({ available: true, plan: { audio_event: 'RUST_EXACT', intensity: 1.25 } });
  try {
    rtWasm.registerModule('wasm_del', [
      'local M = {}',
      'function M.on_physics_tick(ctx, self, dt)',
      '  local h1 = ctx.world.sphere_cast({0, 2, 0}, {0, 0, -1}, 10, 0.25)',
      '  local h2 = ctx.world.raycast({0, 2, 0}, {0, 0, -1}, 10)',
      '  local surf = ctx.contact.resolve_surface({0, 0, 0}, nil)',
      '  local prev = ctx.contact.preview({ surface_a = "boot", surface_b = "water", kind = "footstep" })',
      '  ctx.log("wasm=" .. tostring(h1 and h1.entity) .. "," .. tostring(h2) .. "," .. tostring(surf) .. "," .. tostring(prev and prev.audio_event))',
      'end',
      'return M',
    ].join('\n'));
    const wasmOut = JSON.parse(rtWasm.stepJson(JSON.stringify({
      phase: 'physics_tick', dt: 0.016, sim_time: 0,
      autoloads: ['wasm_del'], entities: [],
    })));
    assert.ok(
      wasmOut.logs.some((l) => l.message === 'wasm=77,nil,water,RUST_EXACT'),
      `Unexpected wasm log: ${JSON.stringify(wasmOut.logs)}`,
    );
  } finally {
    delete globalThis.__splaxSpatialCast;
    delete globalThis.__splaxResolveSurface;
    delete globalThis.__splaxPreviewContact;
  }
});
