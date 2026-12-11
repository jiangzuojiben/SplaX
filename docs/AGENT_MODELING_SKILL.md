# SplaX Agentic 3D Modeling Skill & MCP Reference

> Canonical portable skill definition mirrored at [`.splax/skills/splax-modeling/SKILL.md`](../.splax/skills/splax-modeling/SKILL.md).
> Grounded in *Advances in Agentic Computer Graphics* (`arXiv:2611.01860v1`).

## Architecture Overview

1. **Model-Agnostic MCP & CLI Control Plane**
   - `splax --attach auto mcp serve` exposes **25 SSOT `ToolRegistry`-backed JSON-RPC 2.0 Stdio MCP tools + 5 resources** (Prefix-Cache stable, with progressive discovery via `splax_tool_search` & `splax_describe`, Sandboxed Luau Authoring PTC via `splax_ptc_luau`, and strict extensible workflows via `splax_workflow_*`) synced live with SplaX Studio.
   - `splax --scene <file.ron> mcp serve` or `splax --preset <name> mcp serve` runs the exact same tools headlessly against a unified in-memory scene state (`splax_save_scene` persists on demand).
2. **Declarative Spatial Layout Solver (`splax layout solve` / `splax_layout_solve`)**
   - Converts high-level relations (`OnTopOf`, `GroundSnap`, `FlushAgainst`, `SnapSocket`, `Facing`, `MinClearance`, `KeepInsideBounds`, `DistributeAlongSpline`) into undoable `EntityPatch` transforms while strictly honoring `locked_entities` enforced inside `CommandBus`.
3. **Multi-Level Deterministic Verifier & Integrity Gate (`splax scene validate` / `splax verify` / `splax_verify_scene`)**
   - Integrity gate: `SceneIntegrity` (ghost components, missing `res://` refs, NaN/zero-scale, hierarchy cycles) + `ResourceBudget`.
   - Fast default checks (ms-level): `SceneIntegrity`, `Geometry`, `Support`, `Clearance`, `Connectivity`, `ScaleProportion`, `ResourceBudget`.
   - Final gate: optional `PhysicsStability` + `splax inspect health` (`RenderHealthReport` + `NanInfDetector`) + multi-frame `splax --scene <file.ron> script test --frames 60`.
4. **Read-Only Visual Observers (`splax inspect ...`)**
   - `state-graph`: compact deterministic structural JSON (AABBs, sockets, inferred `on_top_of` relations).
   - `entity-sheet`: 2×2 labeled `FRONT / RIGHT / TOP / ISO` metric sheet (never mutates `MainCamera`).
   - `id-map`: FirePlace-style color-coded `#ID` visual grounding overlay + legend.
   - `compare`: `BEFORE | AFTER | DIFF` 3-panel visual diff triptych + RMSE.
   - `health`: exposure clipping & NaN/Inf pixel detector audit.
5. **Unified Agent Harness, Extensible 2D Canvas Workflows & Standalone `splax-harness` (`splax workflow` / `splax harness open` / `splax ptc run`)**
   - Persists sessions to `.splax/runs/<run_id>/session.json`, append-only call trajectories to `trajectory.jsonl`, durable checkpoints to `checkpoints/*.ron`, and custom workflow templates to `.splax/workflows/*.workflow.json`.
   - Controlled from the decoupled standalone **`splax-harness`** desktop app (launched via `splax harness open` or Studio `Tools → Launch Agent Harness`): Unreal-Canvas 2D Node Workflow (strict exit gates, reference image thumbnails, automatic `OnFailRework` loops), `Live Monitor` (KPIs, Emergency `ReadOnly` Freeze toggle, `#EntityId` deep-linking to Studio), and `Templates & Memory`.
   - Persists verified recipes in `.splax/memory/recipes/*.recipe.json` and diagnostic lessons in `.splax/memory/lessons.jsonl`.

## CLI Quick Reference

```bash
# 1. Start a tracked 6-stage modeling session
splax pipeline init --goal "Mediterranean stone archway courtyard" --req "Hero arch grounded" --req "No overlapping props"

# 2. Inspect structural scene graph & verify baseline
splax --preset modeling_showcase inspect state-graph
splax --preset modeling_showcase verify --checks all --record-checkpoint baseline

# 3. Solve relational spatial constraints (respects active human entity locks)
splax --scene my_scene.ron --in-place layout solve --constraints constraints.json

# 4. Read-only visual inspection (zero MainCamera drift)
splax --preset modeling_showcase inspect entity-sheet --entity HeroStoneArch --out arch_4view.png --isolate
splax --preset modeling_showcase inspect id-map --out scene_id_map.png
splax --preset modeling_showcase inspect health
splax inspect compare --before v1.png --after v2.png --out diff_triptych.png

# 5. Human-Agent Co-Authoring locks, spatial pins & standalone Harness window
splax pipeline lock-entity 1
splax pipeline pin-add --entity 1 --note "Add subtle moss wear near keystone"
splax workflow init --template modeling_strict --goal "Hero stone arch" --req "Grounded cleanly"
splax harness open --attach auto

# 6. Long-term procedural memory
splax pipeline memory-search --query "floating support"
splax --preset modeling_showcase pipeline memory-save-recipe --name "HeroStoneArch" --summary "Carved stone courtyard arch" --tags "arch,stone,courtyard" --entity HeroStoneArch

# 7. Launch Stdio MCP Server for Claude / Gemini / Codex / OpenAI agents
splax --attach auto mcp serve
```
