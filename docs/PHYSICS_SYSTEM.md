# SplaX Unified Multi-Domain Physics Architecture (`engine-physics`)

> **Design Principle**: Havok-class determinism, stability, and multi-domain physical richness (rigid bodies, joints, Verlet ribbons/foliage, physical sparks/embers, natural flowing shallow water, and ambient 3D physical wind) at **< 1.5 ms CPU/frame**, 100% pure Rust (Desktop + WebGPU WASM compatible), with strict **Engine (`D:\SplaX`) vs. Game Project (`D:\SplaXProject\game`)** separation.

## 1. High-Level System Architecture

```mermaid
flowchart TD
    WF["3D Ambient Wind Field (engine-wind: Hybrid3dFluid + Gusts + Motors)"]
    WW["Water Bodies & Flowing Water (engine-water + 2.5D Shallow-Water Flow Grid)"]
    KCC["Character Controller (engine-gameplay KCC)"]
    EL["Elemental Reaction System (engine-element: Fire/Water/Ice/Earth/Wind/Lightning/Grass)"]

    subgraph PHYS["engine-physics (Unified Fixed-Step 120Hz Substepped Solver)"]
        BP["Spatial Hash Broadphase O(N)"]
        NP["Narrowphase (OBB-OBB 15-Axis SAT + Clipping, Sphere/Capsule/Terrain)"]
        PGS["Warm-Started PGS/XPBD Solver + 3D Inertia + Split-Impulse + CCD"]
        ISL["Union-Find Island Solver + Automatic Sleep/Wake"]
        JNT["Constraints & Joints (Fixed / BallSocket / Hinge / Spring / Distance)"]
        STR["Verlet/XPBD Soft Strands (Wind Ribbons, Flexible Grass, Hanging Cords)"]
        PRT["SOA Physical Particle Pool (Buoyant Sparks/Embers, Splashes, Debris)"]
        SWE["2.5D Pipe-Model Shallow-Water Flow Solver (Downhill Flow + Obstacles + Ripples)"]
    end

    WF -->|"Aerodynamic drag, flutter & thermal drift"| PGS
    WF -->|"Whip ribbons & wave grass"| STR
    WF -->|"Advect sparks & embers downwind"| PRT
    WF -->|"3D spatial wind sampling"| EL

    KCC <-->|"Push dynamic solids & part flexible grass"| PGS
    KCC -->|"Part grass & splash water ripples"| STR
    KCC -->|"Foot splashes"| SWE

    SWE <-->|"Buoyancy + current drift + obstacle blocking"| PGS
    WW -->|"Multi-probe Archimedes buoyancy"| PGS

    EL -->|"Explode blasts & thermal embers"| PGS
    EL -->|"Spawn physical bouncing sparks"| PRT
    PRT -->|"Ember contact ignites / Splash wets"| EL
    SWE -->|"Wet flow path extinguishes fire"| EL
```

## 2. Core Subsystems & Performance Budget (Target: 60–120 FPS)

| Subsystem | Algorithm & Stability Tech | Target Frame Budget | Primary Gameplay Effects |
| --- | --- | --- | --- |
| **Rigid Bodies** | 3D Spatial Hash Broadphase + 15-axis OBB SAT + 4-pt Manifold Clipping + Warm-Started PGS + Full 3×3 World Inertia Tensor + Split-Impulse + Union-Find Island Sleeping + Swept CCD | `< 0.45 ms` (150 active bodies; resting islands `0.00 ms`) | Solids realistically fall, hit corners, tip over, bounce, roll down slopes, stack stably, and scatter on explosions |
| **Constraints & Joints** | XPBD positional & angular compliance constraints (`Fixed`, `BallSocket` + swing cone, `Hinge` + limits, `SpringDamper`, `Distance`, optional `break_force`) | `< 0.10 ms` | Hanging **wind bells/chimes** swinging in wind, doors, pendulums, tethered props |
| **Soft Strands (Ribbons & Grass)** | Pinned Verlet/XPBD chains with stretch/bend damping, KCC capsule separation, 3D wind lift/curl, and thermal updraft flutter | `< 0.15 ms` | **Fluttering wind-carrier silk ribbons**, **physical burning grass** bending from footsteps/wind and writhing in flame heat |
| **Physical Sparks / Embers / Splashes** | Cache-friendly SOA particle pool (up to 512 particles, capped visual splat sync) with thermal buoyancy, 3D wind advection, ground/OBB bounce, and on-hit elemental hooks | `< 0.15 ms` | **Burning grass & fires emit real bouncing embers** carried by wind that ignite combustibles on physical contact |
| **2.5D Shallow-Water Flow** | Pipe-Model Shallow Water Equations (48×48 grid, terrain + solid obstacle blocking, outflow pipes, depth-to-velocity flux, dynamic splat tile surface sync) | `< 0.25 ms` | **Natural flowing water** pours downhill, spreads over floors, diverts around boxes/walls, creates ripples, floats crates, and extinguishes fire along its flow path |
| **Ambient 3D Wind Coupling** | Unified `WindFieldState::sample_world(pos)` queried spatially across rigid bodies, ribbons, grass, sparks, and elemental reactions | `< 0.10 ms` | Wind fills the air everywhere as a real physical medium |

## 3. Elemental Rules Upgraded

1. **Tightened Physical Fire Spread**:
   - Default `fire_spread_radius` tightened from `2.2m` → **`1.15m`** (Burn Lv.2 multiplier `1.55×` → **`1.28×`**, max `~1.47m`).
   - Added **raycast line-of-sight occlusion**: fire will not jump through solid stone/earth walls.
   - Tightened `Diffuse` wind leap (`7.5m` → `4.8m`, direct ignite `2.8m` → `1.55m`).
   - Active fires and burning grass continuously shed **physical buoyant embers** driven by thermal updrafts + the 3D Wind Field that bounce and ignite combustibles where they actually land!
2. **Ambient Wind vs. Wind-Carrier Dipping (`dip_absorbable` / `wind_carrier`)**:
   - Physical Wind permeates the entire 3D air space (`WindFieldComp`), visibly bending grass, blowing sparks, whipping ribbons, and ringing wind bells.
   - **Air itself cannot be dipped directly**: raw ambient wind / empty space / non-carrier wind volumes reject brush dipping (`dip_absorbable = false`).
   - Players absorb Wind onto their brush exclusively by dipping **tangible Wind-Carrying objects** (`ElementalComp { primary: Wind, dip_absorbable: true, wind_carrier: true }`) — such as fluttering silk ribbons (`SoftStrandComp`) or hanging wind chimes/bells (`RigidBodyComp` + `PhysicsJointComp::BallSocket`).

## 4. Studio Tooling & Engine/Project Boundary

- **Engine (`D:\SplaX`) — 100% Generic**:
  - New `crates/engine-physics` crate + `PhysicsPlugin` registered in `crates/engine-scene/src/plugins.rs`.
  - Dockable **`Physics Workbench` (`物理工作台`)** Studio panel: Global solver controls, Pause/Single-Step, live µs profiler & island/sleep counters, 3D Wind & Water Flow live lab, 1-click component preset attacher, 8×8 Collision Layer Matrix, and 3D Physics Debug Gizmos.
  - Runtime GM Console extensions: `showPhysicsGzimos`, `spawnRigid`, `blast`, `setWind`, `pourWater`.
  - Full ZH/EN i18n parity (`assets/i18n/{zh_cn,en_us}/panels.json` & `studio.json`).
- **Game Project (`D:\SplaXProject\game`) — Game-Specific Content**:
  - Updated `scenes/elemental_playground.ron` showcasing ambient wind streaks, physical Wind-Carrier ribbons & swinging bells, a natural downhill flowing water channel, dynamic tumbling crates/boulders, and physical burning grass with tightened fire spread.
  - Updated `scripts/behaviors/elemental_painter.luau` dip reticle & clear player feedback when attempting to dip ambient air vs. a Wind-Carrier ribbon/bell.
