// Hierarchical Hi-Z screen-space interval & specular raymarchers (Perspective + Orthographic parity).
// `hiz_tex` is Rg32Float (min_view_depth, max_view_depth), with >= 50000.0 marking empty background.

fn hiz_project_world(
    cam_view: mat4x4<f32>,
    cam_proj: mat4x4<f32>,
    cam_params: vec4<f32>,
    world_pos: vec3<f32>
) -> vec4<f32> {
    let sp_v = cam_view * vec4<f32>(world_pos, 1.0);
    let ray_d = -sp_v.z;
    if (ray_d <= cam_params.y || ray_d >= cam_params.z) {
        return vec4<f32>(0.0);
    }
    let clip = cam_proj * sp_v;
    if (abs(clip.w) < 1e-5) {
        return vec4<f32>(0.0);
    }
    let ndc = clip.xyz / clip.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv.x < 0.002 || uv.x > 0.998 || uv.y < 0.002 || uv.y > 0.998) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(uv.x, uv.y, ray_d, 1.0);
}

// Fast pre-projected ray evaluation: 1 vec4 FMA + 1 scalar FMA instead of 2 mat4x4 multiplies per step!
fn hiz_eval_ray_proj(
    o_clip: vec4<f32>,
    d_clip: vec4<f32>,
    o_ray_d: f32,
    d_ray_d: f32,
    cam_params: vec4<f32>,
    t: f32
) -> vec4<f32> {
    let ray_d = o_ray_d + d_ray_d * t;
    if (ray_d <= cam_params.y || ray_d >= cam_params.z) {
        return vec4<f32>(0.0);
    }
    let clip = o_clip + d_clip * t;
    if (abs(clip.w) < 1e-5) {
        return vec4<f32>(0.0);
    }
    let inv_w = 1.0 / clip.w;
    let uv = vec2<f32>(clip.x * inv_w * 0.5 + 0.5, 0.5 - clip.y * inv_w * 0.5);
    if (uv.x < 0.002 || uv.x > 0.998 || uv.y < 0.002 || uv.y > 0.998) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(uv.x, uv.y, ray_d, 1.0);
}

fn hiz_px_world_size(
    viewport_focal: vec4<f32>,
    cam_params: vec4<f32>,
    linear_depth: f32,
    dims: vec2<i32>
) -> f32 {
    let vw = viewport_focal.x;
    let fx = max(viewport_focal.z, 1e-4);
    let ortho_px = vw / (fx * max(f32(dims.x), 1.0));
    let is_ortho = cam_params.x > 0.5;
    return select(ortho_px * max(linear_depth, 0.1), ortho_px, is_ortho);
}

// Trace world-space interval [t_start, t_end] hierarchically over `hiz_tex` mips.
// Returns vec4(hit_uv.x, hit_uv.y, hit_t, 1.0) on hit, or vec4(0.0) on miss.
fn trace_hiz_interval(
    cam_view: mat4x4<f32>,
    cam_proj: mat4x4<f32>,
    cam_params: vec4<f32>,
    hiz_tex: texture_2d<f32>,
    world_origin: vec3<f32>,
    ray_dir: vec3<f32>,
    t_start: f32,
    t_end: f32,
    px_world: f32,
    dims: vec2<i32>,
    start_px: vec2<i32>
) -> vec4<f32> {
    let min_t = max(t_start, px_world * 1.45);
    if (t_end <= min_t) {
        return vec4<f32>(0.0);
    }
    let span = t_end - min_t;
    let max_mip = clamp(i32(textureNumLevels(hiz_tex)) - 1, 0, 3);
    let base_step = max(span / 14.0, px_world * 1.10);
    let thickness = clamp(span * 0.18 + px_world * 3.0, 0.14, 0.75);

    // Pre-project ray origin & direction into view + clip space ONCE before the march loop
    let o_v = cam_view * vec4<f32>(world_origin, 1.0);
    let d_v = cam_view * vec4<f32>(ray_dir, 0.0);
    let o_clip = cam_proj * o_v;
    let d_clip = cam_proj * d_v;
    let o_ray_d = -o_v.z;
    let d_ray_d = -d_v.z;
    let dims_f = vec2<f32>(dims);

    var t = min_t;
    var t_prev = min_t;
    var level = 0;
    var climb_cooldown = 0;

    for (var iter = 0; iter < 40; iter = iter + 1) {
        if (t > t_end) {
            break;
        }
        let p = hiz_eval_ray_proj(o_clip, d_clip, o_ray_d, d_ray_d, cam_params, t);
        if (p.w < 0.5) {
            if (level > 0 && t > t_prev + 1e-4) {
                t = t_prev;
                level = level - 1;
                climb_cooldown = 2;
                continue;
            }
            break;
        }
        let uv = p.xy;
        let ray_d = p.z;
        let mip_dims = max(vec2<i32>(textureDimensions(hiz_tex, level)), vec2<i32>(1));
        let mpx = clamp(vec2<i32>(floor(uv * vec2<f32>(mip_dims))), vec2<i32>(0), mip_dims - vec2<i32>(1));
        let hiz = textureLoad(hiz_tex, mpx, level).rg;
        let min_scene_d = hiz.x;
        let max_scene_d = hiz.y;

        if (min_scene_d >= 50000.0 || ray_d < min_scene_d - 0.015) {
            t_prev = t;
            t = t + base_step * f32(1u << u32(level));
            if (climb_cooldown > 0) {
                climb_cooldown = climb_cooldown - 1;
            } else {
                level = min(level + 1, max_mip);
            }
            continue;
        }
        if (level > 0) {
            // Rewind to t_prev (proven in front of min_scene_d) and descend 1 mip without ping-pong
            t = t_prev;
            level = level - 1;
            climb_cooldown = 2;
            continue;
        }

        let px0 = clamp(vec2<i32>(floor(uv * dims_f)), vec2<i32>(0), dims - vec2<i32>(1));
        if (abs(px0.x - start_px.x) <= 1 && abs(px0.y - start_px.y) <= 1) {
            t_prev = t;
            t = t + base_step;
            continue;
        }
        let diff = ray_d - min_scene_d;
        if (diff >= 0.015 && diff <= thickness && (max_scene_d < 50000.0 || diff <= thickness)) {
            return vec4<f32>(uv.x, uv.y, t, 1.0);
        }
        t_prev = t;
        t = t + base_step;
    }

    return vec4<f32>(0.0);
}

// Hierarchical mip-stepped SSR raymarch with 3-step binary refinement and edge/distance fade.
// Returns vec4(hit_uv.x, hit_uv.y, hit_t, confidence) where confidence == 0.0 on miss.
fn trace_hiz_specular_ray(
    cam_view: mat4x4<f32>,
    cam_proj: mat4x4<f32>,
    cam_params: vec4<f32>,
    hiz_tex: texture_2d<f32>,
    world_origin: vec3<f32>,
    ray_dir: vec3<f32>,
    max_dist: f32,
    px_world: f32,
    dims: vec2<i32>,
    start_px: vec2<i32>
) -> vec4<f32> {
    let min_t = max(px_world * 1.5, 0.035);
    let max_mip = clamp(i32(textureNumLevels(hiz_tex)) - 1, 0, 3);
    let base_step = max(max_dist / 18.0, px_world * 1.15);
    let thickness = clamp(max_dist * 0.14 + px_world * 3.0, 0.16, 0.75);

    // Pre-project ray origin & direction into view + clip space ONCE before the 48-step + 3-refine loop!
    let o_v = cam_view * vec4<f32>(world_origin, 1.0);
    let d_v = cam_view * vec4<f32>(ray_dir, 0.0);
    let o_clip = cam_proj * o_v;
    let d_clip = cam_proj * d_v;
    let o_ray_d = -o_v.z;
    let d_ray_d = -d_v.z;
    let dims_f = vec2<f32>(dims);

    var t = min_t;
    var t_prev = min_t;
    var level = 0;
    var climb_cooldown = 0;

    for (var iter = 0; iter < 48; iter = iter + 1) {
        if (t > max_dist) {
            break;
        }
        let p = hiz_eval_ray_proj(o_clip, d_clip, o_ray_d, d_ray_d, cam_params, t);
        if (p.w < 0.5) {
            if (level > 0 && t > t_prev + 1e-4) {
                t = t_prev;
                level = level - 1;
                climb_cooldown = 2;
                continue;
            }
            break;
        }
        let uv = p.xy;
        let ray_d = p.z;
        let mip_dims = max(vec2<i32>(textureDimensions(hiz_tex, level)), vec2<i32>(1));
        let mpx = clamp(vec2<i32>(floor(uv * vec2<f32>(mip_dims))), vec2<i32>(0), mip_dims - vec2<i32>(1));
        let hiz = textureLoad(hiz_tex, mpx, level).rg;
        let min_scene_d = hiz.x;

        if (min_scene_d >= 50000.0 || ray_d < min_scene_d - 0.015) {
            t_prev = t;
            t = t + base_step * f32(1u << u32(level));
            if (climb_cooldown > 0) {
                climb_cooldown = climb_cooldown - 1;
            } else {
                level = min(level + 1, max_mip);
            }
            continue;
        }
        if (level > 0) {
            t = t_prev;
            level = level - 1;
            climb_cooldown = 2;
            continue;
        }

        let px0 = clamp(vec2<i32>(floor(uv * dims_f)), vec2<i32>(0), dims - vec2<i32>(1));
        if (abs(px0.x - start_px.x) <= 1 && abs(px0.y - start_px.y) <= 1) {
            t_prev = t;
            t = t + base_step;
            continue;
        }
        let diff = ray_d - min_scene_d;
        if (diff >= 0.012 && diff <= thickness) {
            // 3-step binary refinement between t_prev and t using pre-projected clip/view-Z FMAs
            var lo = max(t_prev, min_t);
            var hi = t;
            var best_uv = uv;
            var best_t = t;
            for (var r = 0; r < 3; r = r + 1) {
                let mid = 0.5 * (lo + hi);
                let mp = hiz_eval_ray_proj(o_clip, d_clip, o_ray_d, d_ray_d, cam_params, mid);
                if (mp.w < 0.5) {
                    hi = mid;
                    continue;
                }
                let rpx = clamp(vec2<i32>(floor(mp.xy * dims_f)), vec2<i32>(0), dims - vec2<i32>(1));
                let rd = textureLoad(hiz_tex, rpx, 0).x;
                if (rd < 50000.0 && mp.z >= rd + 0.008) {
                    hi = mid;
                    if (mp.z - rd <= thickness) {
                        best_uv = mp.xy;
                        best_t = mid;
                    }
                } else {
                    lo = mid;
                }
            }
            let edge_fade = clamp(min(min(best_uv.x, 1.0 - best_uv.x), min(best_uv.y, 1.0 - best_uv.y)) * 8.0, 0.0, 1.0);
            let dist_fade = clamp(1.0 - (best_t / max(max_dist, 1e-4)), 0.0, 1.0);
            return vec4<f32>(best_uv.x, best_uv.y, best_t, edge_fade * dist_fade);
        }
        t_prev = t;
        t = t + base_step;
    }

    return vec4<f32>(0.0);
}
