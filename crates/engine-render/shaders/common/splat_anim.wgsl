// Shared Splat Procedural Animation Helpers.
// Prepended into `project_splats.wgsl`, `splat_shadow.wgsl`, `surfel_gi.wgsl`, and `vol_splat_shadow.wgsl`.

fn evaluate_splat_animation(pos: vec3<f32>, anim_extra: vec4<f32>, anim_mode: u32, t: f32) -> vec3<f32> {
    let phase = anim_extra.x;
    let speed = anim_extra.y;
    let range = anim_extra.z;
    if (anim_mode == 0u || anim_mode >= 64u || speed == 0.0 || range == 0.0) {
        return pos;
    }
    let w = t * speed + phase;
    switch (anim_mode) {
        case 1u: {
            return pos + vec3<f32>(sin(w) * range, cos(w * 0.7) * range * 0.25, cos(w * 0.85) * range * 0.7);
        }
        case 2u: {
            return pos + vec3<f32>(0.0, sin(w) * range, 0.0);
        }
        case 3u: {
            let cycle = fract(phase * 0.15915494 + t * speed * 0.35);
            let dy = (0.5 - cycle) * range;
            let flutter = sin(w * 3.0) * 0.03;
            return vec3<f32>(pos.x + flutter, pos.y + dy, pos.z + cos(w * 2.5) * 0.03);
        }
        case 4u: {
            let a = t * speed;
            let c = cos(a);
            let s = sin(a);
            return vec3<f32>(pos.x * c - pos.z * s, pos.y + sin(w) * 0.05, pos.x * s + pos.z * c);
        }
        case 5u: {
            return pos + vec3<f32>(0.0, sin(w) * range * 0.6, 0.0);
        }
        default: {
            return pos;
        }
    }
}

fn evaluate_splat_scale_pulse(anim_extra: vec4<f32>, anim_mode: u32, t: f32) -> f32 {
    if (anim_mode != 5u || anim_extra.y == 0.0 || anim_extra.z == 0.0) {
        return 1.0;
    }
    return max(1.0 + sin(t * anim_extra.y + anim_extra.x) * 0.18, 0.2);
}
