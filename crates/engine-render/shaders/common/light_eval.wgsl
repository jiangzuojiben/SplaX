// Shared Local Light Attenuation, Spot Cone, and Rect Facing Helpers.
// Included in `compose_wgsl`, `compose_deferred_wgsl`, `compose_volume_wgsl`, and `compose_vol_splat_shade_wgsl`.

fn eval_local_light_attenuation(
    dist_sq: f32,
    inv_radius: f32,
    source_radius: f32,
    falloff_exp: f32,
    use_inv_sq: bool
) -> f32 {
    let dist_ratio_sq = dist_sq * inv_radius * inv_radius;
    let window = clamp(1.0 - dist_ratio_sq * dist_ratio_sq, 0.0, 1.0);
    let smooth_window = window * window;
    if (use_inv_sq) {
        let denom = max(dist_sq + source_radius * source_radius, 0.0625);
        return smooth_window / denom;
    }
    let lin_falloff = clamp(1.0 - sqrt(dist_ratio_sq), 0.0, 1.0);
    return pow(lin_falloff, max(falloff_exp, 0.25));
}

fn eval_spot_cone_attenuation(
    to_light_dir: vec3<f32>,
    light_forward_dir: vec3<f32>,
    cos_outer: f32,
    inv_cos_diff: f32
) -> f32 {
    let cos_theta = dot(-to_light_dir, normalize(light_forward_dir));
    let spot_t = clamp((cos_theta - cos_outer) * inv_cos_diff, 0.0, 1.0);
    return spot_t * spot_t;
}

fn eval_rect_light_facing(to_light_dir: vec3<f32>, rect_normal: vec3<f32>) -> f32 {
    return clamp(dot(-to_light_dir, normalize(rect_normal)), 0.0, 1.0);
}
