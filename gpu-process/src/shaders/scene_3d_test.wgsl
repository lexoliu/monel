// Perspective-projected 3D lit geometry shader for Monel zero-copy SwapChain3D
// integration tests (SDR diffuse, HDR linear specular > 2.0, and 4x MSAA).

struct SceneUniforms {
    mvp: mat4x4<f32>,
    model: mat4x4<f32>,
    // xyz = normalized light direction in world space, w = ambient intensity.
    light_dir_ambient: vec4<f32>,
    // xyz = camera position in world space, w = Blinn-Phong shininess exponent.
    view_pos_shininess: vec4<f32>,
    // xyz = specular tint and linear HDR intensity, w = output alpha.
    specular_alpha: vec4<f32>,
}

@group(0) @binding(0)
var<uniform> uniforms: SceneUniforms;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec3<f32>,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) color: vec3<f32>,
}

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let world_pos = uniforms.model * vec4<f32>(in.position, 1.0);
    let normal_mat = mat3x3<f32>(
        uniforms.model[0].xyz,
        uniforms.model[1].xyz,
        uniforms.model[2].xyz,
    );
    out.clip_position = uniforms.mvp * vec4<f32>(in.position, 1.0);
    out.world_position = world_pos.xyz;
    out.world_normal = normalize(normal_mat * in.normal);
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let l = normalize(uniforms.light_dir_ambient.xyz);
    let v = normalize(uniforms.view_pos_shininess.xyz - in.world_position);
    let h = normalize(l + v);

    let ambient = uniforms.light_dir_ambient.w;
    let ndotl = max(dot(n, l), 0.0);
    let diffuse = in.color * (ambient + (1.0 - ambient) * ndotl);

    let ndoth = max(dot(n, h), 0.0);
    let spec_factor = pow(ndoth, uniforms.view_pos_shininess.w);
    let specular = uniforms.specular_alpha.xyz * spec_factor;

    return vec4<f32>(diffuse + specular, uniforms.specular_alpha.w);
}
