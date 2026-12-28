// Values loaded from memory nothing writes are indexed in SPIR-V where they lie,
// not copied to a variable first, and so are the arguments that only ever
// receive the whole of one global variable.

struct Light {
    color: vec3<f32>,
    ranges: array<vec4<f32>, 4>,
}

struct Scene {
    matrices: array<mat4x4<f32>, 4>,
    sun: Light,
    count: u32,
}

// Laid out for std140 as another type, whose values can't be indexed in place.
struct Packed {
    turns: array<mat2x2<f32>, 4>,
    ranges: array<vec4<f32>, 4>,
}

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<uniform> other: Scene;
@group(0) @binding(2) var<uniform> packed: Packed;
@group(0) @binding(3) var<storage, read> lights: array<Light>;
@group(0) @binding(4) var<storage, read_write> written: array<Light>;
@group(0) @binding(5) var<storage, read> ranges: array<vec4<f32>, 4>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;

// Called with `scene` alone: indexed there.
fn placed(scene: Scene, i: u32) -> vec4<f32> {
    return scene.matrices[i] * vec4<f32>(member(scene, i));
}

// Called by `placed` alone, with its own argument: indexed in `scene` too.
fn member(scene: Scene, i: u32) -> f32 {
    return scene.sun.ranges[i][i] + scene.sun.color.x;
}

// Called with two variables: copied.
fn either(scene: Scene, i: u32) -> f32 {
    return scene.sun.ranges[i].x;
}

// Called with a value which may have changed since it was loaded: copied.
fn changed(scene: Scene, i: u32) -> f32 {
    return scene.sun.ranges[i].y;
}

// Called with a part of a variable: copied.
fn part(light: Light, i: u32) -> f32 {
    return light.ranges[i].z;
}

// Copied for its layout.
fn unpacked(packed: Packed, i: u32) -> f32 {
    return packed.turns[i][0].x + packed.ranges[i].x;
}

// An array of its own, in a variable the writer wraps in a struct.
fn range(ranges: array<vec4<f32>, 4>, i: u32) -> f32 {
    return ranges[i].w;
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x % 4u;

    var copy = scene;
    copy.count = 2u;

    out[0] = placed(scene, i).x;
    out[1] = either(scene, i) + either(other, i);
    out[2] = changed(copy, i);
    out[3] = part(scene.sun, i);
    out[4] = unpacked(packed, i);
    out[5] = range(ranges, i);
}

// Values loaded in the function that indexes them.
@compute @workgroup_size(1)
fn in_place(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x % 4u;

    // Indexed in the element it was loaded from.
    let light = lights[id.y];

    // A buffer the shader can write gives a copy, which keeps its value here.
    let before = written[id.y];
    written[id.y].ranges[i] = vec4<f32>(0.0);

    out[6] = light.ranges[i].x + before.ranges[i].x;
}
