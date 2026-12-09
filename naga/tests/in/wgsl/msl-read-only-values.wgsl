// Structs and arrays loaded from memory nothing writes are referred to in MSL,
// not copied, and so are the arguments that only ever receive them.

struct Light {
    color: vec3<f32>,
    ranges: array<vec4<f32>, 4>,
}

struct Scene {
    sun: Light,
    count: u32,
}

@group(0) @binding(0) var<uniform> scene: Scene;
@group(0) @binding(1) var<storage, read> lights: array<Light>;
@group(0) @binding(2) var<storage, read_write> written: array<Light>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

// Called with a uniform alone: `constant`.
fn sun_range(scene: Scene, i: u32) -> f32 {
    return light_range(scene.sun, i);
}

// Called by `sun_range` alone, with a member of its argument: `constant`.
fn light_range(light: Light, i: u32) -> f32 {
    return light.ranges[i].x * light.color.y;
}

// Called with a read-only buffer alone: `const device`.
fn buffer_range(light: Light, i: u32) -> f32 {
    return light.ranges[i].y + light.color.z;
}

// Called with both, which have no address space in common: copied.
fn either_range(light: Light, i: u32) -> f32 {
    return light.ranges[i].z;
}

// Called with a variable, which may change while a reference to it is held: copied.
fn changed_range(light: Light, i: u32) -> f32 {
    return light.ranges[i].w;
}

// An array of its own, rather than a struct.
fn array_range(ranges: array<vec4<f32>, 4>, i: u32) -> f32 {
    return ranges[i].x;
}

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x % 4u;
    let whole = scene;
    let light = lights[id.y];

    var changed = light;
    changed.color.x = 2.0;

    // A buffer the shader can write gives a copy, which keeps its value here.
    let before = written[id.y];
    written[id.y].color = vec3<f32>(0.0);

    out[0] = sun_range(whole, i) + buffer_range(light, i);
    out[1] = either_range(whole.sun, i) + either_range(light, i);
    out[2] = changed_range(changed, i) + before.color.x;
    out[3] = array_range(light.ranges, i);
}

// `continuing` reads a value the body loaded, at the index the body loaded it at.
@compute @workgroup_size(1)
fn in_loop() {
    var i = 0u;
    var sum = 0.0;
    loop {
        let light = lights[i];
        i += 1u;
        sum += buffer_range(light, 0u);
        continuing {
            sum += buffer_range(light, 1u);
            break if i >= scene.count;
        }
    }
    out[4] = sum;
}
