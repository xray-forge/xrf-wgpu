// language: metal1.0
#include <metal_stdlib>
#include <simd/simd.h>

using metal::uint;

struct _mslBufferSizes {
    uint size1;
    uint size2;
    uint size3;
};

struct type_3 {
    metal::float4 inner[4];
};
struct Light {
    metal::float3 color;
    type_3 ranges;
};
struct Scene {
    Light sun;
    uint count;
    char _pad2[12];
};
typedef Light type_5[1];
typedef float type_6[1];

float light_range(
    constant Light& light,
    uint i_1
) {
    return light.ranges.inner[i_1].x * light.color.y;
}

float sun_range(
    constant Scene& scene,
    uint i_2
) {
    float _e3 = light_range(scene.sun, i_2);
    return _e3;
}

float buffer_range(
    const device Light& light_1,
    uint i_3
) {
    return light_1.ranges.inner[i_3].y + light_1.color.z;
}

float either_range(
    Light light_2,
    uint i_4
) {
    return light_2.ranges.inner[i_4].z;
}

float changed_range(
    Light light_3,
    uint i_5
) {
    return light_3.ranges.inner[i_5].w;
}

float array_range(
    const device type_3& ranges,
    uint i_6
) {
    return ranges.inner[i_6].x;
}
uint naga_mod(uint lhs, uint rhs) {
    return lhs % metal::select(rhs, 1u, rhs == 0u);
}


struct main_Input {
};
kernel void main_(
  metal::uint3 id [[thread_position_in_grid]]
, constant Scene& scene_1 [[user(fake0)]]
, device type_5 const& lights [[user(fake0)]]
, device type_5& written [[user(fake0)]]
, device type_6& out [[user(fake0)]]
, constant _mslBufferSizes& _buffer_sizes [[user(fake0)]]
) {
    Light changed = {};
    uint i_7 = naga_mod(id.x, 4u);
    constant Scene& whole = scene_1;
    const device Light& light_4 = lights[id.y];
    changed = light_4;
    changed.color.x = 2.0;
    Light before = written[id.y];
    written[id.y].color = metal::float3(0.0);
    float _e26 = sun_range(whole, i_7);
    float _e27 = buffer_range(light_4, i_7);
    out[0] = _e26 + _e27;
    float _e32 = either_range(whole.sun, i_7);
    float _e33 = either_range(light_4, i_7);
    out[1] = _e32 + _e33;
    Light _e37 = changed;
    float _e38 = changed_range(_e37, i_7);
    out[2] = _e38 + before.color.x;
    float _e45 = array_range(light_4.ranges, i_7);
    out[3] = _e45;
    return;
}


kernel void in_loop(
  constant Scene& scene_1 [[user(fake0)]]
, device type_5 const& lights [[user(fake0)]]
, device type_6& out [[user(fake0)]]
, constant _mslBufferSizes& _buffer_sizes [[user(fake0)]]
) {
    uint i = 0u;
    float sum = 0.0;
    uint _e5 = {};
    uint2 loop_bound = uint2(4294967295u);
    bool loop_init = true;
    while(true) {
        if (metal::all(loop_bound == uint2(0u))) { break; }
        loop_bound -= uint2(loop_bound.y == 0u, 1u);
        if (!loop_init) {
            float _e15 = sum;
            float _e17 = buffer_range(lights[_e5], 1u);
            sum = _e15 + _e17;
            uint _e19 = i;
            uint _e22 = scene_1.count;
            if (_e19 >= _e22) {
                break;
            }
        }
        loop_init = false;
        _e5 = i;
        const device Light& light_5 = lights[_e5];
        uint _e8 = i;
        i = _e8 + 1u;
        float _e11 = sum;
        float _e13 = buffer_range(light_5, 0u);
        sum = _e11 + _e13;
    }
    float _e26 = sum;
    out[4] = _e26;
    return;
}
