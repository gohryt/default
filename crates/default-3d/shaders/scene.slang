// The 3D scene + water pass. One module, three entry points: vs_main (shared),
// fs_opaque, fs_water. Matrices are column-major (glam `to_cols_array`); compile with
// -matrix-layout-column-major.

struct Push {
    float4x4 view_proj;
};
[[vk::push_constant]] Push push;

// Per-instance data: the cull compute's compacted output (InstanceData, 80B).
struct Instance {
    float4x4 model;
    uint tex;
    float uv_scale;
    uint2 _pad;
};
[[vk::binding(0, 1)]] StructuredBuffer<Instance> instances;

[[vk::binding(0, 0)]] Texture2D textures[];
[[vk::binding(1, 0)]] SamplerState diffuseSampler;

struct VsIn {
    [[vk::location(0)]] float3 position;
    [[vk::location(1)]] float2 oct; // octahedral normal (snorm16 → [-1,1])
    [[vk::location(2)]] float2 uv;
};

struct VsOut {
    float4 clip : SV_Position;
    [[vk::location(0)]] float3 normal;
    [[vk::location(1)]] float2 uv;
    // `tex` is dynamically uniform per draw group (one texture per draw), so the
    // bindless index needs no NonUniformResourceIndex.
    [[vk::location(2)]] nointerpolation uint tex;
};

// Decodes an octahedral-mapped unit normal from its [-1, 1]² representation.
float3 octDecode(float2 e) {
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    if (n.z < 0.0) {
        float2 s = float2(n.x >= 0.0 ? 1.0 : -1.0, n.y >= 0.0 ? 1.0 : -1.0);
        n = float3((1.0 - abs(n.yx)) * s, n.z);
    }
    return normalize(n);
}

// Slang's `SV_InstanceID` lowers to `InstanceIndex - BaseInstance` (D3D 0-based
// semantics), but the cull compute writes each instance at `firstInstance +
// local`, so the vertex shader must index with the firstInstance-inclusive
// value. Reconstruct it: `SV_InstanceID + SV_StartInstanceLocation`
// = (InstanceIndex - BaseInstance) + BaseInstance = the Vulkan InstanceIndex.
[shader("vertex")]
VsOut vs_main(VsIn input, uint instanceId: SV_InstanceID, uint baseInstance: SV_StartInstanceLocation) {
    VsOut output;
    uint instance = instanceId + baseInstance;
    float4x4 model = instances[instance].model;
    output.clip = mul(push.view_proj, mul(model, float4(input.position, 1.0)));
    output.normal = mul(model, float4(octDecode(input.oct), 0.0)).xyz;
    output.uv = input.uv * instances[instance].uv_scale;
    output.tex = instances[instance].tex;
    return output;
}

static const float3 LIGHT_DIR = float3(0.4, 0.8, 0.5);

float3 shade(float3 albedo, float3 normal) {
    float diffuse = max(dot(normalize(normal), normalize(LIGHT_DIR)), 0.0);
    return albedo * (0.35 + 0.65 * diffuse);
}

[shader("fragment")]
float4 fs_opaque(VsOut input): SV_Target {
    float4 albedo = textures[input.tex].Sample(diffuseSampler, input.uv);
    if (albedo.a < 0.5) {
        discard;
    }
    return float4(shade(albedo.rgb, input.normal), 1.0);
}

[shader("fragment")]
float4 fs_water(VsOut input): SV_Target {
    const float WATER_OPACITY = 0.6;
    float4 albedo = textures[input.tex].Sample(diffuseSampler, input.uv);
    return float4(shade(albedo.rgb, input.normal), albedo.a * WATER_OPACITY);
}
