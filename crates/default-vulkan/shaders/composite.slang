// The 2D UI + composition pass (`pass2d.rs`).
// Runtime-sized bindless texture array (binding 0) + two samplers (1 nearest
// atlas, 2 linear image). Push constant carries the logical size + the batch's
// texture id + the atlas's current bindless slot.

struct Push {
    float2 size;
    uint texture;
    uint atlas;
};
[[vk::push_constant]] Push push;

[[vk::binding(0, 0)]] Texture2D textures[];
[[vk::binding(1, 0)]] SamplerState atlasSampler;
[[vk::binding(2, 0)]] SamplerState imageSampler;

struct VsIn {
    [[vk::location(0)]] float2 position;
    [[vk::location(1)]] float2 uv;
    [[vk::location(2)]] float4 color;
};

struct VsOut {
    float4 clip : SV_Position;
    [[vk::location(0)]] float2 uv;
    [[vk::location(1)]] float4 color;
};

[shader("vertex")]
VsOut vs_main(VsIn input) {
    VsOut output;
    float2 ndc = input.position / push.size * 2.0 - float2(1.0, 1.0);
    output.clip = float4(ndc, 0.0, 1.0);
    output.uv = input.uv;
    output.color = input.color;
    return output;
}

[shader("fragment")]
float4 fs_main(VsOut input) : SV_Target {
    if (push.texture == 0u) {
        float coverage = textures[push.atlas].Sample(atlasSampler, input.uv).r;
        return float4(input.color.rgb, input.color.a * coverage);
    }
    float4 image = textures[push.texture].Sample(imageSampler, input.uv);
    return image * input.color;
}
