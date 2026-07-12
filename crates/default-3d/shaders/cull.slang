// GPU frustum culling + indirect-command fill. Layouts mirror the Rust side
// (default-3d `scene.rs`): InstanceInput 96B, InstanceData 80B, DrawCmd 20B
// (= VkDrawIndexedIndirectCommand), CullPush 112B.

struct InstanceInput {
    float4x4 model;
    float4 sphere;
    uint tex;
    uint draw;
    float uv_scale;
    uint _pad;
};

struct InstanceData {
    float4x4 model;
    uint tex;
    float uv_scale;
    uint2 _pad;
};

struct DrawCmd {
    uint index_count;
    uint instance_count;
    uint first_index;
    int vertex_offset;
    uint first_instance;
};

struct Push {
    float4 planes[6];
    uint count;
};
[[vk::push_constant]] Push push;

[[vk::binding(0, 0)]] StructuredBuffer<InstanceInput> input;
[[vk::binding(1, 0)]] RWStructuredBuffer<DrawCmd> draws;
[[vk::binding(2, 0)]] RWStructuredBuffer<InstanceData> output;

[shader("compute")]
[numthreads(64, 1, 1)]
void cull(uint3 gid: SV_DispatchThreadID) {
    uint i = gid.x;
    if (i >= push.count) {
        return;
    }
    InstanceInput inst = input[i];
    float3 center = inst.sphere.xyz;
    float radius = inst.sphere.w;
    for (uint p = 0u; p < 6u; ++p) {
        if (dot(push.planes[p].xyz, center) + push.planes[p].w < -radius) {
            return; // outside this plane → culled
        }
    }
    uint prev;
    InterlockedAdd(draws[inst.draw].instance_count, 1u, prev);
    uint slot = draws[inst.draw].first_instance + prev;
    output[slot].model = inst.model;
    output[slot].tex = inst.tex;
    output[slot].uv_scale = inst.uv_scale;
}
