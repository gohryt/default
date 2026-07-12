# Shaders

The built-in shaders are authored in [Slang](https://shader-slang.org) and
compiled to SPIR-V at build time by each crate's `build.rs` (requires `slangc` in
`PATH`; validated with `spirv-val` when present). The `.spv` blobs land in `OUT_DIR`
and are embedded with `include_bytes!`, wrapped in `default_vulkan::Spirv<[u8]>` (a
`#[repr(C, align(4))]` newtype) so the bytes reinterpret as the `u32` words Vulkan
wants. Nothing compiles shaders at runtime.

| Source | Used by |
| --- | --- |
| `default-vulkan/shaders/composite.slang` | the 2D UI pass (`pass2d.rs`) |
| `default-3d/shaders/scene.slang` | the 3D scene + water pass |
| `default-3d/shaders/cull.slang` | GPU-driven frustum culling (compute) |

`scene.spv` carries three entry points sharing one vertex stage (`vs_main`,
`fs_opaque`, `fs_water`); `PipelineDescription::{vertex,fragment}_entry` picks the
pair. `cull.spv`'s single entry is `cull`.

## Why Slang (not WGSL)

The bindless texture arrays are runtime-sized (`OpTypeRuntimeArray`), which needs
the SPIR-V `RuntimeDescriptorArray` capability + `SPV_EXT_descriptor_indexing`. The
old WGSL→naga path emitted the array but not that capability, so modules were
rejected on device. Slang emits it natively, and the naga dependency is gone.

## Future: shaders in Rust (rust-gpu)

A possible next step is authoring shaders in Rust via rust-gpu (one language across
CPU + GPU, shared struct definitions). Not planned; the shape stays the same (a
build-time compile producing `.spv`, consumed unchanged through `shader_module`).
Blockers: a pinned nightly, descriptor-indexing/bindless coverage, and a heavier
toolchain than one `slangc` call.
