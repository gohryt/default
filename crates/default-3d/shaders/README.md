# Shaders

`scene.slang` / `cull.slang` (and their compiled `.spv` blobs) for the 3D scene
pass. Authored in Slang, compiled to SPIR-V via the crate's `build.rs` script.

See [`crates/default-vulkan/shaders/README.md`](../../default-vulkan/shaders/README.md)
for the full shader pipeline: layout, recompiling, why Slang, and the
hypothetical future migration to rust-gpu.
