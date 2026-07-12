use crate::{Context, Result, vk};

/// 4-byte-aligned storage for an included SPIR-V binary, so its 1-aligned
/// `include_bytes!` bytes reinterpret as the `u32` words `vkCreateShaderModule`
/// wants. Wrapped at include time:
///
/// ```
/// use default_vulkan::Spirv;
///
/// static UI: &Spirv<[u8]> = &Spirv::new([0x03, 0x02, 0x23, 0x07]);
/// assert_eq!(UI.words().len(), 1);
/// ```
///
/// Built-in shaders are Slang, precompiled to `.spv` by `build.rs` — never
/// compiled at runtime (a scene brings its own SPIR-V; see [`shader_module`]).
#[repr(C, align(4))]
pub struct Spirv<T: ?Sized>(T);

impl<const N: usize> Spirv<[u8; N]> {
    /// Wraps an included SPIR-V binary: `Spirv::new(*include_bytes!(...))`.
    pub const fn new(bytes: [u8; N]) -> Self {
        Self(bytes)
    }
}

impl Spirv<[u8]> {
    /// The SPIR-V as the `u32` words [`shader_module`] takes.
    pub fn words(&self) -> &[u32] {
        // SAFETY: `align(4)` makes the bytes word-aligned, and valid SPIR-V is
        // always a whole number of 32-bit words.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast::<u32>(), self.0.len() / 4) }
    }
}

/// Creates a Vulkan shader module from a SPIR-V word stream. The built-in
/// pipelines pass a precompiled [`Spirv::words`] blob; an app-owned scene passes
/// its own SPIR-V (e.g. MojoShader-translated game shaders) through the same door.
pub fn shader_module(device: &ash::Device, spirv: &[u32]) -> Result<vk::ShaderModule> {
    let create_info = vk::ShaderModuleCreateInfo::default().code(spirv);
    unsafe {
        device
            .create_shader_module(&create_info, None)
            .context("failed to create the shader module")
    }
}
