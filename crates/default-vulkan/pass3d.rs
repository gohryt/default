//! The seam between the 2D core renderer and a 3D scene pass: the core owns the
//! offscreen viewport target and composites its result as the UI viewport image;
//! an implementor records the 3D work (cull → opaque + materials → water) into
//! the shared command buffer (Bevy's `Node::run` analog).
use crate::{Device, MemoryAllocator, RenderContext, RenderTarget, vk};

/// A 3D scene pass the core renderer drives into its offscreen viewport target.
/// Implemented by an app-owned scene (`default-3d`'s `Scene`), which the renderer
/// reaches only through this trait.
pub trait Pass3d {
    /// Records the 3D pass into the offscreen `viewport` for this frame, framed
    /// from `camera_index` (the app's per-viewport camera, falling back to the
    /// single camera when no per-viewport set exists). Called once per viewport
    /// that needs rendering — see [`is_dirty`](Self::is_dirty).
    fn record_offscreen(
        &mut self,
        ctx: &RenderContext,
        command_buffer: vk::CommandBuffer,
        frame_index: usize,
        viewport: &mut RenderTarget,
        camera_index: usize,
    );
    /// Records the scene **directly** into a caller-provided color + depth
    /// attachment — the *direct* path for a 3D-root window (the swapchain image +
    /// a window-sized depth buffer), skipping the offscreen viewport and its
    /// composite. The caller owns the attachment layout transitions (swapchain →
    /// color/present, depth → depth-attachment); this records only the render
    /// pass. **Opaque-only**: water needs the offscreen scene-capture buffers, so
    /// a scene with water must use the offscreen
    /// [`record_offscreen`](Self::record_offscreen) path.
    /// Default: a no-op (a scene with no direct path).
    fn record_direct(
        &mut self,
        ctx: &RenderContext,
        command_buffer: vk::CommandBuffer,
        frame_index: usize,
        color_view: vk::ImageView,
        depth_view: vk::ImageView,
        region: vk::Rect2D,
    ) {
        let _ = (
            ctx,
            command_buffer,
            frame_index,
            color_view,
            depth_view,
            region,
        );
    }
    /// Whether the scene must be re-rendered this frame — the renderer skips
    /// [`record_offscreen`](Self::record_offscreen) (and the whole 3D pass) when this is `false`,
    /// compositing the cached viewport texture as-is.
    fn is_dirty(&self) -> bool;
    /// Advances any in-flight GPU streaming once per frame (a freshly uploaded
    /// scene, a queued draw-state rebuild, streamed meshes/textures), freeing
    /// retired resources whose frame-fence window has passed. Returns whether
    /// the scene *became* re-renderable this call — the renderer's cue to mark
    /// the viewport dirty. Driven on the renderer's monotonic frame counter.
    fn poll(
        &mut self,
        device: &Device,
        allocator: &mut MemoryAllocator,
        queue: &crate::SharedQueue,
        queue_family_index: u32,
        frame_counter: u64,
    ) -> bool;
    /// Frees GPU resources.
    fn destroy(&mut self, device: &Device, allocator: &mut MemoryAllocator);
}
