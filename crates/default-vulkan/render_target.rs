use crate::{
    Image, MemoryAllocator, MemoryUsage, ResourceState, Result, color_subresource_range,
    create_image_view, create_sampled_color_target, subresource_range, vk,
};

/// Depth format for the offscreen viewport target — the depth attachment a
/// [`Pass3d`](crate::Pass3d) renders into. A core contract of the render
/// target (the depth image is created here), so the scene pipelines and this
/// target agree on one format.
pub const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;

/// An offscreen render target for a 3D viewport: a colour image (drawn by the
/// scene pass, sampled by the UI pass as a composite quad) plus its own depth
/// buffer, sized to the widget rectangle — so the viewport gets the right aspect
/// ratio independently of the window. Texture-backed and single-buffered; explicit
/// renderer barriers order the per-frame hazards (the next scene write waits on the
/// previous UI sample), so one image and one bindless slot suffice.
pub struct RenderTarget {
    pub color: Image,
    pub color_view: vk::ImageView,
    pub depth: Image,
    pub depth_view: vk::ImageView,
    /// Mid-frame copies of the opaque scene's colour and depth, sampled by water
    /// materials for refraction / soft edges (filled between the opaque and water
    /// segments — see the renderer's viewport pass).
    pub scene_color: Image,
    pub scene_color_view: vk::ImageView,
    pub scene_depth: Image,
    pub scene_depth_view: vk::ImageView,
    pub extent: vk::Extent2D,
    /// Render-graph sync state, tracked across frames so the next frame's write
    /// is ordered after this frame's composite read automatically.
    pub color_state: ResourceState,
    pub depth_state: ResourceState,
    pub scene_color_state: ResourceState,
    pub scene_depth_state: ResourceState,
}

impl RenderTarget {
    /// Allocates the color (`color_format`, sampled + color attachment) and
    /// depth images at `extent`, with matching views.
    pub(crate) fn new(
        device: &ash::Device,
        allocator: &mut MemoryAllocator,
        extent: vk::Extent2D,
        color_format: vk::Format,
    ) -> Result<Self> {
        // Build images and views, unwinding anything already created if a later
        // step fails (`destroy_image` consumes the `Image`, so clean up by value).
        let (color, color_view) =
            create_sampled_color_target(device, allocator, extent, color_format)?;

        // The depth buffer is also a transfer source so the opaque scene's depth
        // can be copied into `scene_depth` for water to sample.
        let depth = match allocator.create_image(
            extent.width,
            extent.height,
            1,
            DEPTH_FORMAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            MemoryUsage::GpuOnly,
            // Paired with the color target above: dedicated, recreated on resize.
            true,
        ) {
            Ok(depth) => depth,
            Err(error) => {
                unsafe { device.destroy_image_view(color_view, None) };
                allocator.destroy_image(color);
                return Err(error);
            }
        };
        let cleanup2 = |allocator: &mut MemoryAllocator, color: Image, depth: Image| {
            unsafe { device.destroy_image_view(color_view, None) };
            allocator.destroy_image(color);
            allocator.destroy_image(depth);
        };
        let depth_view = match create_image_view(
            device,
            depth.handle,
            DEPTH_FORMAT,
            subresource_range(vk::ImageAspectFlags::DEPTH, 0, 1),
        ) {
            Ok(view) => view,
            Err(error) => {
                cleanup2(allocator, color, depth);
                return Err(error);
            }
        };

        // Scene-capture targets: copy destinations, sampled by water. Built last
        // so an early failure above unwinds without them.
        let scene = SceneCapture::new(device, allocator, extent, color_format);
        let scene = match scene {
            Ok(scene) => scene,
            Err(error) => {
                unsafe {
                    device.destroy_image_view(color_view, None);
                    device.destroy_image_view(depth_view, None);
                }
                allocator.destroy_image(color);
                allocator.destroy_image(depth);
                return Err(error);
            }
        };

        Ok(Self {
            color,
            color_view,
            depth,
            depth_view,
            scene_color: scene.color,
            scene_color_view: scene.color_view,
            scene_depth: scene.depth,
            scene_depth_view: scene.depth_view,
            extent,
            color_state: ResourceState::undefined(),
            depth_state: ResourceState::undefined(),
            scene_color_state: ResourceState::undefined(),
            scene_depth_state: ResourceState::undefined(),
        })
    }

    pub(crate) unsafe fn destroy(self, device: &ash::Device, allocator: &mut MemoryAllocator) {
        unsafe {
            device.destroy_image_view(self.color_view, None);
            device.destroy_image_view(self.depth_view, None);
            device.destroy_image_view(self.scene_color_view, None);
            device.destroy_image_view(self.scene_depth_view, None);
        }
        allocator.destroy_image(self.color);
        allocator.destroy_image(self.depth);
        allocator.destroy_image(self.scene_color);
        allocator.destroy_image(self.scene_depth);
    }
}

/// The scene-capture image pair (colour + depth), copy destinations that water
/// materials sample. Both are `TRANSFER_DST | SAMPLED` at the viewport size.
struct SceneCapture {
    color: Image,
    color_view: vk::ImageView,
    depth: Image,
    depth_view: vk::ImageView,
}

impl SceneCapture {
    fn new(
        device: &ash::Device,
        allocator: &mut MemoryAllocator,
        extent: vk::Extent2D,
        color_format: vk::Format,
    ) -> Result<Self> {
        let color = allocator.create_image(
            extent.width,
            extent.height,
            1,
            color_format,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            MemoryUsage::GpuOnly,
            true,
        )?;
        let color_view = match create_image_view(
            device,
            color.handle,
            color_format,
            color_subresource_range(),
        ) {
            Ok(view) => view,
            Err(error) => {
                allocator.destroy_image(color);
                return Err(error);
            }
        };
        let depth = match allocator.create_image(
            extent.width,
            extent.height,
            1,
            DEPTH_FORMAT,
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            MemoryUsage::GpuOnly,
            true,
        ) {
            Ok(depth) => depth,
            Err(error) => {
                unsafe { device.destroy_image_view(color_view, None) };
                allocator.destroy_image(color);
                return Err(error);
            }
        };
        let depth_view = match create_image_view(
            device,
            depth.handle,
            DEPTH_FORMAT,
            subresource_range(vk::ImageAspectFlags::DEPTH, 0, 1),
        ) {
            Ok(view) => view,
            Err(error) => {
                unsafe { device.destroy_image_view(color_view, None) };
                allocator.destroy_image(color);
                allocator.destroy_image(depth);
                return Err(error);
            }
        };
        Ok(Self {
            color,
            color_view,
            depth,
            depth_view,
        })
    }
}
