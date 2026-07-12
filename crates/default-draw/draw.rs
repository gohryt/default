//! Backend-agnostic 2D draw primitives — the narrow waist between `default-2d`
//! (produces draw data) and a renderer backend (uploads and draws it). Depends
//! only on `glam`, so the UI layer stays testable without a GPU.
#![feature(allocator_api)]

// The framework is Linux/Windows-only (the renderer/runtime backends are io_uring +
// Vulkan/Wayland and IOCP + Win32). This is the graphics-stack root every UI crate
// depends on, so a non-target build stops here with a clear message.
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
compile_error!("the default framework targets only Linux and Windows");

#[cfg(test)]
mod draw_test;

use std::{
    alloc::{AllocError, Allocator, Global, Layout},
    ptr::NonNull,
    rc::Rc,
};

/// A runtime-dispatched allocator handle, the C++ PMR `polymorphic_allocator`
/// shape: one concrete type, so `Vec<T, Alloc>` is not monomorphized per
/// allocator. `Custom` dispatches to any injected [`Allocator`].
#[derive(Clone, Default)]
pub enum Alloc {
    #[default]
    Global,
    Custom(Rc<dyn Allocator>),
}

// SAFETY: each arm forwards to a sound `Allocator`, and a `Vec<T, Alloc>` holds one
// fixed `Alloc` clone for life, so every `deallocate`/`grow`/`shrink` pairs with the
// same arm that did the `allocate`. `grow`/`grow_zeroed`/`shrink` forward to the
// inner allocator's own resize (not the trait's realloc-style defaults), so a custom
// allocator that grows a block in place is used as such; each forwards under the same
// preconditions the trait method already requires.
unsafe impl Allocator for Alloc {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        match self {
            Alloc::Global => Global.allocate(layout),
            Alloc::Custom(a) => a.allocate(layout),
        }
    }

    fn allocate_zeroed(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        match self {
            Alloc::Global => Global.allocate_zeroed(layout),
            Alloc::Custom(a) => a.allocate_zeroed(layout),
        }
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        match self {
            Alloc::Global => unsafe { Global.deallocate(ptr, layout) },
            Alloc::Custom(a) => unsafe { a.deallocate(ptr, layout) },
        }
    }

    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        match self {
            Alloc::Global => unsafe { Global.grow(ptr, old_layout, new_layout) },
            Alloc::Custom(a) => unsafe { a.grow(ptr, old_layout, new_layout) },
        }
    }

    unsafe fn grow_zeroed(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        match self {
            Alloc::Global => unsafe { Global.grow_zeroed(ptr, old_layout, new_layout) },
            Alloc::Custom(a) => unsafe { a.grow_zeroed(ptr, old_layout, new_layout) },
        }
    }

    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old_layout: Layout,
        new_layout: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        match self {
            Alloc::Global => unsafe { Global.shrink(ptr, old_layout, new_layout) },
            Alloc::Custom(a) => unsafe { a.shrink(ptr, old_layout, new_layout) },
        }
    }
}

/// The 2D vector used throughout the UI — re-exported from `glam` so every layer
/// shares one math type.
pub use glam::Vec2;

/// A linear-space RGBA color, components in `0.0..=1.0`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Color {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl Color {
    pub const TRANSPARENT: Color = Color::rgba(0.0, 0.0, 0.0, 0.0);
    pub const BLACK: Color = Color::rgb(0.0, 0.0, 0.0);
    pub const WHITE: Color = Color::rgb(1.0, 1.0, 1.0);

    pub const fn rgba(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }

    pub const fn rgb(r: f32, g: f32, b: f32) -> Self {
        Self::rgba(r, g, b, 1.0)
    }

    /// The same colour at a different alpha — for deriving a translucent tint from a
    /// solid theme colour (e.g. a selection highlight from the accent) so it tracks
    /// the source instead of being a frozen literal.
    pub const fn with_alpha(self, a: f32) -> Self {
        Self { a, ..self }
    }

    /// Packed to unorm8 per channel — the vertex format the GPU expands back to
    /// `0..=1` floats.
    fn to_unorm8(self) -> [u8; 4] {
        let pack = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        [pack(self.r), pack(self.g), pack(self.b), pack(self.a)]
    }
}

/// An axis-aligned rectangle in pixel coordinates, origin top-left, y down.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub size: Vec2,
}

impl Rect {
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            size: Vec2::new(width, height),
        }
    }

    /// A rect at `origin` with `size` — the common element form (`origin`/`size`
    /// fields straight to a rect).
    pub const fn at(origin: Vec2, size: Vec2) -> Self {
        Self {
            x: origin.x,
            y: origin.y,
            size,
        }
    }

    pub fn right(&self) -> f32 {
        self.x + self.size.x
    }

    pub fn bottom(&self) -> f32 {
        self.y + self.size.y
    }

    pub fn contains(&self, px: f32, py: f32) -> bool {
        px >= self.x && px < self.right() && py >= self.y && py < self.bottom()
    }

    /// The overlap of two rectangles, clamped to a zero-size box when they don't
    /// overlap. A clip narrows down the tree, never widens past an ancestor.
    pub fn intersect(&self, other: &Rect) -> Rect {
        let x = self.x.max(other.x);
        let y = self.y.max(other.y);
        let width = (self.right().min(other.right()) - x).max(0.0);
        let height = (self.bottom().min(other.bottom()) - y).max(0.0);
        Rect::new(x, y, width, height)
    }
}

/// A single UI vertex. Packed to 16 bytes (pos f32×2, uv unorm16×2, color
/// unorm8×4) to halve vertex-fetch bandwidth; the GPU expands uv/color back to
/// floats. Layout matches the renderer's vertex input.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex2d {
    pub pos: [f32; 2],
    pub uv: [u16; 2],
    pub color: [u8; 4],
}

/// An opaque renderer texture name a [`DrawList`] batch samples — a newtype so a
/// real image id can't be confused with an arbitrary integer.
/// [`ATLAS`](Self::ATLAS) (`0`) is the R8 coverage atlas (text + solid quads);
/// any other id is an RGBA image the renderer handed out (an RTT viewport, a
/// cached 2D layer).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImageId(pub u32);

impl ImageId {
    /// The coverage atlas — text + solid quads, and what [`DrawList::image`]
    /// restores after an image quad.
    pub const ATLAS: ImageId = ImageId(0);
}

/// A contiguous run of indices sharing a clip (scissor) rectangle and a
/// [`texture`](Self::texture) id (see [`ImageId`]).
#[derive(Clone, Copy, Debug)]
pub struct Batch {
    pub clip: Rect,
    pub texture: u32,
    pub index_start: u32,
    pub index_count: u32,
}

/// A clip rect large enough to cover any window — the default "no clip".
const UNCLIPPED: Rect = Rect::new(-1.0e6, -1.0e6, 2.0e6, 2.0e6);

/// A frame's triangles as an indexed vertex list split into clip/texture
/// batches.
#[derive(Clone)]
pub struct DrawList {
    pub vertices: Vec<Vertex2d, Alloc>,
    pub indices: Vec<u32, Alloc>,
    pub batches: Vec<Batch, Alloc>,
    current_clip: Rect,
    current_texture: u32,
    batch_start: u32,
    /// DPI scale (physical px per logical px) — sizes pixel-exact details like circle
    /// anti-aliasing. Set per frame by the host; defaults to `1.0`.
    scale: f32,
}

impl DrawList {
    /// A draw list whose buffers allocate through `alloc` (the caller-controlled
    /// allocation seam).
    pub fn new_in(alloc: Alloc) -> Self {
        Self {
            vertices: Vec::new_in(alloc.clone()),
            indices: Vec::new_in(alloc.clone()),
            batches: Vec::new_in(alloc),
            current_clip: UNCLIPPED,
            current_texture: 0,
            batch_start: 0,
            scale: 1.0,
        }
    }

    pub fn clear(&mut self) {
        self.vertices.clear();
        self.indices.clear();
        self.batches.clear();
        self.current_clip = UNCLIPPED;
        self.current_texture = 0;
        self.batch_start = 0;
        // `scale` persists across clears — the host sets it once per frame.
    }

    /// Sets the DPI scale for pixel-exact details (circle AA). The host calls this
    /// each frame before the UI paints; defaults to `1.0`.
    pub fn set_scale(&mut self, scale: f32) {
        self.scale = scale.max(0.01);
    }

    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    /// Scissors subsequent quads to `clip`. Re-setting the current clip is a
    /// no-op (not a batch split), so callers may restate it freely.
    pub fn set_clip(&mut self, clip: Rect) {
        if clip == self.current_clip {
            return;
        }
        self.flush_batch();
        self.current_clip = clip;
    }

    /// The clip the next quad would be scissored to — a container saves it,
    /// narrows it for its children, then restores it so the clip nests.
    pub fn clip(&self) -> Rect {
        self.current_clip
    }

    /// Samples `texture` (`0` = the coverage atlas) for subsequent quads.
    /// Re-setting the current texture is a no-op, like [`set_clip`](Self::set_clip).
    pub fn set_texture(&mut self, image: ImageId) {
        if image.0 == self.current_texture {
            return;
        }
        self.flush_batch();
        self.current_texture = image.0;
    }

    /// Closes the current batch — call once after building, before reading
    /// [`batches`](Self::batches).
    pub fn finish(&mut self) {
        self.flush_batch();
    }

    fn flush_batch(&mut self) {
        let index_count = self.indices.len() as u32 - self.batch_start;
        if index_count > 0 {
            self.batches.push(Batch {
                clip: self.current_clip,
                texture: self.current_texture,
                index_start: self.batch_start,
                index_count,
            });
        }
        self.batch_start = self.indices.len() as u32;
    }

    /// A solid-color rectangle (zero UV — the renderer treats it as a solid fill).
    pub fn quad(&mut self, rect: Rect, color: Color) {
        self.quad_uv(rect, [0.0, 0.0], [0.0, 0.0], color);
    }

    /// Strokes `rect`'s outline with `thickness`-wide edges that sit on its
    /// bounds (a 1px border, a focus ring, a card edge).
    pub fn stroke_rect(&mut self, rect: Rect, thickness: f32, color: Color) {
        let t = thickness;
        self.quad(Rect::new(rect.x, rect.y, rect.size.x, t), color);
        self.quad(
            Rect::new(rect.x, rect.y + rect.size.y - t, rect.size.x, t),
            color,
        );
        self.quad(Rect::new(rect.x, rect.y, t, rect.size.y), color);
        self.quad(
            Rect::new(rect.x + rect.size.x - t, rect.y, t, rect.size.y),
            color,
        );
    }

    /// A rectangle textured with the atlas region `uv_min..uv_max` (normalized).
    pub fn quad_uv(&mut self, rect: Rect, uv_min: [f32; 2], uv_max: [f32; 2], color: Color) {
        let base = self.vertices.len() as u32;
        let color = color.to_unorm8();
        // Normalized UVs, so unorm16 quantization stays well under half a texel.
        let uv = |v: f32| (v.clamp(0.0, 1.0) * 65535.0).round() as u16;
        let (u0, v0) = (uv(uv_min[0]), uv(uv_min[1]));
        let (u1, v1) = (uv(uv_max[0]), uv(uv_max[1]));
        let (l, t, r, b) = (rect.x, rect.y, rect.right(), rect.bottom());
        self.vertices.extend_from_slice(&[
            Vertex2d {
                pos: [l, t],
                uv: [u0, v0],
                color,
            },
            Vertex2d {
                pos: [r, t],
                uv: [u1, v0],
                color,
            },
            Vertex2d {
                pos: [r, b],
                uv: [u1, v1],
                color,
            },
            Vertex2d {
                pos: [l, b],
                uv: [u0, v1],
                color,
            },
        ]);
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base + 2, base + 3, base]);
    }

    /// A rectangle filled with image `texture` over the full `0..1` UV range,
    /// modulated by `color` ([`Color::WHITE`] draws it unchanged). The quad is
    /// its own batch and the texture resets to the atlas after.
    pub fn image(&mut self, rect: Rect, image: ImageId, color: Color) {
        self.set_texture(image);
        self.quad_uv(rect, [0.0, 0.0], [1.0, 1.0], color);
        self.set_texture(ImageId::ATLAS);
    }

    /// The edge feather width in *logical* px for an anti-aliased circle — one
    /// physical pixel, so the AA stays ~1px crisp regardless of DPI.
    fn circle_aa(&self) -> f32 {
        1.0 / self.scale
    }

    /// Rim segments for a circle of `radius`: ~one per 2 *physical* px of
    /// circumference (clamped), so it reads as round at any size or DPI.
    fn circle_segments(&self, radius: f32) -> u32 {
        (std::f32::consts::TAU * radius * self.scale / 2.0).clamp(24.0, 360.0) as u32
    }

    /// A solid-filled, anti-aliased circle: a centre fan out to `radius`, ringed by a
    /// 1px fringe that fades to transparent (so the edge is smooth, not stair-stepped).
    /// Zero UV — a solid fill like [`quad`](Self::quad).
    pub fn circle(&mut self, center: Vec2, radius: f32, color: Color) {
        if radius <= 0.0 {
            return;
        }
        let solid = color.to_unorm8();
        let mut faded = solid;
        faded[3] = 0; // straight-alpha fade-out at the edge
        let aa = self.circle_aa();
        let segments = self.circle_segments(radius);
        let base = self.vertices.len() as u32;
        self.vertices.push(Vertex2d {
            pos: [center.x, center.y],
            uv: [0, 0],
            color: solid,
        });
        // Per angle: a solid rim vertex, then a faded fringe vertex one AA-width out.
        for i in 0..segments {
            let theta = std::f32::consts::TAU * i as f32 / segments as f32;
            let (c, s) = (theta.cos(), theta.sin());
            self.vertices.push(Vertex2d {
                pos: [center.x + radius * c, center.y + radius * s],
                uv: [0, 0],
                color: solid,
            });
            self.vertices.push(Vertex2d {
                pos: [center.x + (radius + aa) * c, center.y + (radius + aa) * s],
                uv: [0, 0],
                color: faded,
            });
        }
        for i in 0..segments {
            let j = (i + 1) % segments;
            let (rim_i, fringe_i) = (base + 1 + 2 * i, base + 2 + 2 * i);
            let (rim_j, fringe_j) = (base + 1 + 2 * j, base + 2 + 2 * j);
            // Fan triangle to the centre, then the fringe quad.
            self.indices.extend_from_slice(&[base, rim_i, rim_j]);
            self.indices
                .extend_from_slice(&[rim_i, fringe_i, rim_j, rim_j, fringe_i, fringe_j]);
        }
    }

    /// A stroked, anti-aliased circle outline of width `thickness` — a ring between
    /// `radius - thickness` and `radius`, with both edges feathered (4 radii per
    /// angle: `inner-AA`, `inner`, `outer`, `outer+AA`, faded at the two extremes).
    pub fn circle_outline(&mut self, center: Vec2, radius: f32, thickness: f32, color: Color) {
        if radius <= 0.0 || thickness <= 0.0 {
            return;
        }
        let solid = color.to_unorm8();
        let mut faded = solid;
        faded[3] = 0;
        let aa = self.circle_aa();
        let inner = (radius - thickness).max(0.0);
        let radii = [
            ((inner - aa).max(0.0), faded),
            (inner, solid),
            (radius, solid),
            (radius + aa, faded),
        ];
        let segments = self.circle_segments(radius);
        let base = self.vertices.len() as u32;
        for i in 0..segments {
            let theta = std::f32::consts::TAU * i as f32 / segments as f32;
            let (c, s) = (theta.cos(), theta.sin());
            for (r, color) in radii {
                self.vertices.push(Vertex2d {
                    pos: [center.x + r * c, center.y + r * s],
                    uv: [0, 0],
                    color,
                });
            }
        }
        // Three bands between the four ring vertices (inner fringe, core, outer fringe).
        for i in 0..segments {
            let (a, b) = (base + 4 * i, base + 4 * ((i + 1) % segments));
            for band in 0..3 {
                self.indices.extend_from_slice(&[
                    a + band,
                    a + band + 1,
                    b + band,
                    b + band,
                    a + band + 1,
                    b + band + 1,
                ]);
            }
        }
    }

    /// The vertex buffer as raw bytes, for upload.
    pub fn vertex_bytes(&self) -> &[u8] {
        slice_bytes(&self.vertices)
    }

    /// The index buffer as raw bytes, for upload.
    pub fn index_bytes(&self) -> &[u8] {
        slice_bytes(&self.indices)
    }
}

/// Reinterprets a slice of POD as raw bytes for GPU upload. `T: bytemuck::Pod`
/// rules out implicit padding (uninit bytes must never be read); a renderer
/// derives `Pod`/`Zeroable` on its GPU structs and uploads through this.
pub fn slice_bytes<T: bytemuck::Pod>(slice: &[T]) -> &[u8] {
    bytemuck::cast_slice(slice)
}
