//! The neutral font-atlas contract: what a renderer host needs from the UI's font
//! to upload its glyph coverage atlas — nothing about shaping or layout (those stay
//! in the UI's text engine). The `Host` takes a `&dyn FontAtlas` so it never names
//! the concrete `default_2d::Font`.

/// A source of the UI glyph atlas the renderer uploads: the R8 coverage pixels, the
/// ceiling the GPU's max texture size allows, and a version that bumps when newly
/// baked glyphs change the pixels (the host re-uploads on a change).
pub trait FontAtlas {
    /// Raises the atlas height ceiling (the renderer passes its GPU max), so the
    /// atlas can grow up to what the hardware allows before evicting.
    fn set_max_atlas_height(&self, max_height: u32);

    /// Calls `f` with the current atlas pixels (R8), width and height — the bytes
    /// the host uploads as a texture. A `&mut dyn FnMut` (not a generic closure) so
    /// the trait stays object-safe behind `&dyn FontAtlas`.
    fn with_atlas(&self, f: &mut dyn FnMut(&[u8], u32, u32));

    /// The atlas version; bumps when a frame bakes new glyphs, cueing a re-upload.
    fn atlas_version(&self) -> u64;
}
