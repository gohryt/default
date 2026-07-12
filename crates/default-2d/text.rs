//! Text rendering: glyphs rasterized lazily into a growing R8 coverage atlas,
//! plus left-to-right glyph layout appending textured quads to a [`DrawList`].
//! Quads carry the atlas UV; the renderer multiplies vertex alpha by coverage.
//! Texel `(0, 0)` is kept white so solid quads (UV `(0, 0)`) sample opaque.
//!
//! **Faces share one atlas.** A [`Font`] holds one or more faces (the primary,
//! plus extras via [`FontManager`](crate::FontManager)) keyed by `(face, char)`
//! in one atlas — an icon font is just a face at Private-Use codepoints. The
//! default-face API targets face 0; the `_face` variants pick by [`FontId`].
//!
//! **Lazy bake + growth.** Primary-face ASCII is pre-baked; other glyphs bake on
//! first measure/draw. The atlas grows (doubling height) only *between* frames —
//! UVs are normalized against the height, so a mid-frame grow would invalidate
//! already-emitted quads. A glyph that doesn't fit is queued for the next
//! `flush_pending` (its metrics are correct immediately,
//! so layout never jumps). Hosts re-upload via [`with_atlas`](Font::with_atlas)
//! when [`atlas_version`](Font::atlas_version) changes.

use std::{
    cell::RefCell,
    collections::HashMap,
    path::Path,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use anyhow::{Context, Result, anyhow, bail};
use default_draw::{Color, DrawList, Rect};
use fontdue::{Font as FontdueFont, FontSettings};

/// Fixed atlas width; only the height grows.
const ATLAS_WIDTH: usize = 512;
/// One-texel gutter between glyphs (and a border, so `(0,0)` stays reserved).
const PADDING: usize = 1;
/// ASCII glyphs of the *primary* face are stored in a direct-indexed table
/// (`char as usize`) — a per-character array lookup instead of hashing;
/// everything else (other faces, non-ASCII) goes through a `HashMap`.
const GLYPH_TABLE_LEN: usize = 128;
/// Initial atlas height; doubles as needed (ASCII baking may grow it already).
const INITIAL_ATLAS_HEIGHT: usize = 64;
/// Default ceiling on atlas height — the `maxImageDimension2D` every Vulkan
/// device is guaranteed to support. A host that knows the real device limit
/// raises it via [`Font::set_max_atlas_height`], so atlas growth is bounded
/// by hardware, not by this constant.
const DEFAULT_MAX_ATLAS_HEIGHT: usize = 4096;

/// Globally unique, monotonically increasing atlas version stamps. Process-wide
/// so two `Font` instances (multi-window, rescale) can never alias versions —
/// a host comparing a stored version against a *new* font always re-uploads.
static ATLAS_VERSION: AtomicU64 = AtomicU64::new(1);

fn next_version() -> u64 {
    ATLAS_VERSION.fetch_add(1, Ordering::Relaxed)
}

/// Selects a face within a multi-face [`Font`]. [`FontId::DEFAULT`] (`0`) is the
/// primary UI font; additional faces (an extra text font, an icon font) get ids
/// `1`, `2`, … in registration order — see [`FontManager::add`](crate::FontManager::add).
/// An id past the font's faces falls back to the primary, so a stale id renders
/// in the default font rather than panicking.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct FontId(pub usize);

impl FontId {
    /// The primary UI font.
    pub const DEFAULT: FontId = FontId(0);
}

/// A glyph's table entry: its atlas pixel rectangle (once packed) and its
/// placement metrics in logical pixels.
#[derive(Clone, Copy)]
struct Glyph {
    /// Top-left pixel position in the atlas. `None` while the glyph waits for
    /// the atlas to grow, or forever when it has no pixels (space, control-free
    /// blanks, or a glyph that can never fit).
    pos: Option<(u32, u32)>,
    /// Coverage bitmap size in physical pixels (`0` for blank glyphs).
    pw: u32,
    ph: u32,
    // Placement metrics, in logical pixels.
    width: f32,
    height: f32,
    xmin: f32,
    ymin: f32,
    advance: f32,
    /// The frame epoch this glyph was last measured/drawn at — the LRU key.
    /// A glyph used in the current epoch is *pinned* (never evicted this frame,
    /// so a UV already emitted stays valid); older glyphs are eviction fodder.
    last_used: u64,
}

/// A rasterized glyph whose bitmap waits for the atlas to grow before it can
/// be packed (its metrics are already in the table). Carries its face so the
/// between-frames flush can find the right table entry.
struct Pending {
    face: usize,
    ch: char,
    bitmap: Vec<u8>,
}

/// A free rectangle returned to the [`Allocator`] when a glyph is evicted —
/// `(x, y, width, height)` in atlas pixels.
type FreeRect = (usize, usize, usize, usize);

/// A shelf packer with a free list — the placement half of the atlas, kept pure
/// (no pixels) for direct unit tests. New glyphs reuse a fitting freed slot
/// (first-fit) before appending past the shelf cursor, so LRU eviction reclaims
/// space without growing. A freed slot is reused whole (fine — evicted glyphs
/// re-bake at the same size).
struct Allocator {
    /// Current atlas height — what glyph UVs are normalized against; only grows.
    capacity: usize,
    // Shelf cursor for fresh placement past the reused free slots.
    cursor_x: usize,
    cursor_y: usize,
    shelf_height: usize,
    /// Slots freed by eviction, reused before the cursor advances.
    free: Vec<FreeRect>,
}

impl Allocator {
    fn new() -> Self {
        Self {
            capacity: INITIAL_ATLAS_HEIGHT,
            cursor_x: PADDING,
            cursor_y: PADDING,
            shelf_height: 0,
            free: Vec::new(),
        }
    }

    /// Reserves a `pw`×`ph` spot — a freed slot that fits (first-fit), else fresh
    /// space past the shelf cursor — or `None` when it does not fit the current
    /// capacity (the caller then evicts or grows).
    fn alloc(&mut self, pw: usize, ph: usize) -> Option<(usize, usize)> {
        if let Some(index) = self
            .free
            .iter()
            .position(|&(_, _, fw, fh)| fw >= pw && fh >= ph)
        {
            let (x, y, ..) = self.free.swap_remove(index);
            return Some((x, y));
        }
        let (mut x, mut y, mut shelf) = (self.cursor_x, self.cursor_y, self.shelf_height);
        if x + pw + PADDING > ATLAS_WIDTH {
            x = PADDING;
            y += shelf + PADDING;
            shelf = 0;
        }
        if y + ph + PADDING > self.capacity {
            return None;
        }
        self.cursor_x = x + pw + PADDING;
        self.cursor_y = y;
        self.shelf_height = shelf.max(ph);
        Some((x, y))
    }

    /// Returns an evicted glyph's slot to the free list for reuse.
    fn free(&mut self, x: usize, y: usize, pw: usize, ph: usize) {
        self.free.push((x, y, pw, ph));
    }

    /// Doubles the capacity (clamped to `max`); `false` when already at the
    /// ceiling. Existing placements keep their positions — the atlas only
    /// extends downward.
    fn grow(&mut self, max: usize) -> bool {
        if self.capacity >= max {
            return false;
        }
        self.capacity = (self.capacity * 2).min(max);
        true
    }
}

/// The mutable glyph cache behind the `Font`'s lazy-baking API. Shared by every
/// face of a [`Font`]; glyphs are keyed by `(face, char)`.
struct Atlas {
    /// `ATLAS_WIDTH * alloc.capacity` coverage bytes; zeros where nothing is packed.
    pixels: Vec<u8>,
    /// Shelf packer + free list — placement, and the atlas height (its
    /// `capacity`, what glyph UVs are normalized against; only changes between
    /// frames in [`Font::flush_pending`] or via eviction-freed reuse).
    alloc: Allocator,
    /// Direct-indexed table for the *primary* face's ASCII range (the hot
    /// path); `None` for unbaked entries.
    ascii: Vec<Option<Glyph>>,
    /// Every other face's glyphs, and the primary face's non-ASCII, keyed by
    /// `(face, char)`.
    extra: HashMap<(usize, char), Glyph>,
    /// Glyphs awaiting atlas growth.
    pending: Vec<Pending>,
    /// Ceiling for [`grow`](Self::grow): the guaranteed-minimum
    /// [`DEFAULT_MAX_ATLAS_HEIGHT`] until the host raises it to the device's
    /// real limit via [`Font::set_max_atlas_height`].
    max_height: usize,
    /// Bumped (to a globally fresh stamp) whenever pixels or capacity change.
    version: u64,
    /// Monotonic frame counter (bumped by [`Font::flush_pending`] each frame) —
    /// the LRU clock. A glyph touched at the current epoch is pinned.
    epoch: u64,
}

impl Atlas {
    fn new() -> Self {
        let mut pixels = vec![0u8; ATLAS_WIDTH * INITIAL_ATLAS_HEIGHT];
        // Reserve the top-left texel as opaque white for solid quads.
        pixels[0] = 255;
        Self {
            pixels,
            alloc: Allocator::new(),
            ascii: vec![None; GLYPH_TABLE_LEN],
            extra: HashMap::new(),
            pending: Vec::new(),
            max_height: DEFAULT_MAX_ATLAS_HEIGHT,
            version: next_version(),
            epoch: 0,
        }
    }

    /// Current atlas height (`Allocator::capacity`).
    fn capacity(&self) -> usize {
        self.alloc.capacity
    }

    /// Whether `(face, ch)` is stored in the primary-face ASCII fast-table
    /// rather than the `extra` map.
    fn in_ascii(face: usize, ch: char) -> Option<usize> {
        let index = ch as usize;
        (face == 0 && index < GLYPH_TABLE_LEN).then_some(index)
    }

    fn get(&self, face: usize, ch: char) -> Option<Glyph> {
        match Self::in_ascii(face, ch) {
            Some(index) => self.ascii[index],
            None => self.extra.get(&(face, ch)).copied(),
        }
    }

    fn insert(&mut self, face: usize, ch: char, glyph: Glyph) {
        match Self::in_ascii(face, ch) {
            Some(index) => self.ascii[index] = Some(glyph),
            None => {
                self.extra.insert((face, ch), glyph);
            }
        }
    }

    fn set_pos(&mut self, face: usize, ch: char, pos: (u32, u32)) {
        let slot = match Self::in_ascii(face, ch) {
            Some(index) => self.ascii[index].as_mut(),
            None => self.extra.get_mut(&(face, ch)),
        };
        if let Some(glyph) = slot {
            glyph.pos = Some(pos);
        }
    }

    /// Reserves a `pw`×`ph` spot (reusing an evicted slot first), or `None` when
    /// it does not fit the current capacity.
    fn pack(&mut self, pw: usize, ph: usize) -> Option<(usize, usize)> {
        self.alloc.alloc(pw, ph)
    }

    /// Doubles the capacity (clamped to [`max_height`](Self::max_height));
    /// `false` when already at the ceiling. Existing pixels keep their
    /// positions — the atlas only extends downward.
    fn grow(&mut self) -> bool {
        if !self.alloc.grow(self.max_height) {
            return false;
        }
        self.pixels.resize(ATLAS_WIDTH * self.alloc.capacity, 0);
        true
    }

    /// Marks `(face, ch)` used at the current epoch — pins it against eviction
    /// this frame. Called on every measure/draw hit (a baked glyph is touched at
    /// bake time).
    fn touch(&mut self, face: usize, ch: char) {
        let epoch = self.epoch;
        let slot = match Self::in_ascii(face, ch) {
            Some(index) => self.ascii[index].as_mut(),
            None => self.extra.get_mut(&(face, ch)),
        };
        if let Some(glyph) = slot {
            glyph.last_used = epoch;
        }
    }

    /// Evicts the LRU *placed* glyph not touched this epoch (so the current frame's
    /// glyphs are safe), freeing its slot. `false` when all placed glyphs are
    /// pinned this frame — the caller then queues for the next grow. O(n); only the
    /// full-atlas slow path.
    fn evict_one(&mut self) -> bool {
        let epoch = self.epoch;
        let mut victim: Option<(usize, char, u64)> = None;
        let mut consider = |face: usize, ch: char, glyph: &Glyph| {
            if glyph.pos.is_some()
                && glyph.last_used != epoch
                && victim.is_none_or(|(_, _, lru)| glyph.last_used < lru)
            {
                victim = Some((face, ch, glyph.last_used));
            }
        };
        for (index, slot) in self.ascii.iter().enumerate() {
            if let Some(glyph) = slot {
                consider(0, char::from_u32(index as u32).unwrap_or('\0'), glyph);
            }
        }
        for (&(face, ch), glyph) in &self.extra {
            consider(face, ch, glyph);
        }
        let Some((face, ch, _)) = victim else {
            return false;
        };
        let glyph = match Self::in_ascii(face, ch) {
            Some(index) => self.ascii[index].take(),
            None => self.extra.remove(&(face, ch)),
        };
        if let Some(Glyph {
            pos: Some((x, y)),
            pw,
            ph,
            ..
        }) = glyph
        {
            self.alloc
                .free(x as usize, y as usize, pw as usize, ph as usize);
        }
        true
    }

    /// Drops every glyph of `face` (placed, pending, or blank) and returns its
    /// placed slots to the free list — what an incremental [`Font::sync_faces`]
    /// calls when a face is removed (a tombstone) or resized.
    fn purge_face(&mut self, face: usize) {
        let mut freed: Vec<FreeRect> = Vec::new();
        // The primary face's ASCII lives in the fast-table; everything else is
        // in `extra`.
        if face == 0 {
            for slot in self.ascii.iter_mut() {
                if let Some(glyph) = slot.take()
                    && let Some((x, y)) = glyph.pos
                {
                    freed.push((x as usize, y as usize, glyph.pw as usize, glyph.ph as usize));
                }
            }
        }
        self.extra.retain(|&(f, _), glyph| {
            if f == face {
                if let Some((x, y)) = glyph.pos {
                    freed.push((x as usize, y as usize, glyph.pw as usize, glyph.ph as usize));
                }
                false
            } else {
                true
            }
        });
        self.pending.retain(|pending| pending.face != face);
        for (x, y, pw, ph) in freed {
            self.alloc.free(x, y, pw, ph);
        }
    }

    /// Copies a coverage bitmap to `(x, y)`.
    fn blit(&mut self, x: usize, y: usize, pw: usize, ph: usize, bitmap: &[u8]) {
        for row in 0..ph {
            let dst = (y + row) * ATLAS_WIDTH + x;
            self.pixels[dst..dst + pw].copy_from_slice(&bitmap[row * pw..(row + 1) * pw]);
        }
    }
}

/// The resolved bytes of a font face. Hosts that re-bake repeatedly (a HiDPI
/// rescale) resolve the database once via [`Font::system_data`] and rebuild from
/// the cached bytes with [`Font::from_data`], not re-scanning each time.
#[derive(Clone)]
pub struct FontData {
    bytes: Arc<[u8]>,
    /// Face index within a collection (`.ttc`); `0` for plain font files.
    index: u32,
    /// Family name, for logging.
    name: String,
}

impl FontData {
    /// Wraps already-resolved font bytes (a plain `.ttf`/`.otf`, face index `0`)
    /// — the form the [`FontManager`](crate::FontManager) provider produces for a `Path`/in-
    /// memory face before handing it to [`Font::from_data_faces`].
    pub(crate) fn from_bytes(bytes: Arc<[u8]>, name: String) -> Self {
        Self {
            bytes,
            index: 0,
            name,
        }
    }
}

/// One baked face of a [`Font`]: its parsed face and the per-scale metrics
/// every layout/measure reads.
#[derive(Clone)]
struct BakedFace {
    font: FontdueFont,
    /// Logical (scale-independent) size — what the registry diff in
    /// [`Font::sync_faces`] compares against to rebuild a resized face.
    size: f32,
    /// Physical rasterization size: `size_px * scale`.
    raster_px: f32,
    /// Display scale the atlas is baked at. Glyph quads are snapped to this
    /// physical pixel grid so HiDPI text lands 1:1 on physical pixels.
    scale: f32,
    line_height: f32,
    ascent: f32,
}

impl BakedFace {
    /// Builds a face's metrics at `size_px` × `scale`. Errors on a font without
    /// horizontal line metrics (a vertical-only face) instead of panicking — the
    /// system fallback chain can surface such faces on exotic hosts.
    fn build(font: FontdueFont, size_px: f32, scale: f32) -> Result<Self> {
        let raster_px = size_px * scale;
        let line = font
            .horizontal_line_metrics(raster_px)
            .context("the font has no horizontal line metrics (a vertical-only face)")?;
        Ok(Self {
            font,
            size: size_px,
            raster_px,
            scale,
            line_height: line.new_line_size / scale,
            ascent: line.ascent / scale,
        })
    }
}

/// Parses a [`FontData`] into a [`BakedFace`] at `size_px` × `scale` — the
/// per-face build step shared by every [`Font`] constructor.
fn build_face(data: &FontData, size_px: f32, scale: f32) -> Result<BakedFace> {
    let font = FontdueFont::from_bytes(
        &*data.bytes,
        FontSettings {
            collection_index: data.index,
            ..FontSettings::default()
        },
    )
    .map_err(|error| anyhow!("parsing the font `{}`: {error}", data.name))?;
    BakedFace::build(font, size_px, scale)
}

/// One or more font faces rasterized at a single pixel size, sharing one lazily
/// grown coverage atlas. The default-face methods target [`FontId::DEFAULT`]
/// (the primary UI font); the `_face` variants pick any registered face.
#[derive(Clone)]
pub struct Font {
    /// Faces by [`FontId`] index: `faces[0]` is the primary UI font. `None` is a
    /// removed face's tombstone (ids stay stable across a [`FontManager`](crate::FontManager)
    /// remove); a draw with such an id falls back to the primary face.
    faces: Vec<Option<BakedFace>>,
    atlas: Rc<RefCell<Atlas>>,
}

impl Font {
    /// Loads a font from the system (a monospaced face if installed, else any). No
    /// families are hardcoded — the choice comes from the system database — so it
    /// degrades gracefully; errors only if no usable font exists (embed one and use
    /// [`from_bytes`](Self::from_bytes) for a guarantee). Glyphs bake at
    /// `size_px * scale` physical pixels while metrics stay logical, for crisp HiDPI.
    pub fn system(db: &fontdb::Database, size_px: f32, scale: f32) -> Result<Self> {
        Self::from_data(&Self::system_data(db)?, size_px, scale)
    }

    /// Resolves the system font [`Font::system`] would load, as reusable
    /// [`FontData`] — scan the installed-font database once, then rebuild
    /// fonts from the cached bytes (e.g. per HiDPI rescale) with
    /// [`from_data`](Self::from_data).
    pub fn system_data(db: &fontdb::Database) -> Result<FontData> {
        let (bytes, index, name) =
            resolve_system_font(db).context("no usable system font found")?;
        tracing::info!(resolved = %name, "resolved the system UI font");
        Ok(FontData {
            bytes: bytes.into(),
            index,
            name,
        })
    }

    /// Resolves a **bold/italic variant** of the system UI font's family — what
    /// the `markdown` renderer registers so `**bold**`
    /// and `*italic*` draw in real weight/slant. Falls back to the regular face
    /// when the family has no such variant installed (so styling degrades
    /// gracefully rather than failing).
    pub fn system_data_variant(
        db: &fontdb::Database,
        bold: bool,
        italic: bool,
    ) -> Result<FontData> {
        // The plain face keeps the original tier-based selection (and its log).
        if !bold && !italic {
            return Self::system_data(db);
        }
        let (bytes, index, name) = resolve_system_variant(db, bold, italic)
            .or_else(|| resolve_system_font(db))
            .context("no usable system font found")?;
        Ok(FontData {
            bytes: bytes.into(),
            index,
            name,
        })
    }

    /// Rasterizes a previously resolved [`FontData`] at `size_px` × `scale` as a
    /// single-face font.
    pub fn from_data(data: &FontData, size_px: f32, scale: f32) -> Result<Self> {
        Self::from_data_faces(&[(data, size_px)], scale)
    }

    /// Rasterizes several resolved faces — `(face data, logical size)` pairs —
    /// into one font sharing a single coverage atlas, at display `scale`,
    /// assigning ids `0, 1, …` by position. Face 0 is the primary UI font (its
    /// ASCII is pre-baked). For a registry with tombstones (a removed face), use
    /// [`from_id_faces`](Self::from_id_faces).
    pub fn from_data_faces(faces: &[(&FontData, f32)], scale: f32) -> Result<Self> {
        let with_ids: Vec<(FontId, &FontData, f32)> = faces
            .iter()
            .enumerate()
            .map(|(index, (data, size))| (FontId(index), *data, *size))
            .collect();
        Self::from_id_faces(&with_ids, scale)
    }

    /// Rasterizes resolved faces at explicit [`FontId`]s into one font sharing a
    /// single coverage atlas — the form the [`FontManager`](crate::FontManager) manager
    /// bakes a per-window font with, where ids may be non-contiguous (a removed
    /// face leaves a tombstone). Id 0 (the primary face, ASCII pre-baked) must
    /// be present.
    pub fn from_id_faces(faces: &[(FontId, &FontData, f32)], scale: f32) -> Result<Self> {
        let max = faces
            .iter()
            .map(|(id, _, _)| id.0)
            .max()
            .context("a Font needs at least one face")?;
        let mut baked: Vec<Option<BakedFace>> = (0..=max).map(|_| None).collect();
        for (id, data, size) in faces {
            baked[id.0] = Some(build_face(data, *size, scale)?);
        }
        if baked.first().is_none_or(Option::is_none) {
            bail!("a Font must have a primary face at FontId::DEFAULT");
        }
        Ok(Self::from_baked(baked))
    }

    /// Loads the font at `path` (a `.ttf`/`.otf` file) and rasterizes it as a
    /// single-face font.
    pub fn from_path(path: &Path, size_px: f32, scale: f32) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("reading font file `{}`", path.display()))?;
        Self::from_bytes(&bytes, size_px, scale)
    }

    /// Rasterizes an in-memory font (`.ttf`/`.otf` bytes) as a single-face font.
    pub fn from_bytes(bytes: &[u8], size_px: f32, scale: f32) -> Result<Self> {
        let font = FontdueFont::from_bytes(bytes, FontSettings::default())
            .map_err(|error| anyhow!("parsing the font: {error}"))?;
        Ok(Self::from_baked(vec![Some(BakedFace::build(
            font, size_px, scale,
        )?)]))
    }

    /// Assembles a font from already-built faces (by id, tombstones as `None`):
    /// one shared atlas, with the primary face's printable ASCII pre-baked so
    /// typical frames never touch the lazy path; other faces and glyphs bake on
    /// first use.
    fn from_baked(faces: Vec<Option<BakedFace>>) -> Self {
        let this = Self {
            faces,
            atlas: Rc::new(RefCell::new(Atlas::new())),
        };
        for code in 0x20u8..=0x7e {
            let _ = this.lookup(FontId::DEFAULT, code as char);
        }
        // No frames exist yet, so growth is free; pack anything that overflowed
        // the initial height, then double once more as headroom so the first
        // non-ASCII glyphs (e.g. Cyrillic UI text, a secondary face) land
        // without a growth frame.
        this.flush_pending();
        {
            let mut atlas = this.atlas.borrow_mut();
            if atlas.capacity() < atlas.max_height {
                atlas.grow();
                atlas.version = next_version();
            }
        }
        this
    }

    /// The number of live faces this font holds (face 0 is the primary;
    /// tombstoned ids are not counted).
    pub fn face_count(&self) -> usize {
        self.faces.iter().filter(|face| face.is_some()).count()
    }

    /// Normalizes a possibly-stale [`FontId`] to a live face index, falling back
    /// to the primary face for an id past the registered faces or one whose face
    /// was removed (a tombstone).
    fn face_index(&self, face: FontId) -> usize {
        if matches!(self.faces.get(face.0), Some(Some(_))) {
            face.0
        } else {
            0
        }
    }

    /// The live face at a resolved index (face 0 is always present).
    fn baked(&self, index: usize) -> &BakedFace {
        self.faces[index]
            .as_ref()
            .expect("face_index resolves to a live face")
    }

    /// Reconciles this font's faces with the desired registry snapshot *in place*,
    /// keeping the shared atlas and its glyphs/LRU — so a runtime add/remove costs
    /// one face build, not a rebuild. Builds new/resized faces (purging a resized
    /// face's glyphs), drops tombstoned ones and frees their slots. Returns whether
    /// anything changed.
    pub(crate) fn sync_faces(
        &mut self,
        desired: &[(FontId, &FontData, f32)],
        scale: f32,
    ) -> Result<bool> {
        let max_id = desired.iter().map(|(id, _, _)| id.0).max().unwrap_or(0);
        if self.faces.len() <= max_id {
            self.faces.resize_with(max_id + 1, || None);
        }
        let mut changed = false;
        let mut wanted = vec![false; self.faces.len()];
        for (id, data, size) in desired {
            wanted[id.0] = true;
            let rebuild = match &self.faces[id.0] {
                // Same logical size at this scale → keep the baked face and its glyphs.
                Some(face) => face.size != *size,
                None => true,
            };
            if rebuild {
                if self.faces[id.0].is_some() {
                    self.atlas.borrow_mut().purge_face(id.0);
                }
                self.faces[id.0] = Some(build_face(data, *size, scale)?);
                changed = true;
            }
        }
        for (index, &want) in wanted.iter().enumerate() {
            if !want && self.faces[index].is_some() {
                self.atlas.borrow_mut().purge_face(index);
                self.faces[index] = None;
                changed = true;
            }
        }
        if changed {
            // A fresh version so the host re-uploads the atlas (purged slots, any
            // new face's glyphs bake lazily on next use).
            let mut atlas = self.atlas.borrow_mut();
            atlas.version = next_version();
        }
        Ok(changed)
    }

    /// Raises the atlas height ceiling to the device's real 2D-image limit (the
    /// default is Vulkan's guaranteed 4096). A host calls this on resume/rescale so
    /// growth is bounded by hardware. Never shrinks below what's allocated.
    pub fn set_max_atlas_height(&self, max_height: u32) {
        let mut atlas = self.atlas.borrow_mut();
        atlas.max_height = (max_height as usize).max(atlas.capacity());
    }

    /// Runs `f` over a borrow of the coverage atlas (packed R8 bytes, width,
    /// height) — the copy-free form the GPU upload uses. `f` must not call back into
    /// this font (measure/draw/bake share the borrow).
    pub fn with_atlas<R>(&self, f: impl FnOnce(&[u8], u32, u32) -> R) -> R {
        let atlas = self.atlas.borrow();
        f(&atlas.pixels, ATLAS_WIDTH as u32, atlas.capacity() as u32)
    }

    /// A stamp that changes whenever the atlas pixels or size change. Hosts
    /// compare it against the version they last uploaded and re-upload via
    /// [`with_atlas`](Self::with_atlas) on mismatch. Stamps are unique process-wide, so
    /// the check also catches a font instance being replaced (rescale).
    pub fn atlas_version(&self) -> u64 {
        self.atlas.borrow().version
    }

    /// Packs glyphs that were rasterized but needed the atlas to grow. Called
    /// by the shell at the start of a frame: the atlas height (which glyph UVs
    /// are normalized against) only ever changes here, between frames, so quads
    /// already emitted stay valid.
    pub(crate) fn flush_pending(&self) {
        let mut atlas = self.atlas.borrow_mut();
        // A new frame: advance the LRU clock. Glyphs measured/drawn from here
        // until the next flush share this epoch and are pinned against eviction.
        atlas.epoch += 1;
        if atlas.pending.is_empty() {
            return;
        }
        for pending in std::mem::take(&mut atlas.pending) {
            let Some(glyph) = atlas.get(pending.face, pending.ch) else {
                continue;
            };
            let (pw, ph) = (glyph.pw as usize, glyph.ph as usize);
            loop {
                if let Some((x, y)) = atlas.pack(pw, ph) {
                    atlas.blit(x, y, pw, ph, &pending.bitmap);
                    atlas.set_pos(pending.face, pending.ch, (x as u32, y as u32));
                    break;
                }
                if !atlas.grow() {
                    tracing::warn!(
                        ch = %pending.ch,
                        face = pending.face,
                        width = ATLAS_WIDTH,
                        height = atlas.max_height,
                        "glyph atlas is full; glyph dropped"
                    );
                    break;
                }
            }
        }
        atlas.version = next_version();
    }

    /// Whether any glyph still waits for the atlas to grow — the shell then
    /// requests one more frame so [`flush_pending`](Self::flush_pending) can
    /// pack it and the text becomes fully visible.
    pub(crate) fn has_pending(&self) -> bool {
        !self.atlas.borrow().pending.is_empty()
    }

    /// Distance between consecutive text baselines, for the primary face.
    pub fn line_height(&self) -> f32 {
        self.baked(0).line_height
    }

    /// The DPI scale this font was baked at (physical px per logical px) — the UI
    /// renders in logical coords, so this is how the host sizes pixel-exact details
    /// like the draw list's circle anti-aliasing.
    pub fn scale(&self) -> f32 {
        self.baked(0).scale
    }

    /// Height of the tallest glyph above the baseline, for the primary face.
    pub fn ascent(&self) -> f32 {
        self.baked(0).ascent
    }

    /// Line height of `face`.
    pub fn line_height_face(&self, face: FontId) -> f32 {
        self.baked(self.face_index(face)).line_height
    }

    /// Ascent of `face`.
    pub fn ascent_face(&self, face: FontId) -> f32 {
        self.baked(self.face_index(face)).ascent
    }

    /// A glyph's vertical *ink* bounds in `face`, logical px: `(ymin, height)`, where
    /// `ymin` is the baseline-relative offset of the ink's bottom (positive = up) and
    /// `height` its ink height. Lets a caller centre an icon by its actual ink rather than
    /// the font's line metrics (icon faces aren't centred within their line box). Returns
    /// `(0, 0)` for a blank/control glyph.
    pub fn glyph_vbounds_face(&self, face: FontId, ch: char) -> (f32, f32) {
        self.lookup(face, ch)
            .map_or((0.0, 0.0), |glyph| (glyph.ymin, glyph.height))
    }

    /// The table entry for `(face, ch)`, baking it on first use. Control
    /// characters have no glyph.
    fn lookup(&self, face: FontId, ch: char) -> Option<Glyph> {
        if ch.is_control() {
            return None;
        }
        let face = self.face_index(face);
        // One mutable borrow: on a hit, touch the LRU clock; on a miss (rare
        // after warmup), bake under the same borrow.
        let mut atlas = self.atlas.borrow_mut();
        if let Some(glyph) = atlas.get(face, ch) {
            atlas.touch(face, ch);
            return Some(glyph);
        }
        Some(self.bake(&mut atlas, face, ch))
    }

    /// Rasterizes `(face, ch)`, packs it if it fits the current atlas height
    /// (else queues it for the next [`flush_pending`]), and records its table
    /// entry. `face` is a resolved index (already past [`face_index`]).
    fn bake(&self, atlas: &mut Atlas, face: usize, ch: char) -> Glyph {
        let baked = self.baked(face);
        let (metrics, bitmap) = baked.font.rasterize(ch, baked.raster_px);
        let mut glyph = Glyph {
            pos: None,
            pw: metrics.width as u32,
            ph: metrics.height as u32,
            // Bitmap pixels are physical; reported metrics are logical.
            width: metrics.width as f32 / baked.scale,
            height: metrics.height as f32 / baked.scale,
            xmin: metrics.xmin as f32 / baked.scale,
            ymin: metrics.ymin as f32 / baked.scale,
            advance: metrics.advance_width / baked.scale,
            // Baked because it is wanted now — pin it this frame.
            last_used: atlas.epoch,
        };

        let blank = metrics.width == 0 || metrics.height == 0;
        let too_wide = metrics.width + 2 * PADDING > ATLAS_WIDTH;
        if too_wide {
            tracing::warn!(%ch, face, width = metrics.width, "glyph wider than the atlas; rendering it blank");
        }
        if blank || too_wide {
            // Keeps its advance (layout stays correct) but never draws pixels.
            glyph.pw = 0;
            glyph.ph = 0;
            atlas.insert(face, ch, glyph);
            return glyph;
        }

        // Place it: a free slot or fresh space; when the atlas is full, evict
        // the least-recently-used glyph not touched this frame and retry — so
        // the atlas tracks the working set instead of growing for every glyph
        // ever seen. Only when nothing is evictable (every placed glyph is
        // pinned this frame) does it queue for the next between-frames grow.
        let mut placed = atlas.pack(metrics.width, metrics.height);
        while placed.is_none() {
            if !atlas.evict_one() {
                break;
            }
            placed = atlas.pack(metrics.width, metrics.height);
        }
        if let Some((x, y)) = placed {
            atlas.blit(x, y, metrics.width, metrics.height, &bitmap);
            glyph.pos = Some((x as u32, y as u32));
            atlas.version = next_version();
        } else {
            // The working set itself overflows the current height; grow between
            // frames (the shell calls `flush_pending` and asks for one more
            // frame). Metrics are already correct, so layout never jumps.
            atlas.pending.push(Pending { face, ch, bitmap });
        }
        atlas.insert(face, ch, glyph);
        glyph
    }

    /// Runs `f` over the glyph of every non-control char of `text` in `face`,
    /// holding **one** mutable atlas borrow for the whole string (measure/draw are
    /// the hottest paths; a per-char `RefCell` borrow adds up). Each glyph is
    /// touched (the LRU clock); an unbaked one bakes under the same borrow.
    fn for_each_glyph(&self, face: usize, text: &str, mut f: impl FnMut(Glyph)) {
        let mut atlas = self.atlas.borrow_mut();
        for ch in text.chars() {
            if ch.is_control() {
                continue;
            }
            let glyph = match atlas.get(face, ch) {
                Some(glyph) => {
                    atlas.touch(face, ch);
                    glyph
                }
                None => self.bake(&mut atlas, face, ch),
            };
            f(glyph);
        }
    }

    /// Total advance width of `text` in the primary face, in pixels.
    pub fn measure(&self, text: &str) -> f32 {
        self.measure_face(FontId::DEFAULT, text)
    }

    /// Total advance width of `text` in `face`, in pixels. Unseen glyphs are
    /// baked, so the measurement is correct on first sight.
    pub fn measure_face(&self, face: FontId, text: &str) -> f32 {
        let face = self.face_index(face);
        let mut total = 0.0;
        self.for_each_glyph(face, text, |glyph| total += glyph.advance);
        total
    }

    /// Advance width of a single character in the primary face (`0.0` for
    /// control characters), baking it on first sight like
    /// [`measure`](Self::measure). The per-character form a hit test walking a
    /// line glyph by glyph wants — no one-char `&str` round-trip per step.
    pub fn advance(&self, ch: char) -> f32 {
        self.lookup(FontId::DEFAULT, ch)
            .map_or(0.0, |glyph| glyph.advance)
    }

    /// Appends glyph quads for `text` (primary face) to `list`.
    /// `(x, baseline_y)` is the pen origin on the baseline.
    pub fn draw_text(
        &self,
        list: &mut DrawList,
        text: &str,
        x: f32,
        baseline_y: f32,
        color: Color,
    ) {
        self.draw_text_face(list, FontId::DEFAULT, text, x, baseline_y, color);
    }

    /// Appends glyph quads for `text` in `face` to `list`. `(x, baseline_y)` is
    /// the pen origin on the baseline; positions are snapped to the physical
    /// pixel grid (logical position rounded at the display scale) for crisp
    /// HiDPI text. Drawing an icon is just drawing its codepoint in a registered
    /// icon face.
    pub fn draw_text_face(
        &self,
        list: &mut DrawList,
        face: FontId,
        text: &str,
        x: f32,
        baseline_y: f32,
        color: Color,
    ) {
        let face = self.face_index(face);
        // Round a logical coordinate to the nearest physical pixel: ×scale,
        // round, ÷scale — so the quad lands on a physical pixel boundary once
        // the renderer scales the whole UI back up.
        let scale = self.baked(face).scale;
        let snap = |logical: f32| (logical * scale).round() / scale;
        // The atlas size is stable within a frame (growth happens only in
        // `flush_pending`), so normalize all UVs against one snapshot of it.
        let (atlas_w, atlas_h) = {
            let atlas = self.atlas.borrow();
            (ATLAS_WIDTH as f32, atlas.capacity() as f32)
        };
        let mut pen = x;
        self.for_each_glyph(face, text, |glyph| {
            if let Some((px, py)) = glyph.pos {
                let gx = snap(pen + glyph.xmin);
                let gy = snap(baseline_y - glyph.ymin - glyph.height);
                let uv_min = [px as f32 / atlas_w, py as f32 / atlas_h];
                let uv_max = [
                    (px + glyph.pw) as f32 / atlas_w,
                    (py + glyph.ph) as f32 / atlas_h,
                ];
                list.quad_uv(
                    Rect::new(gx, gy, glyph.width, glyph.height),
                    uv_min,
                    uv_max,
                    color,
                );
            }
            pen += glyph.advance;
        });
    }
}

/// The renderer-host atlas contract (`default-host`): hands the coverage atlas to a
/// host for GPU upload without it naming this concrete `Font`. Delegates to the
/// inherent methods above.
impl default_host::FontAtlas for Font {
    fn set_max_atlas_height(&self, max_height: u32) {
        Font::set_max_atlas_height(self, max_height);
    }

    fn with_atlas(&self, f: &mut dyn FnMut(&[u8], u32, u32)) {
        Font::with_atlas(self, |bytes, w, h| f(bytes, w, h));
    }

    fn atlas_version(&self) -> u64 {
        Font::atlas_version(self)
    }
}

#[cfg(test)]
pub(crate) static TEST_DB: std::sync::LazyLock<fontdb::Database> = std::sync::LazyLock::new(|| {
    let mut db = fontdb::Database::new();
    db.load_system_fonts();
    db
});

/// Picks a usable system font without hardcoding family names: monospaced upright,
/// then monospaced, then upright, then anything — the first that parses *and* has
/// horizontal line metrics (skipping a vertical-only face that would fail the
/// [`Font`] build later). Returns its bytes, collection index, and display name.
fn resolve_system_font(db: &fontdb::Database) -> Option<(Vec<u8>, u32, String)> {
    // Four disjoint tiers in priority order: together they enumerate every
    // face exactly once.
    let upright = |face: &fontdb::FaceInfo| face.style == fontdb::Style::Normal;
    let candidates = db
        .faces()
        .filter(|face| face.monospaced && upright(face))
        .chain(db.faces().filter(|face| face.monospaced && !upright(face)))
        .chain(db.faces().filter(|face| !face.monospaced && upright(face)))
        .chain(db.faces().filter(|face| !face.monospaced && !upright(face)));

    for face in candidates {
        let validated = db.with_face_data(face.id, |data, index| {
            let font = FontdueFont::from_bytes(
                data,
                FontSettings {
                    collection_index: index,
                    ..FontSettings::default()
                },
            )
            .ok()?;
            // Metrics presence is size-independent; 16 px is arbitrary.
            font.horizontal_line_metrics(16.0)?;
            Some((data.to_vec(), index))
        });
        let Some(Some((bytes, index))) = validated else {
            continue;
        };
        let name = face
            .families
            .first()
            .map(|(family, _)| family.clone())
            .unwrap_or_else(|| "system font".to_string());
        if !face.monospaced {
            // The preferred tiers are exhausted: no usable monospaced face is
            // installed, so the UI falls back to a proportional one (layout
            // still works — glyph advances are measured, not assumed).
            tracing::info!(
                face = %name,
                "no usable monospaced system font; falling back to a proportional face"
            );
        }
        return Some((bytes, index, name));
    }
    None
}

/// Resolves a `bold`/`italic` variant of the regular system UI font's *family*,
/// via a fontdb weight/style query (which returns the closest installed match,
/// so a missing exact variant degrades to the nearest one). `None` only when no
/// system font exists at all.
fn resolve_system_variant(
    db: &fontdb::Database,
    bold: bool,
    italic: bool,
) -> Option<(Vec<u8>, u32, String)> {
    // The family the regular UI font resolved to — the variant must match it.
    let (_, _, family) = resolve_system_font(db)?;
    let query = fontdb::Query {
        families: &[fontdb::Family::Name(&family)],
        weight: if bold {
            fontdb::Weight::BOLD
        } else {
            fontdb::Weight::NORMAL
        },
        style: if italic {
            fontdb::Style::Italic
        } else {
            fontdb::Style::Normal
        },
        stretch: fontdb::Stretch::Normal,
    };
    let id = db.query(&query)?;
    // Validate the face parses + has line metrics, like `resolve_system_font`.
    let data = db.with_face_data(id, |bytes, index| {
        let font = FontdueFont::from_bytes(
            bytes,
            FontSettings {
                collection_index: index,
                ..FontSettings::default()
            },
        )
        .ok()?;
        font.horizontal_line_metrics(16.0)?;
        Some((bytes.to_vec(), index))
    });
    let (bytes, index) = data.flatten()?;
    Some((bytes, index, family))
}

#[cfg(test)]
#[path = "text_test.rs"]
mod text_test;
