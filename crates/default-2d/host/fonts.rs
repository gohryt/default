//! The run-level UI font registry: [`FontManager`] is a clonable, `Send + Sync`
//! registry of [`Face`]s (primary + extras). Clones share one `Arc`-backed
//! registry, so it can be handed to the backend and kept by the app to add faces
//! at runtime from any thread. Add/remove bumps a revision; each window's
//! [`WindowDriver`](crate::host::WindowDriver) watches it and reconciles its
//! per-scale [`Font`] in place (only changed faces rebuild; the atlas + baked
//! glyphs survive). Injected per *run*, not per
//! [`WindowConfig`](crate::host::WindowConfig).

use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

use anyhow::{Context, Result};
#[cfg(target_os = "linux")]
use default_runner_linux as runner;
#[cfg(target_os = "windows")]
use default_runner_windows as runner;
use runner::sync::Mutex;

pub use crate::text::FontId;
use crate::text::{Font, FontData};

/// Where a font face comes from. The default, `System`, uses a system monospace
/// (or any system font) with no family name hardcoded; set an explicit file or
/// in-memory font for a guaranteed look. The registry caches the *resolved*
/// bytes (a [`FontData`]) per entry, so re-bakes — every window, every HiDPI
/// rescale — reuse them instead of re-scanning the installed-font database or
/// re-reading the file.
#[derive(Clone)]
enum FontSource {
    /// The system UI font, optionally a bold/italic variant of its family — for
    /// the `markdown` renderer's `**bold**`/`*italic*`.
    System {
        bold: bool,
        italic: bool,
    },
    Path(PathBuf),
    Bytes(Arc<[u8]>),
}

/// One font face to register in [`FontManager`]: where it comes from and its logical
/// (scale-independent) size. The primary UI face and every extra (a second text
/// font, an icon font) are all `Face`s. Built fluently —
/// `Face::system().size(16.0)` / `Face::from_bytes(ICONS).size(18.0)`.
#[derive(Clone)]
pub struct Face {
    source: FontSource,
    size: f32,
}

impl Default for Face {
    fn default() -> Self {
        Self {
            source: FontSource::System {
                bold: false,
                italic: false,
            },
            size: 14.0,
        }
    }
}

impl Face {
    /// The system font (a system monospace, else any system font), at the
    /// default 14 px logical size.
    pub fn system() -> Self {
        Self::default()
    }

    /// A face from a `.ttf`/`.otf` file.
    pub fn from_path(path: impl Into<PathBuf>) -> Self {
        Self {
            source: FontSource::Path(path.into()),
            ..Self::default()
        }
    }

    /// A face from in-memory `.ttf`/`.otf` bytes — the way to ship a guaranteed
    /// font (e.g. `include_bytes!`), or an icon font.
    pub fn from_bytes(bytes: impl Into<Arc<[u8]>>) -> Self {
        Self {
            source: FontSource::Bytes(bytes.into()),
            ..Self::default()
        }
    }

    /// Sets this face's logical (scale-independent) size.
    pub fn size(mut self, size: f32) -> Self {
        self.size = size;
        self
    }

    /// The **bold** variant of a system face — resolves the bold weight of the
    /// system font's family (no-op for file/byte faces, which carry their own
    /// weight). Used to register the bold face the `markdown`
    /// renderer draws `**strong**` with.
    pub fn bold(mut self) -> Self {
        if let FontSource::System { bold, .. } = &mut self.source {
            *bold = true;
        }
        self
    }

    /// The *italic* variant of a system face — resolves the italic style of the
    /// system font's family (no-op for file/byte faces). For markdown `*emphasis*`.
    pub fn italic(mut self) -> Self {
        if let FontSource::System { italic, .. } = &mut self.source {
            *italic = true;
        }
        self
    }

    /// Resolves the source to reusable [`FontData`] (scanning the system
    /// database or reading the file). The registry caches the result, so this
    /// runs once per face, not once per bake.
    fn resolve(&self, db: &fontdb::Database) -> Result<FontData> {
        match &self.source {
            FontSource::System { bold, italic } => Font::system_data_variant(db, *bold, *italic),
            FontSource::Path(path) => {
                let name = path.display().to_string();
                let bytes: Arc<[u8]> = std::fs::read(path)
                    .with_context(|| format!("reading font file `{name}`"))?
                    .into();
                Ok(FontData::from_bytes(bytes, name))
            }
            FontSource::Bytes(bytes) => Ok(FontData::from_bytes(bytes.clone(), "font".to_string())),
        }
    }
}

/// A registered face plus its cached resolved bytes (resolved lazily on the
/// first bake, then reused by every later bake of every window).
struct Entry {
    face: Face,
    resolved: Option<FontData>,
}

/// The shared registry behind [`FontManager`] clones.
struct Registry {
    /// Faces by [`FontId`] index. `None` is a tombstone (a removed face) — ids
    /// are never reused, so a stale id renders in the primary face instead of
    /// silently aliasing a different font.
    faces: Vec<Option<Entry>>,
}

struct Inner {
    /// Bumped on every add/remove/size change; windows compare it to decide
    /// when to re-bake. An atomic so the per-frame check needs no lock.
    revision: AtomicU64,
    registry: Mutex<Registry>,
    db: fontdb::Database,
}

/// The run's UI fonts: a registry of [`Face`]s.
pub trait FontManager: Send + Sync {
    /// Registers an additional face (a second text font, or an icon font) and
    /// returns its [`FontId`] (`1`, `2`, … — never reused). Callable from any
    /// thread; every window picks the face up on its next frame.
    fn add(&self, face: Face) -> FontId;

    /// Removes a registered face (by id), tombstoning its slot so ids stay
    /// stable. The primary face ([`FontId::DEFAULT`]) cannot be removed.
    fn remove(&self, id: FontId);

    /// The current registry revision — bumped on every add/remove/size change.
    fn revision(&self) -> u64;

    /// Backend-facing: bakes every registered face at display `scale` into one
    /// fresh [`Font`] sharing a single atlas.
    fn load(&self, scale: f32) -> Result<Font>;

    /// Backend-facing: reconciles an existing baked `font` with the registry in
    /// place (a runtime add/remove).
    fn sync(&self, font: &mut Font, scale: f32) -> Result<bool>;
}

impl<T: FontManager + ?Sized> FontManager for Arc<T> {
    fn add(&self, face: Face) -> FontId {
        (**self).add(face)
    }
    fn remove(&self, id: FontId) {
        (**self).remove(id);
    }
    fn revision(&self) -> u64 {
        (**self).revision()
    }
    fn load(&self, scale: f32) -> Result<Font> {
        (**self).load(scale)
    }
    fn sync(&self, font: &mut Font, scale: f32) -> Result<bool> {
        (**self).sync(font, scale)
    }
}

/// The default concrete implementation of [`FontManager`]. Clone it freely — all
/// clones share one state. Cheap (`Arc`); `Send + Sync`.
#[derive(Clone)]
pub struct DefaultFontManager {
    inner: Arc<Inner>,
}

impl Default for DefaultFontManager {
    fn default() -> Self {
        Self::with_primary(Face::system())
    }
}

impl DefaultFontManager {
    /// The system UI font at the default 14 px — the primary face, no extras.
    pub fn system() -> Self {
        Self::default()
    }

    /// The primary UI font from a `.ttf`/`.otf` file.
    pub fn from_path(path: impl Into<PathBuf>) -> Self {
        Self::with_primary(Face::from_path(path))
    }

    /// The primary UI font from in-memory `.ttf`/`.otf` bytes.
    pub fn from_bytes(bytes: impl Into<Arc<[u8]>>) -> Self {
        Self::with_primary(Face::from_bytes(bytes))
    }

    fn with_primary(primary: Face) -> Self {
        let mut db = fontdb::Database::new();
        db.load_system_fonts();
        Self {
            inner: Arc::new(Inner {
                revision: AtomicU64::new(0),
                registry: Mutex::new(Registry {
                    faces: vec![Some(Entry {
                        face: primary,
                        resolved: None,
                    })],
                }),
                db,
            }),
        }
    }

    /// Sets the primary face's logical (scale-independent) size.
    pub fn size(self, size: f32) -> Self {
        {
            let mut registry = self.lock();
            if let Some(Some(entry)) = registry.faces.first_mut() {
                entry.face.size = size;
                entry.resolved = None;
            }
        }
        self.bump();
        self
    }

    /// Resolves any unresolved faces (caching the bytes in the registry) and
    /// snapshots `(id, data, size)` for the live ones. The lock is held only for
    /// the resolve + snapshot; baking runs unlocked.
    fn snapshot(&self) -> Result<Vec<(FontId, FontData, f32)>> {
        let mut registry = self.lock();
        let mut snapshot: Vec<(FontId, FontData, f32)> = Vec::new();
        for index in 0..registry.faces.len() {
            let needs_resolve =
                matches!(&registry.faces[index], Some(entry) if entry.resolved.is_none());
            if needs_resolve {
                let data = registry.faces[index]
                    .as_ref()
                    .expect("checked Some above")
                    .face
                    .resolve(&self.inner.db)?;
                registry.faces[index]
                    .as_mut()
                    .expect("checked Some")
                    .resolved = Some(data);
            }
            if let Some(entry) = &registry.faces[index] {
                snapshot.push((
                    FontId(index),
                    entry.resolved.clone().expect("resolved above"),
                    entry.face.size,
                ));
            }
        }
        Ok(snapshot)
    }

    fn lock(&self) -> runner::sync::MutexGuard<'_, Registry> {
        self.inner.registry.lock()
    }

    fn bump(&self) {
        self.inner.revision.fetch_add(1, Ordering::AcqRel);
    }
}

impl FontManager for DefaultFontManager {
    fn add(&self, face: Face) -> FontId {
        let id = {
            let mut registry = self.lock();
            registry.faces.push(Some(Entry {
                face,
                resolved: None,
            }));
            FontId(registry.faces.len() - 1)
        };
        self.bump();
        id
    }

    fn remove(&self, id: FontId) {
        if id == FontId::DEFAULT {
            return;
        }
        let removed = {
            let mut registry = self.lock();
            match registry.faces.get_mut(id.0) {
                Some(slot @ Some(_)) => {
                    *slot = None;
                    true
                }
                _ => false,
            }
        };
        if removed {
            self.bump();
        }
    }

    fn revision(&self) -> u64 {
        self.inner.revision.load(Ordering::Acquire)
    }

    fn load(&self, scale: f32) -> Result<Font> {
        let snapshot = self.snapshot()?;
        let refs: Vec<(FontId, &FontData, f32)> = snapshot
            .iter()
            .map(|(id, data, size)| (*id, data, *size))
            .collect();
        Font::from_id_faces(&refs, scale)
    }

    fn sync(&self, font: &mut Font, scale: f32) -> Result<bool> {
        let snapshot = self.snapshot()?;
        let refs: Vec<(FontId, &FontData, f32)> = snapshot
            .iter()
            .map(|(id, data, size)| (*id, data, *size))
            .collect();
        font.sync_faces(&refs, scale)
    }
}

#[cfg(test)]
#[path = "fonts_test.rs"]
mod fonts_test;
