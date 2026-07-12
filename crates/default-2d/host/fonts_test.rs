//! Tests for `fonts`.

use crate::{
    FontId,
    host::fonts::{DefaultFontManager, Face, FontManager},
};

/// The manager is shared across threads and windows, so it must be
/// `Send + Sync` (the whole point of the `Arc<Mutex>` registry).
#[test]
fn registry_is_send_sync() {
    fn assert_send_sync<T: Send + Sync + ?Sized>() {}
    assert_send_sync::<dyn FontManager>();
    assert_send_sync::<DefaultFontManager>();
}

/// Runtime add/remove bump the revision, hand out stable never-reused ids,
/// and refuse to remove the primary face.
#[test]
fn add_remove_bumps_revision_and_ids() {
    let fonts = DefaultFontManager::system();
    let r0 = fonts.revision();
    let id = fonts.add(Face::system().size(20.0));
    assert_eq!(id, FontId(1));
    assert!(fonts.revision() > r0);

    let r1 = fonts.revision();
    // Removing the primary face is a no-op (no revision bump).
    fonts.remove(FontId::DEFAULT);
    assert_eq!(fonts.revision(), r1);

    // Removing an extra bumps the revision; its id is never reused.
    fonts.remove(id);
    assert!(fonts.revision() > r1);
    assert_eq!(fonts.add(Face::system()), FontId(2));
}

/// A baked font reflects the live faces: an added face raises the count, a
/// removed one (a tombstone) is not baked.
#[test]
fn load_reflects_live_faces() {
    let fonts = DefaultFontManager::system();
    assert_eq!(
        fonts
            .load(1.0)
            .expect("the test environment provides a system font")
            .face_count(),
        1
    );
    let id = fonts.add(Face::system().size(20.0));
    assert_eq!(fonts.load(1.0).unwrap().face_count(), 2);
    fonts.remove(id);
    assert_eq!(fonts.load(1.0).unwrap().face_count(), 1);
}
