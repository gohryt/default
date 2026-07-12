//! System clipboard, behind `default-2d`'s [`Clipboard`](default_host::Clipboard)
//! trait. Talks to the Win32 clipboard directly (DataExchange + Memory). Every
//! payload is a [`ClipboardItem`] (MIME + bytes): plain text uses native
//! `CF_UNICODETEXT` (interops with every app); other MIME types use a *registered
//! clipboard format* named by the MIME string. An in-app fallback covers an
//! *unopenable* clipboard (transiently held by another process) — but a clipboard
//! that opens with nothing in the requested type is final, so the fallback never
//! masks another app's content.

use default_host::ClipboardItem;
use windows::{
    Win32::{
        Foundation::{GlobalFree, HANDLE, HGLOBAL},
        System::{
            DataExchange::{
                CloseClipboard, EmptyClipboard, GetClipboardData, OpenClipboard,
                RegisterClipboardFormatW, SetClipboardData,
            },
            Memory::{GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalSize, GlobalUnlock},
            Ole::CF_UNICODETEXT,
        },
    },
    core::PCWSTR,
};

/// Plain-text MIME types served via the native `CF_UNICODETEXT`; other types use
/// a registered clipboard format named by the MIME string.
const TEXT_MIMES: [&str; 3] = ["text/plain;charset=utf-8", "text/plain", "UTF8_STRING"];

/// The Win32 clipboard, with an in-app fallback item and a resolved-paste slot.
#[derive(Default)]
pub struct SystemClipboard {
    fallback: Option<ClipboardItem>,
    /// The result of the most recent [`request_paste`](default_host::Clipboard::request_paste),
    /// waiting for [`take_paste`](default_host::Clipboard::take_paste).
    pending: Option<ClipboardItem>,
}

impl SystemClipboard {
    pub fn new() -> Self {
        Self::default()
    }

    /// Reads the selection as `mime`: the clipboard's own answer wins (an opened
    /// clipboard with no such format is final), and the in-app fallback covers
    /// only a clipboard that could not be opened at all (transiently held).
    fn read(&self, mime: &str) -> Option<ClipboardItem> {
        match get(mime) {
            Some(item) => item,
            None => self
                .fallback
                .as_ref()
                .filter(|item| item.mime == mime)
                .cloned(),
        }
    }
}

impl default_host::Clipboard for SystemClipboard {
    fn set(&mut self, item: ClipboardItem) {
        set(&item);
        self.fallback = Some(item);
    }

    fn request_paste(&mut self, mimes: &[&str]) {
        // The Win32 clipboard is a synchronous memory read — resolve the first
        // offered MIME right now, so the next `take_paste` returns it.
        self.pending = mimes.iter().find_map(|mime| self.read(mime));
    }

    fn take_paste(&mut self) -> Option<ClipboardItem> {
        self.pending.take()
    }
}

/// The Win32 clipboard format id for a MIME type: native `CF_UNICODETEXT` for
/// plain text, else a registered format named by the MIME string.
fn format_for(mime: &str) -> Option<u32> {
    if TEXT_MIMES.contains(&mime) {
        return Some(CF_UNICODETEXT.0 as u32);
    }
    let name = crate::wide(mime);
    // SAFETY: registering a format name has no preconditions; `name` lives
    // across the call.
    let id = unsafe { RegisterClipboardFormatW(PCWSTR(name.as_ptr())) };
    (id != 0).then_some(id)
}

/// `None` = the clipboard could not be opened; `Some(None)` = opened but holds
/// nothing in `mime`; `Some(Some(item))` = the payload.
fn get(mime: &str) -> Option<Option<ClipboardItem>> {
    let format = format_for(mime)?;
    let is_text = format == CF_UNICODETEXT.0 as u32;
    unsafe {
        if OpenClipboard(None).is_err() {
            return None;
        }
        let item = GetClipboardData(format).ok().and_then(|handle| {
            let handle = HGLOBAL(handle.0);
            let ptr = GlobalLock(handle);
            if ptr.is_null() {
                return None;
            }
            let size = GlobalSize(handle);
            let content = if is_text {
                // UTF-16, NUL-bounded by the allocation → UTF-8 bytes.
                let units = ptr as *const u16;
                let max = size / 2;
                let mut len = 0;
                while len < max && *units.add(len) != 0 {
                    len += 1;
                }
                String::from_utf16_lossy(std::slice::from_raw_parts(units, len)).into_bytes()
            } else {
                // A registered format's bytes span the whole allocation.
                std::slice::from_raw_parts(ptr as *const u8, size).to_vec()
            };
            let _ = GlobalUnlock(handle);
            Some(ClipboardItem::bytes(mime, content))
        });
        let _ = CloseClipboard();
        Some(item)
    }
}

fn set(item: &ClipboardItem) {
    let Some(format) = format_for(&item.mime) else {
        return;
    };
    // Text goes to `CF_UNICODETEXT` as a NUL-terminated UTF-16 buffer; other
    // types store their bytes verbatim.
    let bytes: Vec<u8> = if format == CF_UNICODETEXT.0 as u32 {
        crate::wide(&String::from_utf8_lossy(&item.content))
            .iter()
            .flat_map(|unit| unit.to_le_bytes())
            .collect()
    } else {
        item.content.clone()
    };
    unsafe {
        if OpenClipboard(None).is_err() {
            return;
        }
        let _ = EmptyClipboard();
        if let Ok(handle) = GlobalAlloc(GMEM_MOVEABLE, bytes.len().max(1)) {
            let dst = GlobalLock(handle) as *mut u8;
            if !dst.is_null() {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
                let _ = GlobalUnlock(handle);
                // The clipboard takes ownership of `handle` only when
                // `SetClipboardData` succeeds; on failure it is still ours to free.
                if SetClipboardData(format, Some(HANDLE(handle.0))).is_err() {
                    let _ = GlobalFree(Some(handle));
                }
            } else {
                // Never handed to the clipboard — free it ourselves.
                let _ = GlobalFree(Some(handle));
            }
        }
        let _ = CloseClipboard();
    }
}
