//! Native file-dialog requests — the platform-neutral half (pure data; no
//! D-Bus/COM/toolkit). A widget emits a [`FileDialogRequest`], surfaced to the
//! backend after the frame (the UI core's `Shell::take_file_dialog_request`);
//! the backend opens the real dialog off-thread and writes the outcome into the
//! widget's [`FileDialog`] handle, which the widget polls with
//! [`FileDialog::take_result`] — poll-a-channel, so the single-threaded loop
//! never blocks.

use std::{path::PathBuf, sync::Arc};

#[cfg(target_os = "linux")]
use default_runner_linux as runner;
#[cfg(target_os = "windows")]
use default_runner_windows as runner;
use runner::sync::Mutex;

/// Which kind of native dialog to open.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FileDialogKind {
    /// Pick a single existing folder.
    PickFolder,
    /// Pick one or more existing folders.
    PickFolders,
    /// Pick a single existing file.
    PickFile,
    /// Pick one or more existing files.
    PickFiles,
    /// Choose a path to save to (the file need not exist).
    SaveFile,
}

impl FileDialogKind {
    /// Whether this kind can return more than one path.
    pub fn is_multiple(self) -> bool {
        matches!(self, Self::PickFolders | Self::PickFiles)
    }

    /// Whether this kind selects directories rather than files.
    pub fn is_directory(self) -> bool {
        matches!(self, Self::PickFolder | Self::PickFolders)
    }
}

/// A name + glob extensions filter offered in the dialog (e.g. "Images" /
/// `["png", "jpg"]`). Ignored by directory pickers.
#[derive(Clone, Debug)]
pub struct FileFilter {
    pub name: String,
    pub extensions: Vec<String>,
}

impl FileFilter {
    pub fn new(
        name: impl Into<String>,
        extensions: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        Self {
            name: name.into(),
            extensions: extensions.into_iter().map(Into::into).collect(),
        }
    }
}

/// What to open, built fluently: `FileDialogOptions::pick_folder().title("…")`.
#[derive(Clone, Debug)]
pub struct FileDialogOptions {
    pub kind: FileDialogKind,
    pub title: Option<String>,
    /// Initial directory the dialog opens at.
    pub directory: Option<PathBuf>,
    /// Suggested file name (save dialogs).
    pub file_name: Option<String>,
    pub filters: Vec<FileFilter>,
}

impl FileDialogOptions {
    /// Options for the given kind, everything else unset.
    pub fn new(kind: FileDialogKind) -> Self {
        Self {
            kind,
            title: None,
            directory: None,
            file_name: None,
            filters: Vec::new(),
        }
    }

    /// Pick one existing folder.
    pub fn pick_folder() -> Self {
        Self::new(FileDialogKind::PickFolder)
    }

    /// Pick one or more existing folders.
    pub fn pick_folders() -> Self {
        Self::new(FileDialogKind::PickFolders)
    }

    /// Pick one existing file.
    pub fn pick_file() -> Self {
        Self::new(FileDialogKind::PickFile)
    }

    /// Pick one or more existing files.
    pub fn pick_files() -> Self {
        Self::new(FileDialogKind::PickFiles)
    }

    /// Choose a path to save to.
    pub fn save_file() -> Self {
        Self::new(FileDialogKind::SaveFile)
    }

    /// Sets the dialog title.
    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = Some(title.into());
        self
    }

    /// Sets the directory the dialog opens at.
    pub fn directory(mut self, directory: impl Into<PathBuf>) -> Self {
        self.directory = Some(directory.into());
        self
    }

    /// Sets the suggested file name (save dialogs).
    pub fn file_name(mut self, file_name: impl Into<String>) -> Self {
        self.file_name = Some(file_name.into());
        self
    }

    /// Adds a name + extensions filter (file dialogs).
    pub fn filter(
        mut self,
        name: impl Into<String>,
        extensions: impl IntoIterator<Item = impl Into<String>>,
    ) -> Self {
        self.filters.push(FileFilter::new(name, extensions));
        self
    }
}

/// The result of a finished dialog.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FileDialogOutcome {
    /// The user confirmed; one path for single pickers, possibly many for
    /// multi pickers (never empty).
    Picked(Vec<PathBuf>),
    /// The user dismissed the dialog (or it failed to open).
    Cancelled,
}

impl FileDialogOutcome {
    /// The selected paths (empty when cancelled).
    pub fn paths(&self) -> &[PathBuf] {
        match self {
            Self::Picked(paths) => paths,
            Self::Cancelled => &[],
        }
    }

    /// The first selected path, if any.
    pub fn first(&self) -> Option<&PathBuf> {
        self.paths().first()
    }

    /// Whether the user dismissed the dialog.
    pub fn is_cancelled(&self) -> bool {
        matches!(self, Self::Cancelled)
    }
}

#[derive(Default)]
struct Slot {
    /// A dialog is open (or queued); guards against opening a second.
    pending: bool,
    /// The finished outcome, taken once by the polling widget.
    result: Option<FileDialogOutcome>,
}

/// A poll handle for one file dialog, shared between the widget that opens it and
/// the backend that fulfills it (clones share one slot). The widget submits it with
/// a [`FileDialogRequest`] and polls [`take_result`](Self::take_result) each frame
/// until it returns the outcome.
#[derive(Clone)]
pub struct FileDialog {
    slot: Arc<Mutex<Slot>>,
}

impl Default for FileDialog {
    fn default() -> Self {
        Self {
            slot: Arc::new(Mutex::new(Slot::default())),
        }
    }
}

impl FileDialog {
    /// A fresh, idle handle.
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> runner::sync::MutexGuard<'_, Slot> {
        self.slot.lock()
    }

    /// Whether a dialog opened through this handle is still open.
    pub fn is_pending(&self) -> bool {
        self.lock().pending
    }

    /// Takes the finished outcome, if the dialog has completed since the last
    /// call. Returns `None` while idle or still open.
    pub fn take_result(&self) -> Option<FileDialogOutcome> {
        self.lock().result.take()
    }

    /// Backend-facing: marks the dialog as open. Returns `false` (and does
    /// nothing) when one is already pending, so a double click cannot open two.
    pub fn begin(&self) -> bool {
        let mut slot = self.lock();
        if slot.pending {
            return false;
        }
        slot.pending = true;
        true
    }

    /// Backend-facing: records the finished outcome and clears the pending
    /// flag. The next [`take_result`](Self::take_result) returns it.
    pub fn complete(&self, outcome: FileDialogOutcome) {
        let mut slot = self.lock();
        slot.pending = false;
        slot.result = Some(outcome);
    }
}

/// A queued open-dialog request: what to open plus the handle to deliver the
/// outcome to. Drained by the backend via the UI core's
/// `Shell::take_file_dialog_request`.
pub struct FileDialogRequest {
    pub options: FileDialogOptions,
    pub dialog: FileDialog,
}

/// How a backend fulfills a [`FileDialogRequest`]: it opens the native dialog
/// off the UI thread and, when it finishes, wakes the loop with the given
/// [`Waker`](crate::Waker) (if any) so it re-polls the handle. A module like
/// `default-dbus` exposes such a function; an app wires it through the backend's
/// `run_*_with` for a backend that has no native dialog of its own (the Wayland
/// backend → the freedesktop portal). The Win32 backend defaults to its own.
pub trait FilePicker: Send + Sync {
    fn fulfill(&self, request: FileDialogRequest, waker: Option<crate::Waker>);
}

impl<F> FilePicker for F
where
    F: Fn(FileDialogRequest, Option<crate::Waker>) + Send + Sync,
{
    fn fulfill(&self, request: FileDialogRequest, waker: Option<crate::Waker>) {
        (self)(request, waker);
    }
}
