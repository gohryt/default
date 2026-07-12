//! Native Windows file dialogs — the FileChooser equivalent for the Win32 backend.
//! Windows has no portal, so this drives the *Common Item Dialog*
//! (`IFileOpenDialog`/`IFileSaveDialog`) over COM (open, save, multi-select,
//! folders, type filters). Like the portal, a dialog is modal and blocking, so
//! [`fulfill`] runs it on an unparented worker thread in its own COM apartment and
//! writes the outcome into the widget's [`FileDialog`](default_host::FileDialog)
//! handle, waking the loop.

#![cfg(windows)]

use std::{ffi::OsString, os::windows::ffi::OsStringExt, path::PathBuf};

use default_host::{
    FileDialogKind, FileDialogOptions, FileDialogOutcome, FileDialogRequest, FileFilter,
};
use windows::{
    Win32::{
        Foundation::ERROR_CANCELLED,
        System::Com::{
            CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx,
            CoTaskMemFree, CoUninitialize,
        },
        UI::Shell::{
            Common::COMDLG_FILTERSPEC, FOS_ALLOWMULTISELECT, FOS_FILEMUSTEXIST,
            FOS_FORCEFILESYSTEM, FOS_OVERWRITEPROMPT, FOS_PATHMUSTEXIST, FOS_PICKFOLDERS,
            FileOpenDialog, FileSaveDialog, IFileOpenDialog, IFileSaveDialog, IShellItem,
            SIGDN_FILESYSPATH,
        },
    },
    core::{HRESULT, PCWSTR, Result},
};

use crate::wide;

/// Opens the native dialog `request` describes on a worker thread and delivers
/// the outcome into its handle. A request whose handle is already pending is
/// ignored. Returns immediately; the render loop polls the handle, and `wake`
/// (if given) wakes it when the dialog finishes.
pub fn fulfill(request: FileDialogRequest, wake: Option<default_host::Waker>) {
    let FileDialogRequest { options, dialog } = request;
    if !dialog.begin() {
        return;
    }
    std::thread::spawn(move || {
        let outcome = run(&options);
        dialog.complete(outcome);
        if let Some(waker) = wake {
            waker.wake();
        }
    });
}

fn run(options: &FileDialogOptions) -> FileDialogOutcome {
    // The Common Item Dialog wants a COM apartment; balance it only if the init
    // took (a fresh worker thread, so it does).
    let initialized = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) }.is_ok();
    let outcome = open(options).unwrap_or_else(|error| {
        tracing::warn!(target: "default::win32", %error, "file dialog failed");
        FileDialogOutcome::Cancelled
    });
    if initialized {
        unsafe { CoUninitialize() };
    }
    outcome
}

fn open(options: &FileDialogOptions) -> Result<FileDialogOutcome> {
    if options.kind == FileDialogKind::SaveFile {
        save(options)
    } else {
        pick(options)
    }
}

/// `IFileOpenDialog` for opening files or folders (single or multi-select).
fn pick(options: &FileDialogOptions) -> Result<FileDialogOutcome> {
    let multiple = options.kind.is_multiple();
    unsafe {
        let dialog: IFileOpenDialog =
            CoCreateInstance(&FileOpenDialog, None, CLSCTX_INPROC_SERVER)?;

        let mut flags = dialog.GetOptions()? | FOS_FORCEFILESYSTEM;
        if options.kind.is_directory() {
            flags |= FOS_PICKFOLDERS;
        } else {
            flags |= FOS_FILEMUSTEXIST | FOS_PATHMUSTEXIST;
        }
        if multiple {
            flags |= FOS_ALLOWMULTISELECT;
        }
        dialog.SetOptions(flags)?;

        let title = options.title.as_deref().map(wide);
        if let Some(title) = &title {
            dialog.SetTitle(PCWSTR(title.as_ptr()))?;
        }
        // Filters apply to files only; a folder picker rejects them.
        if !options.kind.is_directory() {
            let filters = build_filters(&options.filters);
            if !filters.is_empty() {
                dialog.SetFileTypes(&filter_specs(&filters))?;
            }
        }

        match dialog.Show(None) {
            Ok(()) => {}
            Err(error) if error.code() == cancelled() => return Ok(FileDialogOutcome::Cancelled),
            Err(error) => return Err(error),
        }

        let paths = if multiple {
            let items = dialog.GetResults()?;
            let mut paths = Vec::new();
            for index in 0..items.GetCount()? {
                if let Some(path) = item_path(&items.GetItemAt(index)?)? {
                    paths.push(path);
                }
            }
            paths
        } else {
            item_path(&dialog.GetResult()?)?.into_iter().collect()
        };
        Ok(outcome(paths))
    }
}

/// `IFileSaveDialog` for choosing a save path (which need not exist).
fn save(options: &FileDialogOptions) -> Result<FileDialogOutcome> {
    unsafe {
        let dialog: IFileSaveDialog =
            CoCreateInstance(&FileSaveDialog, None, CLSCTX_INPROC_SERVER)?;

        let flags = dialog.GetOptions()? | FOS_FORCEFILESYSTEM | FOS_OVERWRITEPROMPT;
        dialog.SetOptions(flags)?;

        let title = options.title.as_deref().map(wide);
        if let Some(title) = &title {
            dialog.SetTitle(PCWSTR(title.as_ptr()))?;
        }
        let name = options.file_name.as_deref().map(wide);
        if let Some(name) = &name {
            dialog.SetFileName(PCWSTR(name.as_ptr()))?;
        }
        let filters = build_filters(&options.filters);
        if !filters.is_empty() {
            dialog.SetFileTypes(&filter_specs(&filters))?;
        }

        match dialog.Show(None) {
            Ok(()) => {}
            Err(error) if error.code() == cancelled() => return Ok(FileDialogOutcome::Cancelled),
            Err(error) => return Err(error),
        }
        Ok(outcome(
            item_path(&dialog.GetResult()?)?.into_iter().collect(),
        ))
    }
}

/// The filesystem path of a result item, freeing the shell-allocated string.
unsafe fn item_path(item: &IShellItem) -> Result<Option<PathBuf>> {
    let display = unsafe { item.GetDisplayName(SIGDN_FILESYSPATH)? };
    let path = (!display.is_null())
        .then(|| PathBuf::from(OsString::from_wide(unsafe { display.as_wide() })));
    unsafe { CoTaskMemFree(Some(display.0 as *const _)) };
    Ok(path)
}

/// `Picked` for a non-empty selection, `Cancelled` otherwise.
fn outcome(paths: Vec<PathBuf>) -> FileDialogOutcome {
    if paths.is_empty() {
        FileDialogOutcome::Cancelled
    } else {
        FileDialogOutcome::Picked(paths)
    }
}

/// The HRESULT a dialog returns from `Show` when the user cancels.
fn cancelled() -> HRESULT {
    HRESULT::from_win32(ERROR_CANCELLED.0)
}

/// Builds each filter's `(name, spec)` as NUL-terminated wide strings, the spec
/// joining the globbed extensions with `;` (e.g. `*.png;*.jpg`).
pub fn build_filters(filters: &[FileFilter]) -> Vec<(Vec<u16>, Vec<u16>)> {
    filters
        .iter()
        .map(|filter| {
            let patterns: Vec<String> = filter
                .extensions
                .iter()
                .map(|extension| {
                    if extension == "*" {
                        "*.*".to_string()
                    } else {
                        format!("*.{extension}")
                    }
                })
                .collect();
            (wide(&filter.name), wide(&patterns.join(";")))
        })
        .collect()
}

/// Borrows the wide `(name, spec)` pairs as `COMDLG_FILTERSPEC`s for the dialog.
fn filter_specs(filters: &[(Vec<u16>, Vec<u16>)]) -> Vec<COMDLG_FILTERSPEC> {
    filters
        .iter()
        .map(|(name, spec)| COMDLG_FILTERSPEC {
            pszName: PCWSTR(name.as_ptr()),
            pszSpec: PCWSTR(spec.as_ptr()),
        })
        .collect()
}
