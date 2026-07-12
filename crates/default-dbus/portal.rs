//! The freedesktop `org.freedesktop.portal.FileChooser` flow over an [`SystemBus`], plus
//! [`fulfill`] — the entry the backends call to open a native dialog off the UI thread.
//! The portal replies asynchronously (`OpenFile`/`SaveFile` returns a request path; the
//! result arrives later as a `Response` signal), so we predict the request path and
//! `AddMatch` *before* the call to avoid the race. It runs as a frame on the caller's
//! `default-runner` runtime (no worker thread); the result lands in the widget's
//! [`FileDialog`](default_host::FileDialog) handle and `wake` re-polls.
//!
//! This module is the deliberate platform/UI ownership boundary: `PathBuf` and
//! host-facing owned strings use their standard-library representation. The
//! D-Bus protocol state beneath it (`Auth`, `Connection`, `Message`, `Value`)
//! stores owned bytes and strings in its explicit allocator.

#[cfg(target_os = "linux")]
use std::{
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

#[cfg(target_os = "linux")]
use anyhow::{Context, Result, bail};
#[cfg(target_os = "linux")]
use default_host::ColorScheme;
use default_host::{Appearance, FileDialogOptions, FileDialogOutcome, FileDialogRequest};
#[cfg(target_os = "linux")]
use default_memory::Gpa;
use default_system::Network;

#[cfg(target_os = "linux")]
use crate::{Message, SystemBus, Value};

#[cfg(target_os = "linux")]
type Bus = SystemBus<Gpa<'static>>;
#[cfg(target_os = "linux")]
type Val = Value<Gpa<'static>>;
#[cfg(target_os = "linux")]
type Msg = Message<Gpa<'static>>;

#[cfg(target_os = "linux")]
fn gpa() -> Gpa<'static> {
    Gpa::process()
}

/// Opens the native dialog `request` describes as a frame on the ambient `default-runner`
/// runtime (the UI loop's — shared io_uring, no worker thread) and delivers the outcome
/// into its handle. A request whose handle is already pending is ignored (a double click
/// cannot open two). Returns immediately; the render loop polls the handle, and `wake`
/// (if given) re-runs the loop to re-poll when it finishes. Must be called inside a
/// `Runtime::enter` scope.
pub fn fulfill(request: FileDialogRequest, wake: Option<default_host::Waker>) {
    let FileDialogRequest { options, dialog } = request;
    if !dialog.begin() {
        return;
    }
    spawn_portal(options, dialog, wake);
}

/// Spawns the portal flow as a frame on the ambient `default-runner` runtime, completing
/// the handle (and waking the loop) when it resolves.
/// The coroutine stack a portal frame runs on (D-Bus marshalling + the flow).
#[cfg(target_os = "linux")]
const PORTAL_STACK: usize = 128 * 1024;

#[cfg(target_os = "linux")]
fn spawn_portal(
    options: FileDialogOptions,
    dialog: default_host::FileDialog,
    wake: Option<default_host::Waker>,
) {
    // Run the portal flow as a frame on the loop's ambient runtime (the windowing
    // backend wraps its loop in `Runtime::enter`); the outcome lands in the handle.
    default_runner_linux::spawn(PORTAL_STACK, move |system| {
        let outcome = open_portal(system, &options).unwrap_or_else(|error| {
            tracing::warn!(target: "default::dbus", error = %error, "file dialog failed");
            FileDialogOutcome::Cancelled
        });
        dialog.complete(outcome);
        if let Some(waker) = wake {
            waker.wake();
        }
    });
}

#[cfg(not(target_os = "linux"))]
fn spawn_portal(
    _options: FileDialogOptions,
    dialog: default_host::FileDialog,
    _wake: Option<default_host::Waker>,
) {
    tracing::warn!(
        target: "default::dbus",
        "native file dialog is not implemented on this platform yet"
    );
    dialog.complete(FileDialogOutcome::Cancelled);
}

/// Reads the OS appearance — colour scheme + accent — from the XDG
/// `org.freedesktop.portal.Settings` `org.freedesktop.appearance` namespace, driving
/// the D-Bus exchange straight-line over `system` (the runtime parks on each socket op). A
/// missing portal or key yields the corresponding default (so the caller keeps its own
/// theme), never an error from a key the desktop simply doesn't expose. A no-op default
/// off Linux.
#[cfg(target_os = "linux")]
pub fn read_appearance(system: &dyn Network) -> Result<Appearance> {
    let mut bus = SystemBus::new_in(system, gpa())?;
    let color_scheme = read_setting(system, &mut bus, "color-scheme")
        .ok()
        .as_ref()
        .and_then(scheme_of)
        .unwrap_or_default();
    let accent = read_setting(system, &mut bus, "accent-color")
        .ok()
        .as_ref()
        .and_then(accent_of);
    Ok(Appearance {
        color_scheme,
        accent,
    })
}

#[cfg(not(target_os = "linux"))]
pub fn read_appearance(_io: &dyn Network) -> anyhow::Result<Appearance> {
    Ok(Appearance::default())
}

/// Reads one `org.freedesktop.appearance` key via `Settings.Read`, returning its
/// (variant-wrapped) value.
#[cfg(target_os = "linux")]
fn read_setting(system: &dyn Network, bus: &mut Bus, key: &str) -> Result<Val> {
    let a = gpa();
    let call = Message::method_call_in(
        Some("org.freedesktop.portal.Desktop"),
        "/org/freedesktop/portal/desktop",
        Some("org.freedesktop.portal.Settings"),
        "Read",
        a.clone(),
    )
    .with_body([
        Value::str_in("org.freedesktop.appearance", a.clone()),
        Value::str_in(key, a),
    ]);
    bus.call(system, call)?
        .into_iter()
        .next()
        .context("Settings.Read returned an empty reply")
}

/// Peels nested variants — `Settings.Read` historically double-wraps its value in a
/// variant, while the newer `ReadOne` does not; tolerate either.
#[cfg(target_os = "linux")]
fn unwrap_variants(value: &Val) -> &Val {
    let mut value = value;
    while let Some(inner) = value.as_variant() {
        value = inner;
    }
    value
}

/// The `color-scheme` `u` (0 none / 1 dark / 2 light) as a [`ColorScheme`].
#[cfg(target_os = "linux")]
fn scheme_of(value: &Val) -> Option<ColorScheme> {
    match unwrap_variants(value) {
        Value::U32(1) => Some(ColorScheme::Dark),
        Value::U32(2) => Some(ColorScheme::Light),
        Value::U32(_) => Some(ColorScheme::NoPreference),
        _ => None,
    }
}

/// The `accent-color` `(ddd)` RGB, or `None` for the unset sentinel `(-1, -1, -1)`.
#[cfg(target_os = "linux")]
fn accent_of(value: &Val) -> Option<[f64; 3]> {
    let Value::Struct(fields) = unwrap_variants(value) else {
        return None;
    };
    let [Value::F64(r), Value::F64(g), Value::F64(b)] = fields.as_slice() else {
        return None;
    };
    (*r >= 0.0 && *g >= 0.0 && *b >= 0.0).then_some([*r, *g, *b])
}

#[cfg(target_os = "linux")]
fn open_portal(system: &dyn Network, options: &FileDialogOptions) -> Result<FileDialogOutcome> {
    use default_host::FileDialogKind;

    let mut bus = SystemBus::new_in(system, gpa())?;
    let unique = bus
        .unique_name()
        .context("the bus assigned no unique name")?
        .to_string();

    // Predict the request object path (deterministic from our bus name + token)
    // and subscribe to its Response signal before the call.
    let token = next_handle_token();
    let sender = unique.trim_start_matches(':').replace('.', "_");
    let request_path = format!("/org/freedesktop/portal/desktop/request/{sender}/{token}");
    let rule = format!(
        "type='signal',sender='org.freedesktop.portal.Desktop',\
         interface='org.freedesktop.portal.Request',path='{request_path}',member='Response'"
    );
    bus.call(system, add_match(rule))?;

    let method = if options.kind == FileDialogKind::SaveFile {
        "SaveFile"
    } else {
        "OpenFile"
    };
    let title = options
        .title
        .clone()
        .unwrap_or_else(|| default_title(options.kind));
    // The parent-window handle is empty (unparented); xdg window export for
    // modal parenting is a later refinement.
    let a = gpa();
    let call = Message::method_call_in(
        Some("org.freedesktop.portal.Desktop"),
        "/org/freedesktop/portal/desktop",
        Some("org.freedesktop.portal.FileChooser"),
        method,
        a.clone(),
    )
    .with_body([
        Value::str_in("", a.clone()),
        Value::str_in(title, a.clone()),
        build_options(options, &token),
    ]);
    bus.call(system, call)?;

    let response = bus.wait_signal(system, |signal| {
        signal.member() == Some("Response") && signal.path() == Some(request_path.as_str())
    })?;
    parse_response(&response.body)
}

/// The `org.freedesktop.DBus.AddMatch` call subscribing to `rule`.
#[cfg(target_os = "linux")]
fn add_match(rule: String) -> Msg {
    let a = gpa();
    Message::method_call_in(
        Some("org.freedesktop.DBus"),
        "/org/freedesktop/DBus",
        Some("org.freedesktop.DBus"),
        "AddMatch",
        a.clone(),
    )
    .with_body([Value::str_in(rule, a)])
}

/// The FileChooser options dict (`a{sv}`) for `options`.
#[cfg(target_os = "linux")]
fn build_options(options: &FileDialogOptions, token: &str) -> Val {
    use default_host::FileDialogKind;

    let a = gpa();
    let mut entries = vec![("handle_token".to_string(), Value::str_in(token, a.clone()))];
    if options.kind.is_directory() {
        entries.push(("directory".to_string(), Value::Bool(true)));
    }
    if options.kind.is_multiple() {
        entries.push(("multiple".to_string(), Value::Bool(true)));
    }
    if options.kind == FileDialogKind::SaveFile
        && let Some(name) = &options.file_name
    {
        entries.push((
            "current_name".to_string(),
            Value::str_in(name.clone(), a.clone()),
        ));
    }
    // `filters` is `a(sa(us))`: per filter, a name and a list of (type, pattern)
    // pairs — type 0 is a glob (`*.png`), type 1 a MIME type. Directory pickers
    // ignore filters. (`current_filter` / `current_folder` are not wired yet.)
    if !options.kind.is_directory() && !options.filters.is_empty() {
        let filters = options.filters.iter().map(|filter| {
            let patterns = filter.extensions.iter().map(|extension| {
                // A bare extension becomes a glob; `*` stays the
                // match-everything pattern (an "All files" filter).
                let pattern = if extension == "*" {
                    "*".to_string()
                } else {
                    format!("*.{extension}")
                };
                Value::structure_in(
                    [Value::U32(0), Value::str_in(pattern, a.clone())],
                    a.clone(),
                )
            });
            Value::structure_in(
                [
                    Value::str_in(filter.name.clone(), a.clone()),
                    Value::array_in("(us)", patterns, a.clone()),
                ],
                a.clone(),
            )
        });
        entries.push((
            "filters".to_string(),
            Value::array_in("(sa(us))", filters, a.clone()),
        ));
    }
    Value::dict_in(entries, a)
}

/// Parses the FileChooser `Response` body `(u response, a{sv} results)`.
#[cfg(target_os = "linux")]
fn parse_response(body: &[Val]) -> Result<FileDialogOutcome> {
    // 0 = success, 1 = user cancelled, 2 = ended some other way.
    let response = match body.first() {
        Some(Value::U32(code)) => *code,
        _ => bail!("portal Response is missing its result code"),
    };
    if response != 0 {
        return Ok(FileDialogOutcome::Cancelled);
    }
    let results = body
        .get(1)
        .and_then(Value::as_array)
        .context("portal Response is missing its results dict")?;
    // `results` is `a{sv}`: dict entries of (string key, variant value). Find
    // `uris` and unwrap its variant (an array of strings).
    let uris = results.iter().find_map(|entry| {
        let Value::DictEntry(key, value) = entry else {
            return None;
        };
        (key.as_str() == Some("uris"))
            .then(|| value.as_variant())
            .flatten()
    });
    let Some(uris) = uris.and_then(Value::as_array) else {
        return Ok(FileDialogOutcome::Cancelled);
    };
    let paths: Vec<PathBuf> = uris
        .iter()
        .filter_map(Value::as_str)
        .filter_map(uri_to_path)
        .collect();
    if paths.is_empty() {
        Ok(FileDialogOutcome::Cancelled)
    } else {
        Ok(FileDialogOutcome::Picked(paths))
    }
}

#[cfg(target_os = "linux")]
fn default_title(kind: default_host::FileDialogKind) -> String {
    use default_host::FileDialogKind;
    match kind {
        FileDialogKind::PickFolder => "Select a folder",
        FileDialogKind::PickFolders => "Select folders",
        FileDialogKind::PickFile => "Select a file",
        FileDialogKind::PickFiles => "Select files",
        FileDialogKind::SaveFile => "Save as",
    }
    .to_string()
}

/// A unique, object-path-safe `handle_token` per call.
#[cfg(target_os = "linux")]
fn next_handle_token() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let sequence = COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    format!("default_{}_{}_{}", std::process::id(), sequence, nanos)
}

/// Converts a `file://` URI into a local path, percent-decoding the bytes
/// (paths are bytes, not necessarily UTF-8).
#[cfg(target_os = "linux")]
fn uri_to_path(uri: &str) -> Option<PathBuf> {
    use std::os::unix::ffi::OsStrExt;
    let rest = uri.strip_prefix("file://")?;
    // Drop the authority (up to the first '/'); the path starts there.
    let path = &rest[rest.find('/')?..];
    let bytes = percent_decode(path.as_bytes());
    Some(PathBuf::from(std::ffi::OsStr::from_bytes(&bytes)))
}

#[cfg(target_os = "linux")]
fn percent_decode(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%'
            && index + 2 < bytes.len()
            && let (Some(high), Some(low)) =
                (hex_value(bytes[index + 1]), hex_value(bytes[index + 2]))
        {
            out.push((high << 4) | low);
            index += 3;
        } else {
            out.push(bytes[index]);
            index += 1;
        }
    }
    out
}

#[cfg(target_os = "linux")]
fn hex_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}
