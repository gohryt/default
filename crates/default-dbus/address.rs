//! Resolving the session-bus *server address* from `$DBUS_SESSION_BUS_ADDRESS`
//! (or the systemd user bus at `$XDG_RUNTIME_DIR/bus`). Only the `unix` transport
//! (`path=`/`abstract=`/`runtime=yes`) is modelled; values are percent-unescaped.
//! Pure — no socket opened.

use std::{env, path::PathBuf};

use anyhow::{Context, Result, bail};

/// A resolved address for the session-bus socket. Only the `unix` transport is
/// modelled (the only one a session bus uses).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Address {
    /// A filesystem socket path (`unix:path=`, or the systemd user bus).
    Path(PathBuf),
    /// A Linux abstract socket name (`unix:abstract=`), without the leading NUL
    /// the connector prepends.
    Abstract(Vec<u8>),
}

impl Address {
    /// The session-bus address from the environment: `$DBUS_SESSION_BUS_ADDRESS`
    /// when set, else the systemd user bus at `$XDG_RUNTIME_DIR/bus`.
    pub fn session() -> Result<Self> {
        if let Some(value) = env::var_os("DBUS_SESSION_BUS_ADDRESS") {
            let value = value
                .to_str()
                .context("DBUS_SESSION_BUS_ADDRESS is not valid UTF-8")?;
            return Self::parse(value);
        }
        let runtime = env::var_os("XDG_RUNTIME_DIR")
            .context("neither DBUS_SESSION_BUS_ADDRESS nor XDG_RUNTIME_DIR is set")?;
        Ok(Self::Path(PathBuf::from(runtime).join("bus")))
    }

    /// Parses a `;`-separated D-Bus address list, returning the first usable
    /// `unix` transport (`path=`, `abstract=`, or `runtime=yes`). Values are
    /// percent-unescaped per the spec.
    pub fn parse(list: &str) -> Result<Self> {
        for entry in list.split(';').filter(|entry| !entry.is_empty()) {
            let (transport, params) = entry.split_once(':').unwrap_or((entry, ""));
            if transport != "unix" {
                continue;
            }
            let mut path = None;
            let mut name = None;
            let mut runtime = false;
            for pair in params.split(',').filter(|pair| !pair.is_empty()) {
                let (key, value) = pair
                    .split_once('=')
                    .with_context(|| format!("D-Bus address parameter `{pair}` has no `=`"))?;
                let value = unescape(value)?;
                match key {
                    "path" => path = Some(value),
                    "abstract" => name = Some(value),
                    "runtime" => runtime = value == "yes",
                    _ => {} // guid=, etc. — ignored
                }
            }
            if let Some(path) = path {
                return Ok(Self::Path(PathBuf::from(path)));
            }
            if let Some(name) = name {
                return Ok(Self::Abstract(name.into_bytes()));
            }
            if runtime {
                let dir = env::var_os("XDG_RUNTIME_DIR")
                    .context("`unix:runtime=yes` but XDG_RUNTIME_DIR is unset")?;
                return Ok(Self::Path(PathBuf::from(dir).join("bus")));
            }
        }
        bail!("no usable unix transport in the D-Bus address `{list}`")
    }
}

/// Percent-unescapes a `%XX`-encoded address value.
fn unescape(value: &str) -> Result<String> {
    if !value.contains('%') {
        return Ok(value.to_string());
    }
    let bytes = value.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            let hex = bytes
                .get(index + 1..index + 3)
                .context("truncated `%`-escape in a D-Bus address")?;
            let byte = std::str::from_utf8(hex)
                .ok()
                .and_then(|hex| u8::from_str_radix(hex, 16).ok())
                .context("invalid `%`-escape in a D-Bus address")?;
            out.push(byte);
            index += 3;
        } else {
            out.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8(out).context("a D-Bus address value is not UTF-8 after unescaping")
}
