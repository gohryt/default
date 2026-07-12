//! A data-driven keymap: chords bound to *command names*, dispatched each frame
//! after the focused element consumed its keys. The keymap maps keys to names,
//! never to behaviour — a fired name reaches the app via the UI core's
//! `Widget::command`.
//!
//! Design (the VS Code / Emacs / Blender convergence):
//! - **Bindings are data** — a [`Binding`] is chord + command + context; a later
//!   one wins, and a later one with an empty command *unbinds*.
//! - **Modifiers are ordinary keys** — any key can be held (`"ctrl+s"`, `"t+n"`);
//!   in a `+`-step the last token triggers, earlier ones are held.
//! - **Three context levels, first match wins** (focused widget > panel scope >
//!   global); a more-specific binding (more holds) beats a less-specific one.
//! - **Bare keys yield to typing** while focused unless they hold Ctrl/Alt (or
//!   opt in via [`Binding::while_focused`]).
//! - **Chords** (`"ctrl+k ctrl+w"`) — the prefix consumes its stroke and waits.

use std::rc::Rc;

use anyhow::{Context as _, Result, bail};

use crate::{Chord, KeyCode, Keys, Phase, key};

/// The active **scope** for scoped keyboard routing: the named context under the
/// pointer that a [`Binding::panel`]-scoped rule must match. Today it is the
/// innermost panel under the pointer (set by the layout during the pointer pass);
/// a first-class type so the source can later be a region or a tagged subtree
/// without touching the keymap. Generalizes the former bare panel name.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Scope(String);

impl Scope {
    /// A scope named `name` (today, a panel name).
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    /// The scope's name — what a [`Binding::panel`] is matched against.
    pub fn name(&self) -> &str {
        &self.0
    }
}

/// One keymap rule, built in the crate's builder style and added with
/// [`Keymap::add`]:
///
/// ```
/// # use default_host::{Binding, Keymap};
/// let mut keymap = Keymap::new();
/// keymap.add(Binding::new("g", "tool.grab").panel("viewport"))?;
/// keymap.add(Binding::new("ctrl+k ctrl+w", "panel.close_all"))?;
/// keymap.add(Binding::new("t+n", "tabs.next"))?; // any key can be held
/// # anyhow::Ok(())
/// ```
pub struct Binding {
    keys: String,
    command: String,
    panel: Option<String>,
    while_focused: bool,
}

impl Binding {
    /// A binding of `keys` to `command`. Each `+`-joined step is "held keys +
    /// trigger" (last token triggers); space separates a multi-step chord. An
    /// empty command unbinds: the keys are consumed and nothing fires.
    pub fn new(keys: impl Into<String>, command: impl Into<String>) -> Self {
        Self {
            keys: keys.into(),
            command: command.into(),
            panel: None,
            while_focused: false,
        }
    }

    /// Scopes the binding to the panel under the pointer. Panel-scoped
    /// bindings beat window-wide ones on the same keys.
    #[must_use]
    pub fn panel(mut self, panel: &str) -> Self {
        self.panel = Some(panel.to_string());
        self
    }

    /// Keeps a binding live while a focusable element holds keyboard focus (by
    /// default a binding that holds no Ctrl/Alt yields to typing).
    #[must_use]
    pub fn while_focused(mut self) -> Self {
        self.while_focused = true;
        self
    }
}

/// A parsed binding: the chord (≥ 1 step), the command (`""` = unbind), and its
/// context.
struct Entry {
    steps: Vec<Chord>,
    command: Rc<str>,
    panel: Option<String>,
    while_focused: bool,
}

/// The window's keymap, owned by the UI core's `Shell` (`Shell::set_keymap`) and
/// dispatched after the
/// reactive tree consumes its keys each frame — see the module docs for the
/// rules.
#[derive(Default)]
pub struct Keymap {
    entries: Vec<Entry>,
    /// A chord in progress: the candidate entry indices still matching the
    /// prefix. Empty = no chord pending.
    pending: Vec<usize>,
    /// How many steps of the chord have matched.
    pending_at: usize,
}

impl Keymap {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds `Binding::new(keys, command)` — the shorthand for unscoped
    /// bindings.
    pub fn bind(&mut self, keys: &str, command: &str) -> Result<()> {
        self.add(Binding::new(keys, command))
    }

    /// Parses and appends a binding. Later bindings win over earlier ones on
    /// the same keys (append user bindings after the defaults).
    pub fn add(&mut self, binding: Binding) -> Result<()> {
        let steps =
            parse_chord(&binding.keys).with_context(|| format!("binding `{}`", binding.keys))?;
        self.entries.push(Entry {
            steps,
            command: Rc::from(binding.command.as_str()),
            panel: binding.panel,
            while_focused: binding.while_focused,
        });
        Ok(())
    }

    /// Parses a keymap from its JSON form — an **array** (order is
    /// precedence, like repeated [`add`](Self::add) calls):
    ///
    /// ```json
    /// [
    ///   { "keys": "ctrl+z", "command": "scene.undo" },
    ///   { "keys": "g", "command": "tool.grab", "panel": "viewport" },
    ///   { "keys": "ctrl+k ctrl+w", "command": "panel.close_all" }
    /// ]
    /// ```
    ///
    /// Requires the `json` feature.
    #[cfg(feature = "json")]
    pub fn from_json(source: &str) -> Result<Self> {
        #[derive(serde::Deserialize)]
        struct BindingJson {
            keys: String,
            command: String,
            #[serde(default)]
            panel: Option<String>,
            #[serde(default)]
            while_focused: bool,
        }
        let list: Vec<BindingJson> = serde_json::from_str(source).context("invalid keymap JSON")?;
        let mut keymap = Self::new();
        for entry in list {
            let mut binding = Binding::new(entry.keys, entry.command);
            if let Some(panel) = entry.panel {
                binding = binding.panel(&panel);
            }
            if entry.while_focused {
                binding = binding.while_focused();
            }
            keymap.add(binding)?;
        }
        Ok(keymap)
    }

    /// Runs the keymap over this frame's [`Keys`] — its edge events, with the
    /// `consumed` mask the focused element filled (the strokes it acted on, so
    /// the keymap sees only its leftovers) and its held-set (which keys a step
    /// requires held). `focused` is whether a focusable element holds keyboard
    /// focus (Ctrl/Alt-less bindings then yield to typing); `scope` is the
    /// context under the pointer (the panel-scope; see [`Scope`]). Fires matching
    /// commands (returned in order), advances or abandons a pending chord, and
    /// marks the strokes it acted on in `consumed`. Bindings trigger on a key's
    /// press; lone modifier-key edges are state, not triggers, and are skipped.
    pub fn dispatch(
        &mut self,
        keys: &Keys,
        consumed: &mut [bool],
        focused: bool,
        scope: Option<&Scope>,
    ) -> Vec<Rc<str>> {
        let mut fired = Vec::new();
        let held = keys.held;
        for (index, event) in keys.events().iter().enumerate() {
            if event.phase != Phase::Down || is_modifier(event.code) {
                continue;
            }
            let is_consumed = consumed.get(index).copied().unwrap_or(true);
            if self.pending_at > 0 {
                // Mid-chord. A stroke a widget acted on abandons the chord
                // (the user moved on).
                if is_consumed {
                    self.reset_pending();
                    continue;
                }
                mark(consumed, index);
                self.continue_chord(&mut fired, event, held);
                continue;
            }
            if is_consumed {
                continue;
            }

            // A fresh press: collect what starts here in one pass — chord
            // prefixes into `pending`, the best single binding aside. A
            // multi-step prefix shadows a single binding on the same trigger.
            let mut single: Option<(usize, bool, usize)> = None;
            self.pending.clear();
            for (entry_index, entry) in self.entries.iter().enumerate() {
                if !eligible(entry, focused, scope) || !entry.steps[0].matches_event(event, held) {
                    continue;
                }
                if entry.steps.len() == 1 {
                    single = better(
                        single,
                        entry.steps[0].hold_count(),
                        entry.panel.is_some(),
                        entry_index,
                    );
                } else {
                    self.pending.push(entry_index);
                }
            }
            if !self.pending.is_empty() {
                self.pending_at = 1;
                mark(consumed, index);
            } else if let Some((.., entry_index)) = single {
                mark(consumed, index);
                self.fire(&mut fired, entry_index);
            }
        }
        fired
    }

    /// Advances the pending chord with `event`: a completed candidate fires
    /// (more specific beating less, panel-scoped beating window-wide, later
    /// beating earlier), a deeper one keeps waiting, and a stroke matching
    /// nothing is swallowed with the chord.
    fn continue_chord(
        &mut self,
        fired: &mut Vec<Rc<str>>,
        event: &crate::KeyEvent,
        held: crate::KeySet,
    ) {
        let at = self.pending_at;
        let entries = &self.entries;
        let mut complete: Option<(usize, bool, usize)> = None;
        self.pending.retain(|&entry_index| {
            let entry = &entries[entry_index];
            if !entry.steps[at].matches_event(event, held) {
                return false;
            }
            if entry.steps.len() == at + 1 {
                complete = better(
                    complete,
                    entry.steps[at].hold_count(),
                    entry.panel.is_some(),
                    entry_index,
                );
                false
            } else {
                true
            }
        });
        if let Some((.., entry_index)) = complete {
            // A completion fires even when a longer chord could continue —
            // declare chords prefix-free to avoid relying on this.
            self.fire(fired, entry_index);
            self.reset_pending();
        } else if self.pending.is_empty() {
            self.reset_pending();
        } else {
            self.pending_at += 1;
        }
    }

    /// Pushes entry `entry_index`'s command into `fired`, unless it is the
    /// empty "unbind" command — which consumes the keys but fires nothing.
    fn fire(&self, fired: &mut Vec<Rc<str>>, entry_index: usize) {
        let command = &self.entries[entry_index].command;
        if !command.is_empty() {
            fired.push(command.clone());
        }
    }

    fn reset_pending(&mut self) {
        self.pending.clear();
        self.pending_at = 0;
    }
}

/// Marks stroke `index` consumed (in bounds only).
fn mark(consumed: &mut [bool], index: usize) {
    if let Some(slot) = consumed.get_mut(index) {
        *slot = true;
    }
}

/// Whether `code` is a modifier key — lone modifier edges are keyboard *state*
/// (they feed the held-set), never a binding trigger, so the dispatch skips
/// them (a chord's own Ctrl going down must not abandon it).
fn is_modifier(code: KeyCode) -> bool {
    use KeyCode::*;
    matches!(
        code,
        ControlLeft
            | ControlRight
            | ShiftLeft
            | ShiftRight
            | AltLeft
            | AltRight
            | SuperLeft
            | SuperRight
    )
}

/// Whether `entry` may fire under the current context: its panel (if any) must
/// be the one under the pointer, and a binding that holds no Ctrl/Alt yields
/// while a focusable element holds keyboard focus — see the module docs.
fn eligible(entry: &Entry, focused: bool, scope: Option<&Scope>) -> bool {
    if let Some(panel) = entry.panel.as_deref()
        && scope.map(Scope::name) != Some(panel)
    {
        return false;
    }
    if focused && !entry.while_focused && !entry.steps[0].live_while_focused() {
        return false;
    }
    true
}

/// Picks the higher-priority candidate by `(holds, panel-scoped, index)`: more
/// keys held beats fewer, panel-scoped beats window-wide, later-added beats
/// earlier.
fn better(
    best: Option<(usize, bool, usize)>,
    holds: usize,
    scoped: bool,
    index: usize,
) -> Option<(usize, bool, usize)> {
    let candidate = (holds, scoped, index);
    match best {
        Some(best) if best > candidate => Some(best),
        _ => Some(candidate),
    }
}

/// Parses a space-separated chord of `+`-joined steps.
fn parse_chord(keys: &str) -> Result<Vec<Chord>> {
    let keys = keys.to_ascii_lowercase();
    let steps: Vec<Chord> = keys
        .split_whitespace()
        .map(parse_step)
        .collect::<Result<_>>()?;
    if steps.is_empty() {
        bail!("a binding needs at least one key");
    }
    Ok(steps)
}

/// Parses one `+`-joined step (already lowercased): the last token is the
/// trigger (fires on press), the earlier ones are held. `"ctrl"`/`"shift"`/
/// `"alt"`/`"super"` match either side; any other token is a literal key.
fn parse_step(token: &str) -> Result<Chord> {
    let mut parts = token.split('+').collect::<Vec<_>>();
    let Some(trigger) = parts.pop() else {
        bail!("`{token}` names no key");
    };
    if trigger.is_empty() {
        bail!("`{token}` has a trailing `+`");
    }
    let mut chord = key(parse_key_name(trigger)?);
    for hold in parts {
        chord = match hold {
            "ctrl" => chord.ctrl(),
            "shift" => chord.shift(),
            "alt" => chord.alt(),
            "super" | "cmd" | "meta" => chord.super_(),
            "" => bail!("`{token}` has an empty `+` segment"),
            other => chord.holding(parse_key_name(other)?),
        };
    }
    // A binding matches its modifiers exactly: `"ctrl+s"` is not `"ctrl+shift+s"`
    // (the VS Code / Blender convention). In-code `key(..)` chords stay
    // permissive; a data-driven binding is specific.
    Ok(chord.exact())
}

/// The key a (lowercased) name denotes: a single latin letter/digit, a named
/// special key, or a modifier name.
fn parse_key_name(name: &str) -> Result<KeyCode> {
    KeyCode::from_name(name).ok_or_else(|| anyhow::anyhow!("unknown key `{name}`"))
}
