//! The **standard components** — the framework's default design system: styled widgets
//! composed from `default-2d`'s neutral core (its
//! event layers — click, [`activate_on_key`], focus — the default cue
//! [`paint_focus_ring`](default_2d::reactive::paint_focus_ring), and the
//! [`default_2d::edit`] engine). The look comes from this design system's
//! [`Theme`], passed to each component at construction (the core never sees it). A
//! *replaceable* layer (`components → core`): an app can drop it for its own.

use std::any::Any;

use default_2d::{
    Appearance, Clipboard, ClipboardItem, ColorScheme, Cursor, CursorIcon, IndentStyle, KeyCode,
    Keys, Phase, TextEditState, edit,
    reactive::{
        Action, Callback, Cx, Element, Event, EventCx, Handled, Id, PointerInput, View,
        WindowHints, activate_on_key,
    },
    text::Font,
};
use default_draw::{Color, DrawList, Rect, Vec2};

#[cfg(test)]
mod components_test;

// Optional, dependency-backed integrations all follow ONE convention: a gated
// **public module named after the capability** (`date`, `markdown`), behind a
// **feature named after the backend crate** (`jiff`, `pulldown-cmark`). Reach them
// through the namespace — `default_components::date::Date`,
// `default_components::markdown::parse` — never re-exported into the crate root (which
// holds only the always-available components). The rule: a feature ⇒ its namespace; a
// future backend (e.g. `comrak`) is a new feature gating the same capability module.
// Each module carries its own `//!` docs (so no outer `///` here — that would resolve
// the module's intra-doc links in the wrong scope).

// `date` — `Date`/`date_picker`/`multi_date_picker`, backed by `jiff` (calendar math
// + system-local "now"). Off by default; enable the `jiff` feature.
#[cfg(feature = "jiff")]
pub mod date;

// `markdown` — the CommonMark parser (`parse` → `Block`/`Span`) + the `markdown`
// widget, backed by `pulldown-cmark`. Off by default; enable the `pulldown-cmark`
// feature. `company` shares the parser and brings its own renderer.
#[cfg(feature = "pulldown-cmark")]
pub mod markdown;

/// The standard design system's **theme** — the flat, resolved colour/spacing
/// values the components read. A `Copy` value the app holds and **passes to each
/// component** at construction (no ambient threading through the core); a
/// per-instance override is a tweaked copy (`Theme { ink: red, ..base }`). Build it
/// directly for a fixed theme, or resolve a [`ThemeSpec`] against a
/// [`SystemPalette`] to follow the OS palette per token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Theme {
    /// Inner padding of controls.
    pub pad: f32,
    /// Gap between a control's parts (a checkbox box and its label) and stacked rows.
    pub gap: f32,
    /// Vertical padding of editable text widgets (field / text area / select).
    pub field_pad_y: f32,
    /// The neutral control surface — a button/field/select background.
    pub control_bg: Color,
    /// Foreground ink on a control.
    pub ink: Color,
    /// Secondary/de-emphasised text — hints, labels, captions.
    pub muted: Color,
    /// Accent fill — a checked box, a slider's filled track.
    pub accent: Color,
    /// Foreground ink drawn **on** an accent-filled surface (a selected segment or
    /// list row), where [`ink`](Self::ink) would not contrast the accent. Defaults
    /// to near-white (legible on a typical accent); override when the accent is
    /// light. Translucent selection highlights (text selection, a hovered option)
    /// instead derive from [`accent`](Self::accent) at low alpha, so they follow it.
    pub on_accent: Color,
    /// An elevated surface above the [`background`](Self::background) — a sidebar,
    /// a panel, a card.
    pub surface: Color,
    /// The window backdrop, behind every surface.
    pub background: Color,
    /// Width of the keyboard-focus ring (the focus layer's visible cue).
    pub focus_ring_width: f32,
    /// Colour of the keyboard-focus ring.
    pub focus_ring_color: Color,
}

impl Default for Theme {
    fn default() -> Self {
        Self {
            pad: 10.0,
            gap: 4.0,
            field_pad_y: 4.0,
            control_bg: Color::rgba(1.0, 1.0, 1.0, 0.06),
            ink: Color::rgb(0.85, 0.86, 0.90),
            muted: Color::rgb(0.55, 0.57, 0.62),
            accent: Color::rgb(0.30, 0.50, 0.85),
            on_accent: Color::rgb(0.98, 0.99, 1.0),
            surface: Color::rgb(0.16, 0.17, 0.20),
            background: Color::rgb(0.10, 0.11, 0.14),
            focus_ring_width: 2.0,
            focus_ring_color: Color::rgba(0.45, 0.62, 0.95, 0.9),
        }
    }
}

impl Theme {
    /// The built-in **dark** palette — the same as [`Theme::default`].
    pub fn dark() -> Self {
        Self::default()
    }

    /// The built-in **light** palette: dark ink on a light surface/background, the
    /// same spacing + focus-ring width as [`dark`](Self::dark). Resolved for a
    /// [`ColorScheme::Light`] system via [`SystemPalette::from_appearance`].
    pub fn light() -> Self {
        Self {
            control_bg: Color::rgba(0.0, 0.0, 0.0, 0.05),
            ink: Color::rgb(0.13, 0.14, 0.17),
            muted: Color::rgb(0.42, 0.44, 0.49),
            accent: Color::rgb(0.20, 0.45, 0.85),
            surface: Color::rgb(0.99, 0.99, 1.0),
            background: Color::rgb(0.93, 0.94, 0.96),
            focus_ring_color: Color::rgba(0.20, 0.45, 0.85, 0.9),
            // Spacing + focus-ring width are scheme-independent.
            ..Self::default()
        }
    }

    /// Height of a standard one-line control: a text `line_height` plus the
    /// theme's vertical field padding above and below. Buttons, segments, list
    /// rows, fields and selects all size to this, so changing `field_pad_y`
    /// keeps every control the same height (no per-widget magic constant).
    pub fn control_height(&self, line_height: f32) -> f32 {
        line_height + 2.0 * self.field_pad_y
    }
}

/// Where a theme token's value comes from when a [`ThemeSpec`] is resolved.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Source<T> {
    /// The app set this token explicitly — used verbatim.
    Explicit(T),
    /// Follow the [`SystemPalette`] (the OS accent / colour-scheme), falling back to
    /// the built-in default when the platform exposes nothing for it.
    System,
    /// The design system's built-in default.
    Default,
}

// By hand, not derived: `#[derive(Default)]` would add a spurious `T: Default`
// bound, dropping `Source<Color>: Default` (a `Color` has no `Default`).
#[allow(clippy::derivable_impls)]
impl<T> Default for Source<T> {
    fn default() -> Self {
        Source::Default
    }
}

impl<T: Copy> Source<T> {
    /// Resolves to a concrete value: explicit verbatim; the `system` value if the
    /// platform provided one, else `default`; `default` otherwise.
    pub fn resolve(self, system: Option<T>, default: T) -> T {
        match self {
            Source::Explicit(value) => value,
            Source::System => system.unwrap_or(default),
            Source::Default => default,
        }
    }
}

/// The platform-provided palette a [`Source::System`] token resolves from. A
/// windowing/portal backend fills what the OS exposes (its accent colour, a
/// light/dark scheme mapped onto ink/surface/…); a `None` field falls back to the
/// design-system default. Default-empty — no platform info means every `System`
/// token lands on its default.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SystemPalette {
    pub control_bg: Option<Color>,
    pub ink: Option<Color>,
    pub muted: Option<Color>,
    pub accent: Option<Color>,
    pub surface: Option<Color>,
    pub background: Option<Color>,
    /// The OS may tune the focus-ring colour with the scheme; `None` keeps the
    /// design-system default. (There is no portable OS "focus ring" value, but a
    /// light scheme wants the light-tuned ring — see [`Self::from_appearance`].)
    pub focus_ring_color: Option<Color>,
}

impl SystemPalette {
    /// Builds a palette from the OS [`Appearance`] a backend read (e.g. via
    /// `default_dbus::read_appearance`). A [`ColorScheme::Light`] system fills the
    /// neutral tokens from [`Theme::light`]; `Dark`/`NoPreference` leave them unset
    /// (the built-in defaults are already dark). The OS accent, when present,
    /// overrides the scheme's accent (its RGB is used as-is, matching the theme's
    /// other literal colours).
    pub fn from_appearance(appearance: &Appearance) -> Self {
        let mut palette = match appearance.color_scheme {
            ColorScheme::Light => {
                let light = Theme::light();
                Self {
                    control_bg: Some(light.control_bg),
                    ink: Some(light.ink),
                    muted: Some(light.muted),
                    accent: Some(light.accent),
                    surface: Some(light.surface),
                    background: Some(light.background),
                    focus_ring_color: Some(light.focus_ring_color),
                }
            }
            ColorScheme::Dark | ColorScheme::NoPreference => Self::default(),
        };
        if let Some([r, g, b]) = appearance.accent {
            palette.accent = Some(Color::rgb(r as f32, g as f32, b as f32));
        }
        palette
    }
}

/// A theme **specification**: each token names where its value comes from
/// ([`Source`]). The app overrides the tokens it cares about and leaves the rest to
/// follow the system (or fall back to defaults), then [`resolve`](Self::resolve)s it
/// against a [`SystemPalette`] into the flat [`Theme`] the components consume —
/// `ThemeSpec { accent: Source::Explicit(brand), ..Default::default() }`. The
/// padding/focus-ring tokens have no system source, so `System` resolves them to the
/// default. Default is **all-`System`**: honour the OS where it can, else default.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThemeSpec {
    pub pad: Source<f32>,
    pub gap: Source<f32>,
    pub field_pad_y: Source<f32>,
    pub control_bg: Source<Color>,
    pub ink: Source<Color>,
    pub muted: Source<Color>,
    pub accent: Source<Color>,
    pub on_accent: Source<Color>,
    pub surface: Source<Color>,
    pub background: Source<Color>,
    pub focus_ring_width: Source<f32>,
    pub focus_ring_color: Source<Color>,
}

impl Default for ThemeSpec {
    fn default() -> Self {
        Self {
            pad: Source::System,
            gap: Source::System,
            field_pad_y: Source::System,
            control_bg: Source::System,
            ink: Source::System,
            muted: Source::System,
            accent: Source::System,
            on_accent: Source::System,
            surface: Source::System,
            background: Source::System,
            focus_ring_width: Source::System,
            focus_ring_color: Source::System,
        }
    }
}

impl ThemeSpec {
    /// Resolves to the flat [`Theme`] the components read, mixing explicit values,
    /// the `system` palette, and the built-in defaults per token.
    pub fn resolve(&self, system: &SystemPalette) -> Theme {
        let base = Theme::default();
        Theme {
            // Spacing + the focus-ring width have no system source: `System` → default.
            pad: self.pad.resolve(None, base.pad),
            gap: self.gap.resolve(None, base.gap),
            field_pad_y: self.field_pad_y.resolve(None, base.field_pad_y),
            focus_ring_width: self.focus_ring_width.resolve(None, base.focus_ring_width),
            // Colours can follow the platform palette.
            control_bg: self.control_bg.resolve(system.control_bg, base.control_bg),
            ink: self.ink.resolve(system.ink, base.ink),
            muted: self.muted.resolve(system.muted, base.muted),
            accent: self.accent.resolve(system.accent, base.accent),
            // `on_accent` has no OS source (no portable value); `System` → default.
            on_accent: self.on_accent.resolve(None, base.on_accent),
            surface: self.surface.resolve(system.surface, base.surface),
            background: self.background.resolve(system.background, base.background),
            // The focus ring follows the scheme (`from_appearance` fills it for light).
            focus_ring_color: self
                .focus_ring_color
                .resolve(system.focus_ring_color, base.focus_ring_color),
        }
    }
}

/// Paints the theme's focus ring just inside `[origin, origin+size]` — four thin
/// quads over the element's content (the focus layer's mechanism is the core's; the
/// cue's *look* is this design system's, so the components draw their own from the
/// theme rather than the core's neutral default).
fn paint_focus_ring(list: &mut DrawList, origin: Vec2, size: Vec2, theme: &Theme) {
    let (w, color) = (theme.focus_ring_width, theme.focus_ring_color);
    list.quad(Rect::new(origin.x, origin.y, size.x, w), color);
    list.quad(Rect::new(origin.x, origin.y + size.y - w, size.x, w), color);
    list.quad(Rect::new(origin.x, origin.y, w, size.y), color);
    list.quad(Rect::new(origin.x + size.x - w, origin.y, w, size.y), color);
}

pub struct ButtonElement {
    id: Id,
    text: String,
    /// Whether this button holds keyboard focus, refreshed each keyboard pass —
    /// drives the focus-ring paint and keyboard activation.
    focused: bool,
    origin: Vec2,
    size: Vec2,
    theme: Theme,
}

impl Element for ButtonElement {
    fn id(&self) -> Id {
        self.id
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, font: &Font, available: Vec2) -> Vec2 {
        let text_w = font.measure(&self.text) + 2.0 * self.theme.pad;
        let text_h = self.theme.control_height(font.line_height());
        let w = if available.x.is_finite() && available.x > 0.0 {
            available.x
        } else {
            text_w
        };
        let h = text_h;
        self.size = Vec2::new(w, h);
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        list.quad(Rect::at(self.origin, self.size), self.theme.control_bg);
        let x = self.origin.x + self.theme.pad;
        let y = self.origin.y + (self.size.y - font.line_height()) / 2.0 + font.ascent();
        font.draw_text(list, &self.text, x, y, self.theme.ink);
        if self.focused {
            paint_focus_ring(list, self.origin, self.size, &self.theme);
        }
    }
    fn hit(&self, point: Vec2, _path: &mut Vec<Id>) -> bool {
        Rect::at(self.origin, self.size).contains(point.x, point.y)
    }
    fn accepts_focus(&self) -> bool {
        true
    }
    fn on_key(
        &mut self,
        focus: Option<Id>,
        keys: &Keys,
        _typed: &str,
        _clipboard: &mut dyn Clipboard,
        cx: &mut EventCx,
    ) -> bool {
        self.focused = activate_on_key(self.id, focus, keys, cx);
        self.focused
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// A clickable button. Its `on_click` — a boxed `Fn(&mut State)`, so it may
/// **capture** (a row index, an order id) — runs when the button is pressed.
pub struct Button<State> {
    text: String,
    on_click: Box<dyn Fn(&mut State) + 'static>,
    theme: Theme,
}

impl<State: 'static> View<State> for Button<State> {
    type Element = ButtonElement;
    type ViewState = ();

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let id = cx.alloc_id();
        (
            id,
            (),
            ButtonElement {
                id,
                text: self.text.clone(),
                focused: false,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
                theme: self.theme,
            },
        )
    }

    fn rebuild(
        &self,
        _cx: &mut Cx,
        prev: &Self,
        _id: &mut Id,
        _view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        if self.text != prev.text {
            element.text = self.text.clone();
        }
        if self.theme != prev.theme {
            element.theme = self.theme;
        }
    }

    fn message(
        &self,
        id_path: &[Id],
        _view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        if id_path.is_empty()
            && let Event::Click = event
        {
            (self.on_click)(app);
        }
    }
}

/// A button labeled `text` that runs `on_click` with `&mut State` when pressed,
/// painted in `theme`. `on_click` may capture (a non-capturing `fn`/closure still
/// coerces), so a dynamic list can hand each row a handler closing over its index.
pub fn button<State>(
    theme: Theme,
    text: impl Into<String>,
    on_click: impl Fn(&mut State) + 'static,
) -> Button<State> {
    Button {
        text: text.into(),
        on_click: Box::new(on_click),
        theme,
    }
}

// ── Segmented control: a horizontal mutually-exclusive toggle group ──

pub struct SegmentedElement {
    id: Id,
    labels: Vec<String>,
    selected: usize,
    origin: Vec2,
    size: Vec2,
    /// Each segment's width, set in `layout` (sized to its label) — also the
    /// hit-test boundaries the press is mapped through.
    widths: Vec<f32>,
    theme: Theme,
}

impl Element for SegmentedElement {
    fn id(&self) -> Id {
        self.id
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, font: &Font, _available: Vec2) -> Vec2 {
        self.widths = self
            .labels
            .iter()
            .map(|l| font.measure(l) + 2.0 * self.theme.pad)
            .collect();
        self.size = Vec2::new(
            self.widths.iter().sum(),
            self.theme.control_height(font.line_height()),
        );
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        let baseline = self.origin.y + self.theme.field_pad_y + font.ascent();
        let mut x = self.origin.x;
        for (i, label) in self.labels.iter().enumerate() {
            let w = self.widths.get(i).copied().unwrap_or(0.0);
            // The selected segment fills with the theme accent (its label in
            // `on_accent` for contrast); the rest with `control_bg` and `ink`. A 1px
            // gap reads the segments apart.
            let selected = i == self.selected;
            let bg = if selected {
                self.theme.accent
            } else {
                self.theme.control_bg
            };
            let ink = if selected {
                self.theme.on_accent
            } else {
                self.theme.ink
            };
            list.quad(
                Rect::new(x, self.origin.y, (w - 1.0).max(0.0), self.size.y),
                bg,
            );
            font.draw_text(list, label, x + self.theme.pad, baseline, ink);
            x += w;
        }
    }
    fn hit(&self, point: Vec2, _path: &mut Vec<Id>) -> bool {
        Rect::at(self.origin, self.size).contains(point.x, point.y)
    }
    fn on_pointer(&mut self, input: &PointerInput, cx: &mut EventCx) -> Handled {
        if input.pressed && Rect::at(self.origin, self.size).contains(input.pos.x, input.pos.y) {
            // Map the press x to a segment and report it as the new selection.
            let mut x = self.origin.x;
            for (i, &w) in self.widths.iter().enumerate() {
                if input.pos.x < x + w {
                    cx.emit(Event::Picked(i));
                    return Handled::Consumed;
                }
                x += w;
            }
        }
        Handled::Ignored
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// A horizontal toggle group (a "segmented control"): mutually-exclusive options,
/// the selected one filled with the theme accent. `on_select` runs with the picked
/// index — a filter bar (All / Active / Completed), a tab strip, a mode switch.
pub struct Segmented<State> {
    labels: Vec<String>,
    selected: usize,
    on_select: Callback<State, usize>,
    theme: Theme,
}

impl<State: 'static> View<State> for Segmented<State> {
    type Element = SegmentedElement;
    type ViewState = ();

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let id = cx.alloc_id();
        (
            id,
            (),
            SegmentedElement {
                id,
                labels: self.labels.clone(),
                selected: self.selected,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
                widths: Vec::new(),
                theme: self.theme,
            },
        )
    }

    fn rebuild(
        &self,
        _cx: &mut Cx,
        prev: &Self,
        _id: &mut Id,
        _view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        if self.labels != prev.labels {
            element.labels = self.labels.clone();
        }
        element.selected = self.selected;
        if self.theme != prev.theme {
            element.theme = self.theme;
        }
    }

    fn message(
        &self,
        id_path: &[Id],
        _view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        if id_path.is_empty()
            && let Event::Picked(index) = event
        {
            (self.on_select)(app, index);
        }
    }
}

/// A segmented control over `labels`, with `selected` filled in the theme accent;
/// `on_select(state, index)` runs when a segment is pressed.
pub fn segmented<State>(
    theme: Theme,
    labels: impl IntoIterator<Item = impl Into<String>>,
    selected: usize,
    on_select: impl Fn(&mut State, usize) + 'static,
) -> Segmented<State> {
    Segmented {
        labels: labels.into_iter().map(Into::into).collect(),
        selected,
        on_select: Box::new(on_select),
        theme,
    }
}

// ── Progress bar: a display-only fill ──

pub struct ProgressElement {
    id: Id,
    /// Clamped to `0.0..=1.0` when painted.
    fraction: f32,
    origin: Vec2,
    size: Vec2,
    theme: Theme,
}

impl Element for ProgressElement {
    fn id(&self) -> Id {
        self.id
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, font: &Font, available: Vec2) -> Vec2 {
        // Fill the available width like every other control (a caller wanting a
        // fixed-width bar constrains it with a box); fall back to a sensible width
        // only when the width is unbounded. The bar height tracks the text line so
        // it scales with the font / DPI.
        let width = if available.x.is_finite() {
            available.x.max(0.0)
        } else {
            font.line_height() * 12.0
        };
        self.size = Vec2::new(width, font.line_height() * 0.8);
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
    }
    fn paint(&self, _font: &Font, list: &mut DrawList) {
        list.quad(Rect::at(self.origin, self.size), self.theme.control_bg);
        let filled = self.size.x * self.fraction.clamp(0.0, 1.0);
        if filled > 0.0 {
            list.quad(
                Rect::new(self.origin.x, self.origin.y, filled, self.size.y),
                self.theme.accent,
            );
        }
    }
    fn hit(&self, _point: Vec2, _path: &mut Vec<Id>) -> bool {
        false
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// A display-only progress bar: a track filled `fraction` (0..1) of the way in the
/// theme accent. Non-interactive — a status readout (a timer, a download).
pub struct Progress {
    fraction: f32,
    theme: Theme,
}

impl<State: 'static> View<State> for Progress {
    type Element = ProgressElement;
    type ViewState = ();

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let id = cx.alloc_id();
        (
            id,
            (),
            ProgressElement {
                id,
                fraction: self.fraction,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
                theme: self.theme,
            },
        )
    }

    fn rebuild(
        &self,
        _cx: &mut Cx,
        _prev: &Self,
        _id: &mut Id,
        _view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        element.fraction = self.fraction;
        element.theme = self.theme;
    }

    fn message(
        &self,
        _id_path: &[Id],
        _view_state: &mut Self::ViewState,
        _event: Event,
        _app: &mut State,
    ) {
    }
}

/// A progress bar filled `fraction` (clamped to 0..1) of the way.
pub fn progress(theme: Theme, fraction: f32) -> Progress {
    Progress { fraction, theme }
}

// ── List box: a vertical single-selection list ──

pub struct ListBoxElement {
    id: Id,
    items: Vec<String>,
    selected: Option<usize>,
    origin: Vec2,
    size: Vec2,
    /// Row height, set in `layout` — also the press-to-row divisor.
    row_height: f32,
    theme: Theme,
}

impl Element for ListBoxElement {
    fn id(&self) -> Id {
        self.id
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, font: &Font, available: Vec2) -> Vec2 {
        self.row_height = self.theme.control_height(font.line_height());
        self.size = Vec2::new(
            available.x.max(0.0),
            self.row_height * self.items.len() as f32,
        );
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        let mut y = self.origin.y;
        for (i, item) in self.items.iter().enumerate() {
            // The selected row fills with the accent and draws its text in
            // `on_accent` for contrast; the rest draw `ink` on the bare surface.
            let selected = Some(i) == self.selected;
            if selected {
                list.quad(
                    Rect::new(self.origin.x, y, self.size.x, self.row_height),
                    self.theme.accent,
                );
            }
            font.draw_text(
                list,
                item,
                self.origin.x + self.theme.pad,
                y + self.theme.field_pad_y + font.ascent(),
                if selected {
                    self.theme.on_accent
                } else {
                    self.theme.ink
                },
            );
            y += self.row_height;
        }
    }
    fn hit(&self, point: Vec2, _path: &mut Vec<Id>) -> bool {
        Rect::at(self.origin, self.size).contains(point.x, point.y)
    }
    fn on_pointer(&mut self, input: &PointerInput, cx: &mut EventCx) -> Handled {
        if input.pressed && Rect::at(self.origin, self.size).contains(input.pos.x, input.pos.y) {
            let row = ((input.pos.y - self.origin.y) / self.row_height) as usize;
            if row < self.items.len() {
                cx.emit(Event::Picked(row));
                return Handled::Consumed;
            }
        }
        Handled::Ignored
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// A vertical single-selection list: the selected row is filled with the theme
/// accent; pressing a row reports its index. `on_select` runs with the picked
/// index — a name list, a CRUD record list.
pub struct ListBox<State> {
    items: Vec<String>,
    selected: Option<usize>,
    on_select: Callback<State, usize>,
    theme: Theme,
}

impl<State: 'static> View<State> for ListBox<State> {
    type Element = ListBoxElement;
    type ViewState = ();

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let id = cx.alloc_id();
        (
            id,
            (),
            ListBoxElement {
                id,
                items: self.items.clone(),
                selected: self.selected,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
                row_height: 0.0,
                theme: self.theme,
            },
        )
    }

    fn rebuild(
        &self,
        _cx: &mut Cx,
        prev: &Self,
        _id: &mut Id,
        _view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        if self.items != prev.items {
            element.items = self.items.clone();
        }
        element.selected = self.selected;
        if self.theme != prev.theme {
            element.theme = self.theme;
        }
    }

    fn message(
        &self,
        id_path: &[Id],
        _view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        if id_path.is_empty()
            && let Event::Picked(index) = event
        {
            (self.on_select)(app, index);
        }
    }
}

/// A single-selection list over `items`, with `selected` highlighted; `on_select`
/// runs with the picked row index.
pub fn list_box<State>(
    theme: Theme,
    items: impl IntoIterator<Item = impl Into<String>>,
    selected: Option<usize>,
    on_select: impl Fn(&mut State, usize) + 'static,
) -> ListBox<State> {
    ListBox {
        items: items.into_iter().map(Into::into).collect(),
        selected,
        on_select: Box::new(on_select),
        theme,
    }
}

const CHECK_MARK_INSET: f32 = 4.0; // inset of the filled mark inside the box

pub struct CheckboxElement {
    id: Id,
    label: String,
    checked: bool,
    /// Whether this checkbox holds keyboard focus (focus-ring + activation).
    focused: bool,
    origin: Vec2,
    size: Vec2,
    theme: Theme,
}

impl Element for CheckboxElement {
    fn id(&self) -> Id {
        self.id
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, font: &Font, _available: Vec2) -> Vec2 {
        let box_side = font.line_height();
        self.size = Vec2::new(
            box_side + self.theme.gap + font.measure(&self.label),
            box_side,
        );
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        let box_side = self.size.y;
        list.quad(
            Rect::new(self.origin.x, self.origin.y, box_side, box_side),
            self.theme.control_bg,
        );
        if self.checked {
            list.quad(
                Rect::new(
                    self.origin.x + CHECK_MARK_INSET,
                    self.origin.y + CHECK_MARK_INSET,
                    box_side - 2.0 * CHECK_MARK_INSET,
                    box_side - 2.0 * CHECK_MARK_INSET,
                ),
                self.theme.accent,
            );
        }
        font.draw_text(
            list,
            &self.label,
            self.origin.x + box_side + self.theme.gap,
            self.origin.y + font.ascent(),
            self.theme.ink,
        );
        if self.focused {
            paint_focus_ring(list, self.origin, self.size, &self.theme);
        }
    }
    fn hit(&self, point: Vec2, _path: &mut Vec<Id>) -> bool {
        Rect::at(self.origin, self.size).contains(point.x, point.y)
    }
    fn accepts_focus(&self) -> bool {
        true
    }
    fn on_key(
        &mut self,
        focus: Option<Id>,
        keys: &Keys,
        _typed: &str,
        _clipboard: &mut dyn Clipboard,
        cx: &mut EventCx,
    ) -> bool {
        self.focused = activate_on_key(self.id, focus, keys, cx);
        self.focused
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// A labelled toggle: a box (filled when `checked`) beside `label`. Clicking the
/// row runs `on_toggle` with `&mut State` — the app flips its own bool, and the
/// next `view` reflects it. `on_toggle` may capture.
pub struct Checkbox<State> {
    label: String,
    checked: bool,
    on_toggle: Box<dyn Fn(&mut State) + 'static>,
    theme: Theme,
}

impl<State: 'static> View<State> for Checkbox<State> {
    type Element = CheckboxElement;
    type ViewState = ();

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let id = cx.alloc_id();
        (
            id,
            (),
            CheckboxElement {
                id,
                label: self.label.clone(),
                checked: self.checked,
                focused: false,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
                theme: self.theme,
            },
        )
    }

    fn rebuild(
        &self,
        _cx: &mut Cx,
        prev: &Self,
        _id: &mut Id,
        _view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        if self.label != prev.label {
            element.label = self.label.clone();
        }
        if self.checked != prev.checked {
            element.checked = self.checked;
        }
        if self.theme != prev.theme {
            element.theme = self.theme;
        }
    }

    fn message(
        &self,
        id_path: &[Id],
        _view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        if id_path.is_empty()
            && let Event::Click = event
        {
            (self.on_toggle)(app);
        }
    }
}

/// A labelled checkbox showing `checked`; clicking runs `on_toggle` (which flips
/// the app's own bool). See [`Checkbox`].
pub fn checkbox<State>(
    theme: Theme,
    label: impl Into<String>,
    checked: bool,
    on_toggle: impl Fn(&mut State) + 'static,
) -> Checkbox<State> {
    Checkbox {
        label: label.into(),
        checked,
        on_toggle: Box::new(on_toggle),
        theme,
    }
}

/// Retained element of a [`Slider`]: owns the track geometry + value, and on
/// press/drag maps the pointer x to a value, emits [`Event::Changed`], and
/// requests pointer capture so the drag survives leaving the row. Focusable —
/// the arrow keys / Home / End adjust the value from the keyboard.
pub struct SliderElement {
    id: Id,
    value: f32,
    min: f32,
    max: f32,
    /// Snap increment; `0` = continuous (no snap).
    step: f32,
    /// A drag in progress (set on press, cleared on release) — while set the
    /// element keeps mapping the pointer to a value, even outside its bounds.
    dragging: bool,
    focused: bool,
    origin: Vec2,
    size: Vec2,
    theme: Theme,
}

impl SliderElement {
    /// Snaps `value` to the [`step`](Self::step) grid (when set) and clamps it to
    /// `[min, max]`.
    fn snap(&self, value: f32) -> f32 {
        let snapped = if self.step > 0.0 {
            self.min + ((value - self.min) / self.step).round() * self.step
        } else {
            value
        };
        snapped.clamp(self.min, self.max)
    }

    /// The value the pointer's x maps to on the track (snapped + clamped).
    fn value_at(&self, x: f32) -> f32 {
        let frac = if self.size.x > 0.0 {
            ((x - self.origin.x) / self.size.x).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.snap(self.min + frac * (self.max - self.min))
    }

    fn fraction(&self) -> f32 {
        if self.max > self.min {
            ((self.value - self.min) / (self.max - self.min)).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

impl Element for SliderElement {
    fn id(&self) -> Id {
        self.id
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, font: &Font, available: Vec2) -> Vec2 {
        // Fills the row width; a fixed height for the track + thumb.
        self.size = Vec2::new(available.x, font.line_height());
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        // Track + thumb scale with the text line, so they track the font / DPI.
        let track_h = font.line_height() * 0.34;
        let thumb_w = font.line_height() * 0.57;
        let mid_y = self.origin.y + self.size.y / 2.0;
        let track = Rect::new(self.origin.x, mid_y - track_h / 2.0, self.size.x, track_h);
        list.quad(track, self.theme.control_bg);
        let frac = self.fraction();
        list.quad(
            Rect::new(track.x, track.y, track.size.x * frac, track.size.y),
            self.theme.accent,
        );
        let thumb_x = self.origin.x + frac * (self.size.x - thumb_w);
        list.quad(
            Rect::new(thumb_x, self.origin.y, thumb_w, self.size.y),
            self.theme.ink,
        );
        if self.focused {
            paint_focus_ring(list, self.origin, self.size, &self.theme);
        }
    }
    fn hit(&self, _point: Vec2, _path: &mut Vec<Id>) -> bool {
        // The press/drag is handled in `pointer` (which captures); not a click.
        false
    }
    fn accepts_focus(&self) -> bool {
        true
    }
    fn on_pointer(&mut self, input: &PointerInput, cx: &mut EventCx) -> Handled {
        if !input.left_down {
            self.dragging = false;
            return Handled::Ignored;
        }
        let over = Rect::at(self.origin, self.size).contains(input.pos.x, input.pos.y);
        if input.pressed && over {
            self.dragging = true;
            cx.request_capture();
            // Take focus so the keyboard can fine-tune after the press.
            cx.request_focus(self.id);
        }
        if self.dragging {
            // Emit the new value; the view's callback stores it, and the rebuild
            // writes it back to this element (so the thumb tracks).
            cx.emit(Event::Changed(self.value_at(input.pos.x)));
            return Handled::Consumed;
        }
        Handled::Ignored
    }
    fn on_key(
        &mut self,
        focus: Option<Id>,
        keys: &Keys,
        _typed: &str,
        _clipboard: &mut dyn Clipboard,
        cx: &mut EventCx,
    ) -> bool {
        self.focused = Some(self.id) == focus;
        if self.focused {
            // One step (or 1% of the range when continuous) per arrow; Home/End jump
            // to the ends. The new value goes out via `Changed`, like a drag.
            let inc = if self.step > 0.0 {
                self.step
            } else {
                (self.max - self.min) / 100.0
            };
            for (index, event) in keys.events().iter().enumerate() {
                if event.phase != Phase::Down {
                    continue;
                }
                let target = match event.logical.unwrap_or(event.code) {
                    KeyCode::ArrowLeft | KeyCode::ArrowDown => Some(self.value - inc),
                    KeyCode::ArrowRight | KeyCode::ArrowUp => Some(self.value + inc),
                    KeyCode::Home => Some(self.min),
                    KeyCode::End => Some(self.max),
                    _ => None,
                };
                if let Some(target) = target {
                    cx.emit(Event::Changed(self.snap(target)));
                    cx.mark_consumed(index);
                }
            }
        }
        self.focused
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// A value on a `[min, max]` track, dragged with the pointer (press anywhere on
/// the track jumps to it; the drag is captured, so it survives leaving the row).
/// `on_change(&mut State, f32)` receives the new value — the app stores it, and
/// the next `view` feeds it back. `on_change` may capture.
pub struct Slider<State> {
    value: f32,
    min: f32,
    max: f32,
    step: f32,
    on_change: Callback<State, f32>,
    theme: Theme,
}

impl<State: 'static> Slider<State> {
    /// Snap the value (drag *and* keyboard) to a `step` grid — for a discrete
    /// slider, so the thumb lands on multiples of `step` from `min`. Default
    /// (`0`) is continuous.
    pub fn step(mut self, step: f32) -> Self {
        self.step = step.max(0.0);
        self
    }
}

impl<State: 'static> View<State> for Slider<State> {
    type Element = SliderElement;
    type ViewState = ();

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let id = cx.alloc_id();
        (
            id,
            (),
            SliderElement {
                id,
                value: self.value,
                min: self.min,
                max: self.max,
                step: self.step,
                dragging: false,
                focused: false,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
                theme: self.theme,
            },
        )
    }

    fn rebuild(
        &self,
        _cx: &mut Cx,
        _prev: &Self,
        _id: &mut Id,
        _view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        // Feed the app's value back to the element so the thumb reflects state
        // (a drag updates state via the callback, then this writes it back).
        element.value = self.value;
        element.min = self.min;
        element.max = self.max;
        element.step = self.step;
        element.theme = self.theme;
    }

    fn message(
        &self,
        id_path: &[Id],
        _view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        if id_path.is_empty()
            && let Event::Changed(value) = event
        {
            (self.on_change)(app, value);
        }
    }
}

/// A draggable slider over `[min, max]` showing `value`; `on_change` receives the
/// new value as it drags (the app stores it). Focusable — arrow keys / Home / End
/// adjust it; add [`step`](Slider::step) for a discrete one. See [`Slider`].
pub fn slider<State>(
    theme: Theme,
    value: f32,
    min: f32,
    max: f32,
    on_change: impl Fn(&mut State, f32) + 'static,
) -> Slider<State> {
    Slider {
        value,
        min,
        max,
        step: 0.0,
        on_change: Box::new(on_change),
        theme,
    }
}

/// Retained element of a [`Select`]: a header, plus — when focused (open) — the
/// options listed inline below (the element grows). A press on the header opens
/// (takes focus); a press on an option emits [`Event::Picked`] and doesn't re-take
/// focus, so the host blurs it closed (as do a press elsewhere or Escape).
pub struct SelectElement {
    id: Id,
    options: Vec<String>,
    selected: usize,
    focused: bool,
    row_height: f32,
    origin: Vec2,
    size: Vec2,
    theme: Theme,
}

impl SelectElement {
    fn rect(&self) -> Rect {
        Rect::at(self.origin, self.size)
    }
}

impl Element for SelectElement {
    fn id(&self) -> Id {
        self.id
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, font: &Font, available: Vec2) -> Vec2 {
        self.row_height = self.theme.control_height(font.line_height());
        // Open (focused) → the header plus a row per option; closed → just the
        // header. The grown height reflows the content below.
        let rows = if self.focused {
            1 + self.options.len()
        } else {
            1
        };
        self.size = Vec2::new(available.x, self.row_height * rows as f32);
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        let rh = self.row_height;
        list.quad(
            Rect::new(self.origin.x, self.origin.y, self.size.x, rh),
            self.theme.control_bg,
        );
        let header = self
            .options
            .get(self.selected)
            .map(String::as_str)
            .unwrap_or("");
        let baseline = self.theme.field_pad_y + font.ascent();
        font.draw_text(
            list,
            header,
            self.origin.x + self.theme.pad,
            self.origin.y + baseline,
            self.theme.ink,
        );
        // Dropdown marker: a small filled down-triangle. The draw list has only
        // quads, so it's a few stacked rows narrowing to a point.
        let tri_h = (rh * 0.18).clamp(3.0, 7.0);
        let tri_cx = self.origin.x + self.size.x - self.theme.pad - tri_h;
        let tri_top = self.origin.y + (rh - tri_h) / 2.0;
        let rows = tri_h.ceil() as usize;
        for i in 0..rows {
            let half = tri_h * (1.0 - i as f32 / rows as f32);
            list.quad(
                Rect::new(tri_cx - half, tri_top + i as f32, 2.0 * half, 1.0),
                self.theme.ink,
            );
        }
        if self.focused {
            for (index, option) in self.options.iter().enumerate() {
                let y = self.origin.y + rh * (index as f32 + 1.0);
                let row = Rect::new(self.origin.x, y, self.size.x, rh);
                // A solid elevated surface for the open list, with the selected row
                // tinted by the theme accent (translucent, so it follows it).
                list.quad(row, self.theme.surface);
                if index == self.selected {
                    list.quad(row, self.theme.accent.with_alpha(0.25));
                }
                font.draw_text(
                    list,
                    option,
                    self.origin.x + self.theme.pad,
                    y + baseline,
                    self.theme.ink,
                );
            }
        }
    }
    fn hit(&self, _point: Vec2, _path: &mut Vec<Id>) -> bool {
        // Interaction is in `pointer` (open/pick); not a click message.
        false
    }
    fn on_pointer(&mut self, input: &PointerInput, cx: &mut EventCx) -> Handled {
        if !input.pressed || !self.rect().contains(input.pos.x, input.pos.y) {
            return Handled::Ignored;
        }
        if self.focused {
            // Open: a press on an option (below the header) picks it; a
            // press on the header just toggles shut. Either way we do not
            // re-take focus, so the host blurs this press and it closes.
            let local_y = input.pos.y - self.origin.y;
            if local_y >= self.row_height {
                let index = ((local_y - self.row_height) / self.row_height) as usize;
                if index < self.options.len() {
                    cx.emit(Event::Picked(index));
                }
            }
        } else {
            // Closed: open by taking focus.
            cx.request_focus(self.id);
        }
        Handled::Consumed
    }
    fn on_key(
        &mut self,
        focus: Option<Id>,
        _keys: &Keys,
        _typed: &str,
        _clipboard: &mut dyn Clipboard,
        cx: &mut EventCx,
    ) -> bool {
        self.focused = Some(self.id) == focus;
        if self.focused {
            // An open drop-down is modal: it owns the keyboard, shadowing the
            // keymap (even Ctrl/Alt shortcuts) and Tab until it closes.
            cx.capture_keys();
        }
        self.focused
    }
    fn accepts_focus(&self) -> bool {
        true
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// An inline drop-down over `options` showing `selected`. Click the header to
/// open (it takes keyboard focus); the list expands below, moving content down.
/// Click an option to pick it (`on_pick(&mut State, usize)`), or click away /
/// press Escape to close. `on_pick` may capture.
pub struct Select<State> {
    options: Vec<String>,
    selected: usize,
    on_pick: Callback<State, usize>,
    theme: Theme,
}

impl<State: 'static> View<State> for Select<State> {
    type Element = SelectElement;
    type ViewState = ();

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let id = cx.alloc_id();
        (
            id,
            (),
            SelectElement {
                id,
                options: self.options.clone(),
                selected: self.selected,
                focused: false,
                row_height: 0.0,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
                theme: self.theme,
            },
        )
    }

    fn rebuild(
        &self,
        _cx: &mut Cx,
        prev: &Self,
        _id: &mut Id,
        _view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        if self.options != prev.options {
            element.options = self.options.clone();
        }
        if self.selected != prev.selected {
            element.selected = self.selected;
        }
        if self.theme != prev.theme {
            element.theme = self.theme;
        }
    }

    fn message(
        &self,
        id_path: &[Id],
        _view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        if id_path.is_empty()
            && let Event::Picked(index) = event
        {
            (self.on_pick)(app, index);
        }
    }
}

/// An inline drop-down over `options` showing `selected`; `on_pick` receives the
/// chosen index. See [`Select`].
pub fn select<State>(
    theme: Theme,
    options: impl IntoIterator<Item = impl Into<String>>,
    selected: usize,
    on_pick: impl Fn(&mut State, usize) + 'static,
) -> Select<State> {
    Select {
        options: options.into_iter().map(Into::into).collect(),
        selected,
        on_pick: Box::new(on_pick),
        theme,
    }
}

/// The framework's editable **text input** — single-line by default,
/// [`multiline`](TextInput::multiline)/[`rows`](TextInput::rows) for a growing,
/// scrolling text area. Click to place the caret, drag to select; word/line motion,
/// multi-line edits, undo/redo and copy/cut/paste come from the shared [`edit`]
/// core. `on_edit(&mut State, String)` receives the new text after each edit; the
/// builders add a placeholder, Enter-to-submit and the [`Wrap`] mode. Single-line
/// keeps newlines out and scrolls horizontally; Tab/Shift+Tab cycles fields,
/// Escape blurs.
pub struct TextInput<State> {
    text: String,
    multiline: bool,
    rows: usize,
    placeholder: String,
    wrap: Wrap,
    on_edit: Callback<State, String>,
    on_submit: Option<Action<State>>,
    on_focus_change: Option<Callback<State, bool>>,
    fill_height: bool,
    menu_active: bool,
    focus_keeps_caret: bool,
    blur_on_enter: bool,
    autofocus: bool,
    indent: IndentStyle,
    theme: Theme,
}

impl<State: 'static> TextInput<State> {
    /// Makes it multi-line (at least 3 rows, growing with content); Enter inserts a
    /// newline. Pair with [`rows`](Self::rows)/[`wrap`](Self::wrap).
    pub fn multiline(mut self) -> Self {
        self.multiline = true;
        self
    }

    /// Multi-line with at least `rows` visible rows (implies [`multiline`](Self::multiline)).
    pub fn rows(mut self, rows: usize) -> Self {
        self.multiline = true;
        self.rows = rows.max(1);
        self
    }

    /// Line handling when multi-line: [`Wrap::Soft`] (default) or [`Wrap::Scroll`].
    pub fn wrap(mut self, wrap: Wrap) -> Self {
        self.wrap = wrap;
        self
    }

    /// Sets the empty-state placeholder text.
    pub fn placeholder(mut self, text: impl Into<String>) -> Self {
        self.placeholder = text.into();
        self
    }

    /// Makes plain Enter fire `on_submit` instead of inserting a newline (single-line
    /// always submits on Enter if set; multi-line: Shift+Enter still inserts one).
    pub fn on_submit(mut self, on_submit: impl Fn(&mut State) + 'static) -> Self {
        self.on_submit = Some(Box::new(on_submit));
        self
    }

    /// A callback fired when the field gains (`true`) or loses (`false`) keyboard
    /// focus — e.g. to expand an inline editor while it is being edited.
    pub fn on_focus_change(mut self, on_focus_change: impl Fn(&mut State, bool) + 'static) -> Self {
        self.on_focus_change = Some(Box::new(on_focus_change));
        self
    }

    /// Makes the input expand to occupy all available vertical space.
    pub fn fill_height(mut self) -> Self {
        self.fill_height = true;
        self
    }

    /// A click on an *unfocused* field only focuses it — it keeps the existing
    /// caret/selection instead of moving the caret to the click. For a
    /// click-to-open inline editor (a collapsed text part): opening it restores
    /// where the user left off, rather than jumping the caret to the click. Once
    /// focused, clicks position the caret as usual.
    pub fn focus_keeps_caret(mut self) -> Self {
        self.focus_keeps_caret = true;
        self
    }

    /// Plain Enter drops keyboard focus (committing the edit) instead of inserting
    /// a newline or submitting — for an inline editor that should close on Enter,
    /// like an expanded message part. Shift+Enter still inserts a newline.
    pub fn blur_on_enter(mut self) -> Self {
        self.blur_on_enter = true;
        self
    }

    /// How Tab / Shift+Tab indent (default: 4 spaces) — e.g. tabs for a code field.
    pub fn indent(mut self, indent: IndentStyle) -> Self {
        self.indent = indent;
        self
    }

    /// Takes keyboard focus on the field's first frame — for an editor that opens
    /// in place (e.g. a chip that expands into a text editor) without a click on
    /// the field itself. One-shot: it does not re-grab focus on later rebuilds.
    pub fn autofocus(mut self) -> Self {
        self.autofocus = true;
        self
    }

    /// While `active`, the field yields the menu-navigation keys (Up/Down, Tab,
    /// Escape) to a sibling completion menu: it consumes them (so the caret does
    /// not move) without editing, leaving the owner to act on them. Enter is left
    /// alone — it still fires `on_submit`, so the owner accepts the menu there (in
    /// one place). Typing still edits as usual.
    pub fn menu_active(mut self, active: bool) -> Self {
        self.menu_active = active;
        self
    }
}

impl<State: 'static> View<State> for TextInput<State> {
    type Element = TextInputElement;
    type ViewState = ();

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let id = cx.alloc_id();
        (
            id,
            (),
            TextInputElement {
                id,
                text: self.text.clone(),
                state: TextEditState {
                    indent: self.indent,
                    ..TextEditState::default()
                },
                placeholder: self.placeholder.clone(),
                submits: self.on_submit.is_some(),
                rows: if self.multiline { self.rows } else { 1 },
                focused: false,
                origin: Vec2::ZERO,
                size: Vec2::ZERO,
                lines: Vec::new(),
                line_height: 0.0,
                soft_wrap: self.multiline && self.wrap == Wrap::Soft,
                scroll_x: 0.0,
                scroll_y: 0.0,
                single_line: !self.multiline,
                fill_height: self.fill_height,
                menu_active: self.menu_active,
                focus_keeps_caret: self.focus_keeps_caret,
                blur_on_enter: self.blur_on_enter,
                autofocus_pending: self.autofocus,
                theme: self.theme,
                blink_phase: 0.0,
                caret_visible: true,
                drag_selects: false,
                scroll_to_caret: std::cell::Cell::new(true),
            },
        )
    }

    fn rebuild(
        &self,
        _cx: &mut Cx,
        _prev: &Self,
        _id: &mut Id,
        _view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        // The app holds the source of truth; an external change (a reset) replaces
        // the text and collapses to one clamped caret (the next `edit::apply`
        // re-syncs the index; the old extra cursors indexed the old text).
        if self.text != element.text {
            element.text = self.text.clone();
            let caret = element.state.cur().caret.min(element.text.len());
            element.state.place_caret(caret);
            element.scroll_to_caret.set(true);
        }
        element.placeholder = self.placeholder.clone();
        element.submits = self.on_submit.is_some();
        element.rows = if self.multiline { self.rows } else { 1 };
        element.soft_wrap = self.multiline && self.wrap == Wrap::Soft;
        element.single_line = !self.multiline;
        // NB: don't touch the cursors when collapsing to single-line — a field can
        // hold several carets and they must survive collapse→expand. A blurred
        // field reads cleanly anyway: the scroll resets to the start (layout, when
        // unfocused) and the selection highlight is hidden (paint, when unfocused).
        element.fill_height = self.fill_height;
        element.menu_active = self.menu_active;
        element.focus_keeps_caret = self.focus_keeps_caret;
        element.blur_on_enter = self.blur_on_enter;
        element.state.indent = self.indent;
        element.theme = self.theme;
    }

    fn message(
        &self,
        id_path: &[Id],
        _view_state: &mut Self::ViewState,
        event: Event,
        app: &mut State,
    ) {
        if !id_path.is_empty() {
            return;
        }
        match event {
            Event::Edited(text) => (self.on_edit)(app, text),
            Event::Changed(value) => {
                if let Some(on_focus_change) = &self.on_focus_change {
                    on_focus_change(app, value != 0.0);
                }
            }
            Event::Click => {
                if let Some(on_submit) = &self.on_submit {
                    on_submit(app);
                }
            }
            _ => {}
        }
    }
}

/// The editable [`TextInput`] over `text`; `on_edit` receives the new text after
/// each edit (the app stores it). Single-line by default — add `.multiline()` /
/// `.rows(n)` for a text area, plus `.placeholder(...)`, `.on_submit(...)`, `.wrap(...)`.
pub fn text_input<State>(
    theme: Theme,
    text: impl Into<String>,
    on_edit: impl Fn(&mut State, String) + 'static,
) -> TextInput<State> {
    TextInput {
        text: text.into(),
        multiline: false,
        rows: 3,
        placeholder: String::new(),
        wrap: Wrap::Soft,
        on_edit: Box::new(on_edit),
        on_submit: None,
        on_focus_change: None,
        fill_height: false,
        menu_active: false,
        focus_keeps_caret: false,
        blur_on_enter: false,
        autofocus: false,
        indent: IndentStyle::default(),
        theme,
    }
}

/// One visual line of a [`TextInput`]: its text, the x offset of every character
/// boundary (`char_xs[i]` is the pixel x of the boundary before `char_bytes[i]`),
/// and its top `y`. Built by [`wrap_text`]/[`lay_lines_no_wrap`]; it powers caret
/// placement, click-to-caret and selection rendering across lines.
struct WrapLine {
    text: String,
    char_xs: Vec<f32>,
    char_bytes: Vec<usize>,
    y: f32,
}

/// Greedy word-wraps `text` into `width`, recording per-character x/byte
/// boundaries. Breaks on `\n`, spaces and word boundaries; a word wider than
/// `width` is hard-broken per character so it can't escape the box.
fn wrap_text(font: &Font, text: &str, width: f32) -> Vec<WrapLine> {
    let line_height = font.line_height();
    let mut lines = Vec::new();

    let mut current_line = String::new();
    let mut current_xs = vec![0.0];
    let mut current_bytes = vec![0];
    let mut current_x = 0.0;
    let mut line_y = 0.0;

    let mut chars = text.char_indices().peekable();
    let mut buf = [0u8; 4];

    while let Some(&(idx, ch)) = chars.peek() {
        if ch == '\n' {
            chars.next();
            current_line.push(ch);
            current_xs.push(current_x);
            current_bytes.push(idx + 1);
            lines.push(WrapLine {
                text: std::mem::take(&mut current_line),
                char_xs: std::mem::replace(&mut current_xs, vec![0.0]),
                char_bytes: std::mem::replace(&mut current_bytes, vec![idx + 1]),
                y: line_y,
            });
            current_x = 0.0;
            line_y += line_height;
        } else if ch.is_whitespace() {
            chars.next();
            let char_width = font.measure(ch.encode_utf8(&mut buf));
            if current_x + char_width <= width || current_x == 0.0 {
                current_line.push(ch);
                current_x += char_width;
                current_xs.push(current_x);
                current_bytes.push(idx + ch.len_utf8());
            } else {
                lines.push(WrapLine {
                    text: std::mem::take(&mut current_line),
                    char_xs: std::mem::replace(&mut current_xs, vec![0.0, char_width]),
                    char_bytes: std::mem::replace(
                        &mut current_bytes,
                        vec![idx, idx + ch.len_utf8()],
                    ),
                    y: line_y,
                });
                current_line = ch.to_string();
                current_x = char_width;
                line_y += line_height;
            }
        } else {
            // Gather the next word, then place it whole (or wrap it onto a fresh
            // line, hard-breaking it per character if it alone exceeds `width`).
            let word_start = chars.peek().map(|&(idx, _)| idx).unwrap_or(0);
            let mut word_end = word_start;
            while let Some(&(idx, c)) = chars.peek() {
                if c == '\n' || c.is_whitespace() {
                    break;
                }
                chars.next();
                word_end = idx + c.len_utf8();
            }
            let word = &text[word_start..word_end];
            let word_width = font.measure(word);

            if current_x + word_width <= width || current_x == 0.0 {
                for (relative_idx, c) in word.char_indices() {
                    let c_idx = word_start + relative_idx;
                    let char_width = font.measure(c.encode_utf8(&mut buf));
                    current_line.push(c);
                    current_x += char_width;
                    current_xs.push(current_x);
                    current_bytes.push(c_idx + c.len_utf8());
                }
            } else {
                lines.push(WrapLine {
                    text: std::mem::take(&mut current_line),
                    char_xs: std::mem::replace(&mut current_xs, vec![0.0]),
                    char_bytes: std::mem::replace(&mut current_bytes, vec![word_start]),
                    y: line_y,
                });
                current_x = 0.0;
                line_y += line_height;
                for (relative_idx, c) in word.char_indices() {
                    let c_idx = word_start + relative_idx;
                    let char_width = font.measure(c.encode_utf8(&mut buf));
                    if current_x + char_width > width && current_x > 0.0 {
                        lines.push(WrapLine {
                            text: std::mem::take(&mut current_line),
                            char_xs: std::mem::replace(&mut current_xs, vec![0.0, char_width]),
                            char_bytes: std::mem::replace(
                                &mut current_bytes,
                                vec![c_idx, c_idx + c.len_utf8()],
                            ),
                            y: line_y,
                        });
                        current_line = c.to_string();
                        current_x = char_width;
                        line_y += line_height;
                    } else {
                        current_line.push(c);
                        current_x += char_width;
                        current_xs.push(current_x);
                        current_bytes.push(c_idx + c.len_utf8());
                    }
                }
            }
        }
    }

    if !current_line.is_empty() || lines.is_empty() || text.ends_with('\n') {
        lines.push(WrapLine {
            text: current_line,
            char_xs: current_xs,
            char_bytes: current_bytes,
            y: line_y,
        });
    }
    lines
}

/// How a multi-line [`TextInput`] handles lines too wide for its box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wrap {
    /// Soft-wrap: break on `\n` **and** at the box width (the default). The box
    /// grows taller; no horizontal scroll.
    Soft,
    /// Break on `\n` only; a long line keeps going and the box **scrolls
    /// horizontally** to follow the caret.
    Scroll,
}

/// Lays `text` into visual lines breaking **only on `\n`** (no soft-wrap), recording
/// per-character x/byte boundaries like [`wrap_text`]. Lines may exceed any width —
/// the element scrolls horizontally. Also the single-line path (text with no `\n`).
fn lay_lines_no_wrap(font: &Font, text: &str) -> Vec<WrapLine> {
    let line_height = font.line_height();
    let mut lines = Vec::new();
    let mut current_line = String::new();
    let mut current_xs = vec![0.0];
    let mut current_bytes = vec![0];
    let mut x = 0.0;
    let mut line_y = 0.0;
    let mut buf = [0u8; 4];
    for (idx, ch) in text.char_indices() {
        if ch == '\n' {
            current_line.push('\n');
            current_xs.push(x);
            current_bytes.push(idx + 1);
            lines.push(WrapLine {
                text: std::mem::take(&mut current_line),
                char_xs: std::mem::replace(&mut current_xs, vec![0.0]),
                char_bytes: std::mem::replace(&mut current_bytes, vec![idx + 1]),
                y: line_y,
            });
            x = 0.0;
            line_y += line_height;
        } else {
            x += font.measure(ch.encode_utf8(&mut buf));
            current_line.push(ch);
            current_xs.push(x);
            current_bytes.push(idx + ch.len_utf8());
        }
    }
    if !current_line.is_empty() || lines.is_empty() || text.ends_with('\n') {
        lines.push(WrapLine {
            text: current_line,
            char_xs: current_xs,
            char_bytes: current_bytes,
            y: line_y,
        });
    }
    lines
}

/// The one editable-text element behind [`TextInput`] (single- or multi-line).
/// It owns the caret/selection (editing via [`edit`]) and lays the
/// text into visual lines — soft-wrapped or `\n`-only with horizontal scroll
/// ([`Wrap`]) — rendering a selection and mapping clicks to the caret. `single_line`
/// pins it to one row and keeps newlines out.
pub struct TextInputElement {
    id: Id,
    text: String,
    state: TextEditState,
    placeholder: String,
    /// Whether Enter fires a submit (emitting [`Event::Click`]) instead of
    /// inserting a newline; Shift+Enter always inserts a newline.
    submits: bool,
    /// Minimum visible rows; the box grows past this with the wrapped content.
    rows: usize,
    focused: bool,
    origin: Vec2,
    size: Vec2,
    lines: Vec<WrapLine>,
    /// Line height cached from the last layout, for mapping pointer hits to the
    /// caret on the same wrapped lines `paint` drew.
    line_height: f32,
    /// Soft-wrap at the box width ([`Wrap::Soft`]) vs break on `\n` only and scroll
    /// horizontally ([`Wrap::Scroll`]).
    soft_wrap: bool,
    /// Horizontal scroll offset (px), kept so the caret stays in view in
    /// [`Wrap::Scroll`]; always `0` when soft-wrapping.
    scroll_x: f32,
    /// Vertical scroll offset (px), for a `fill_height` multi-line field whose
    /// content is taller than its box: it's capped to the box and scrolls to keep
    /// the caret line visible (so a tall text part scrolls instead of overflowing
    /// the rows below). `0` for single-line or auto-grown fields.
    scroll_y: f32,
    /// Single-line: exactly one row tall, and newlines never enter (Enter submits or
    /// does nothing; typed/pasted `\n` is stripped). Multi-line is the default.
    single_line: bool,
    fill_height: bool,
    /// While set, the menu-navigation keys (Up/Down, Tab, Escape) are consumed
    /// without editing, so a sibling completion menu can act on them. Enter is
    /// deliberately left alone — it still fires `on_submit` (the owner accepts the
    /// menu there, in one place).
    menu_active: bool,
    /// A click on this field while it's unfocused only focuses it (keeps the
    /// caret/selection), instead of moving the caret to the click — see
    /// [`TextInput::focus_keeps_caret`].
    focus_keeps_caret: bool,
    /// Plain Enter blurs the field (commits the inline edit) — see
    /// [`TextInput::blur_on_enter`].
    blur_on_enter: bool,
    /// Pending one-shot auto-focus — set on first build from
    /// [`TextInput::autofocus`], cleared once the field requests focus.
    autofocus_pending: bool,
    theme: Theme,
    /// Caret-blink phase (seconds since the last reset), advanced each focused frame off `cx.dt`
    /// and reset to `0` on a keystroke or click (so the caret sits solid while typing). Every cursor
    /// of this field shares it — they blink in sync. Retained across rebuilds.
    blink_phase: f32,
    /// Whether the caret(s) are in the visible half of the blink this frame — computed from
    /// `blink_phase` in `on_key`, read by `paint`.
    caret_visible: bool,
    /// Whether a held-button drag should extend the selection — set by the last press: `true` for a
    /// plain click (drag-selects), `false` for an alt-click (a multi-cursor toggle, not a selection),
    /// so alt-clicking a caret doesn't smear a stray selection from the held button.
    drag_selects: bool,
    /// Signals to the parent `ScrollElement` container that it should scroll to keep
    /// the primary caret in view during the next layout pass (due to typing or navigation).
    /// Reset to `false` when read by `caret_rect`.
    scroll_to_caret: std::cell::Cell<bool>,
}

/// Caret-blink half-period — visible for this long, then hidden for this long (the Win32/GTK
/// default of 530 ms).
const BLINK_SECS: f32 = 0.53;

impl TextInputElement {
    fn rect(&self) -> Rect {
        Rect::at(self.origin, self.size)
    }

    /// Pixel position (local to the text origin) of the caret at byte `index`.
    fn index_to_pos(&self, index: usize) -> (f32, f32) {
        for line in self.lines.iter().rev() {
            if line.char_bytes.is_empty() {
                continue;
            }
            let start = line.char_bytes[0];
            let end = *line.char_bytes.last().unwrap();
            if index >= start && index <= end {
                if let Some(pos) = line.char_bytes.iter().position(|&b| b == index) {
                    return (line.char_xs[pos], line.y);
                }
                // Between boundaries (a multi-byte char): nearest boundary.
                let best = line
                    .char_bytes
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, b)| b.abs_diff(index))
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                return (line.char_xs[best], line.y);
            }
        }
        self.lines
            .last()
            .and_then(|l| l.char_xs.last().map(|&x| (x, l.y)))
            .unwrap_or((0.0, 0.0))
    }

    /// Byte index nearest a local pixel position — for click/drag-to-caret.
    fn pos_to_index(&self, local: Vec2, line_height: f32) -> usize {
        if self.lines.is_empty() {
            return 0;
        }
        let line_idx = if local.y < 0.0 || line_height <= 0.0 {
            0
        } else {
            ((local.y / line_height) as usize).min(self.lines.len() - 1)
        };
        let line = &self.lines[line_idx];
        if line.char_xs.is_empty() {
            return 0;
        }
        let best = line
            .char_xs
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (**a - local.x).abs().total_cmp(&(**b - local.x).abs()))
            .map(|(i, _)| i)
            .unwrap_or(0);
        line.char_bytes[best]
    }

    fn content_height(&self, font: &Font) -> f32 {
        if self.single_line {
            return font.line_height() + 2.0 * self.theme.field_pad_y;
        }
        let wrapped = self
            .lines
            .last()
            .map(|l| l.y / font.line_height())
            .unwrap_or(0.0)
            + 1.0;
        wrapped.max(self.rows.max(1) as f32) * font.line_height() + 2.0 * self.theme.field_pad_y
    }

    fn all_cursors(&self) -> &[Cursor] {
        &self.state.cursors
    }

    /// Paints one selection's highlight: a quad per wrapped line it covers.
    fn paint_selection(
        &self,
        font: &Font,
        list: &mut DrawList,
        left: f32,
        top: f32,
        low: usize,
        high: usize,
    ) {
        for line in &self.lines {
            if line.char_bytes.is_empty() {
                continue;
            }
            let line_start = line.char_bytes[0];
            let line_end = *line.char_bytes.last().unwrap();
            if line_start < high && line_end > low {
                let sel_start = line_start.max(low);
                let sel_end = line_end.min(high);
                let start_idx = line
                    .char_bytes
                    .iter()
                    .position(|&b| b == sel_start)
                    .unwrap_or(0);
                let end_idx = line
                    .char_bytes
                    .iter()
                    .position(|&b| b == sel_end)
                    .unwrap_or(line.char_xs.len() - 1);
                let start_x = line.char_xs[start_idx];
                let end_x = line.char_xs[end_idx];
                list.quad(
                    Rect::new(
                        left + start_x,
                        top + line.y,
                        end_x - start_x,
                        font.line_height(),
                    ),
                    self.theme.accent.with_alpha(0.35),
                );
            }
        }
    }
}

impl Element for TextInputElement {
    fn id(&self) -> Id {
        self.id
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, font: &Font, available: Vec2) -> Vec2 {
        let text_width = (available.x - 2.0 * self.theme.pad).max(10.0);
        self.lines = if self.soft_wrap {
            wrap_text(font, &self.text, text_width)
        } else if self.single_line {
            // Single-line: collapse newlines to spaces so a multi-line value renders
            // as one line (like genuinely single-line text), not a clipped block.
            // `\n`→space keeps every byte offset, so the caret/selection stay valid.
            // Only allocate when a newline is actually present (the usual case has
            // none — don't heap-copy the text every layout pass).
            let flattened = if self.text.contains('\n') {
                std::borrow::Cow::Owned(self.text.replace('\n', " "))
            } else {
                std::borrow::Cow::Borrowed(self.text.as_str())
            };
            lay_lines_no_wrap(font, &flattened)
        } else {
            lay_lines_no_wrap(font, &self.text)
        };
        self.line_height = font.line_height();
        // Scroll horizontally to keep the caret in view (Scroll mode only). An
        // unfocused field shows from the start — so a collapsed text part reads
        // from its beginning, not wherever its caret last sat.
        if self.soft_wrap || !self.focused {
            self.scroll_x = 0.0;
        } else {
            let (caret_x, _) = self.index_to_pos(self.state.cur().caret.min(self.text.len()));
            if caret_x < self.scroll_x {
                self.scroll_x = caret_x;
            } else if caret_x > self.scroll_x + text_width {
                self.scroll_x = caret_x - text_width;
            }
            self.scroll_x = self.scroll_x.max(0.0);
        }
        // `fill_height` caps the field to its box (was: grew past it). A multi-line
        // field taller than its box scrolls vertically instead of overflowing the
        // rows below.
        let height = if self.fill_height && available.y.is_finite() {
            available.y
        } else {
            self.content_height(font)
        };
        self.size = Vec2::new(available.x, height);
        // Vertical scroll: keep the caret line in view inside a capped multi-line box.
        self.scroll_y = if self.fill_height && !self.single_line && available.y.is_finite() {
            let overflow = (self.content_height(font) - height).max(0.0);
            if overflow <= 0.0 {
                0.0
            } else {
                let (_, caret_y) = self.index_to_pos(self.state.cur().caret.min(self.text.len()));
                let mut sy = self.scroll_y;
                if caret_y < sy {
                    sy = caret_y;
                } else if caret_y + self.line_height > sy + height {
                    sy = caret_y + self.line_height - height;
                }
                sy.clamp(0.0, overflow)
            }
        } else {
            0.0
        };
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        list.quad(self.rect(), self.theme.control_bg);
        // In Scroll mode the content is offset by `scroll_x` and clipped to the box
        // so a long line stays inside it; Soft mode fits, so it neither offsets nor
        // clips (no extra batch).
        let offset_x = if self.soft_wrap { 0.0 } else { self.scroll_x };
        let left = self.origin.x + self.theme.pad - offset_x;
        // A box only one line tall, holding content that fits, is vertically centred
        // (a single-line field, or a collapsed one-line composer) so the text sits in
        // the middle. A taller box — a multi-row editor, or a focused composer opened
        // to several lines — is top-aligned (you type from the top) and scrolls.
        let one_line_box = self.size.y < 2.0 * font.line_height() + 2.0 * self.theme.field_pad_y;
        let top = if one_line_box && self.content_height(font) <= self.size.y + 0.5 {
            self.origin.y + (self.size.y - font.line_height()).max(0.0) / 2.0
        } else {
            // `scroll_y` (0 unless this is a capped, overflowing multi-line field)
            // shifts the content up so the caret line stays in view.
            self.origin.y + self.theme.field_pad_y - self.scroll_y
        };
        // Clip to the box in Scroll mode (long line) or for any capped multi-line
        // field (`fill_height`), whose content can exceed the box and must not
        // overflow the rows below; an auto-grown Soft field that fits doesn't clip.
        let clip = !self.soft_wrap || (self.fill_height && !self.single_line);
        let prev_clip = clip.then(|| {
            let prev = list.clip();
            list.set_clip(prev.intersect(&self.rect()));
            prev
        });

        if self.text.is_empty() && !self.placeholder.is_empty() {
            font.draw_text(
                list,
                &self.placeholder,
                left,
                top + font.ascent(),
                self.theme.muted,
            );
        }

        // Selection highlight — only while focused, so a blurred/collapsed field
        // shows no stray highlight (its cursors are preserved, just not drawn).
        if self.focused {
            for cursor in self.all_cursors() {
                if let Some((low, high)) = cursor.selection() {
                    self.paint_selection(font, list, left, top, low, high);
                }
            }
        }

        for line in &self.lines {
            font.draw_text(
                list,
                &line.text,
                left,
                top + line.y + font.ascent(),
                self.theme.ink,
            );
        }

        // A caret per cursor, in the visible half of the blink (`caret_visible`, computed in
        // `on_key` from the shared blink phase).
        if self.focused && self.caret_visible {
            for cursor in self.all_cursors() {
                let (caret_x, caret_y) = self.index_to_pos(cursor.caret.min(self.text.len()));
                list.quad(
                    Rect::new(left + caret_x, top + caret_y, 2.0, font.line_height()),
                    self.theme.ink,
                );
            }
        }
        if let Some(prev) = prev_clip {
            list.set_clip(prev);
        }
    }
    fn hit(&self, _point: Vec2, _path: &mut Vec<Id>) -> bool {
        // Focus is taken in `on_pointer`, which also suppresses the click.
        false
    }
    fn on_pointer(&mut self, input: &PointerInput, cx: &mut EventCx) -> Handled {
        let rect = self.rect();
        if !rect.contains(input.pos.x, input.pos.y) {
            return Handled::Ignored;
        }
        cx.set_cursor(CursorIcon::Text);
        // The text origin, with the horizontal scroll folded in so a click maps to
        // the same content x `paint` drew (Scroll mode); `scroll_x` is 0 when soft.
        let origin = Vec2::new(
            self.origin.x + self.theme.pad - self.scroll_x,
            self.origin.y + self.theme.field_pad_y,
        );
        if input.pressed {
            cx.request_focus(self.id);
            // A click that *opens* a `focus_keeps_caret` field only focuses it —
            // the caret/selection stay where editing left off (it restores, rather
            // than jumping to the click). No drag-select, so the open gesture can't
            // smear a selection across the expand either.
            if self.focus_keeps_caret && !self.focused {
                self.drag_selects = false;
                self.blink_phase = 0.0;
                return Handled::Consumed;
            }
            let idx = self.pos_to_index(input.pos - origin, self.line_height);
            // Alt-click toggles a cursor at the click; a plain click collapses to one.
            self.drag_selects = !input.alt;
            if input.alt {
                // Adding/removing a caret keeps the shared blink phase, so a new caret joins the
                // others mid-blink (in sync) instead of resetting them all to solid. A held-button
                // drag must not extend a selection here — that's `drag_selects = false` above.
                self.state.toggle_caret(idx);
            } else {
                // A plain click moves the (single) caret — show it solid and restart the blink.
                self.blink_phase = 0.0;
                self.state.place_caret(idx);
            }
            self.scroll_to_caret.set(true);
            return Handled::Consumed;
        }
        if input.left_down && self.drag_selects {
            // Drag extends the primary selection from the press point (plain-click drags only).
            let idx = self.pos_to_index(input.pos - origin, self.line_height);
            self.state.extend_primary(idx);
            self.scroll_to_caret.set(true);
            return Handled::Consumed;
        }
        Handled::Ignored
    }
    fn on_key(
        &mut self,
        focus: Option<Id>,
        keys: &Keys,
        typed: &str,
        clipboard: &mut dyn Clipboard,
        cx: &mut EventCx,
    ) -> bool {
        // First frame after an `autofocus` build: grab focus once (the host honours
        // this non-press request), so an editor that opens in place is ready to type.
        if self.autofocus_pending {
            cx.request_focus(self.id);
            self.autofocus_pending = false;
        }
        let now_focused = Some(self.id) == focus;
        let focus_changed = now_focused != self.focused;
        self.focused = now_focused;
        if focus_changed {
            // Report focus gained/lost (e.g. to expand an inline editor while it is
            // being edited). `Changed(1.0)` = focused, `0.0` = blurred.
            cx.emit(Event::Changed(if now_focused { 1.0 } else { 0.0 }));
        }
        if !self.focused {
            // On blur, return `true` so the parent stack prepends our id and the
            // event above routes back to us — a stack only prepends for a `true`.
            return focus_changed;
        }
        cx.caret_focus = true;
        // Caret blink — a plain per-frame animation: a keystroke resets the phase (the caret sits
        // solid while typing), otherwise it advances by this frame's dt; then schedule the next flip
        // so the loop wakes for it. All cursors of this field share the one phase.
        if keys.events().is_empty() && typed.is_empty() {
            self.blink_phase += cx.dt;
        } else {
            self.blink_phase = 0.0;
        }
        self.caret_visible = ((self.blink_phase / BLINK_SECS) as u64).is_multiple_of(2);
        cx.request_redraw_after(std::time::Duration::from_secs_f32(
            BLINK_SECS - self.blink_phase % BLINK_SECS,
        ));
        let (ctrl, shift, alt) = (keys.ctrl(), keys.shift(), keys.alt());
        let mut presses = Vec::new();
        let mut submit = false;
        for (index, key_event) in keys.events().iter().enumerate() {
            let key = key_event.logical.unwrap_or(key_event.code);
            if self.menu_active
                && matches!(
                    key,
                    KeyCode::ArrowUp | KeyCode::ArrowDown | KeyCode::Tab | KeyCode::Escape
                )
            {
                // Yield navigation keys to a sibling completion menu: consume them
                // (so the caret stays put) without editing. Enter is deliberately
                // NOT consumed — it still fires `on_submit`, so the owner handles
                // it in exactly one place (no double accept / accidental send).
                cx.mark_consumed(index);
                continue;
            }
            let plain_enter = key == KeyCode::Enter && !ctrl && !shift;
            if self.blur_on_enter && plain_enter {
                // Plain Enter commits the inline edit by blurring (Shift+Enter still
                // inserts a newline); on the key-down edge only, but always consumed
                // so it never inserts a newline.
                if key_event.phase == Phase::Down {
                    cx.request_blur();
                }
                cx.mark_consumed(index);
            } else if self.single_line && key == KeyCode::Enter {
                // Single-line never inserts a newline; plain Enter submits if able,
                // on the key-down edge only (a held Enter must not re-submit).
                if self.submits && plain_enter && key_event.phase == Phase::Down {
                    submit = true;
                }
                cx.mark_consumed(index);
            } else if self.single_line && key == KeyCode::Tab {
                // Single-line: Tab cycles focus — leave it unconsumed (no indent).
            } else if key == KeyCode::Escape {
                // Escape first collapses the secondary cursors (consuming it so focus
                // stays); with one left it falls through unconsumed and blurs.
                if self.state.cursors.len() > 1 {
                    self.state.collapse();
                    self.scroll_to_caret.set(true);
                    cx.mark_consumed(index);
                }
            } else if self.submits && plain_enter {
                // Multi-line submit mode: plain Enter submits, Shift+Enter newlines.
                // Submit on the key-down edge only — a held Enter must not submit
                // repeatedly — but always consume it so it never inserts a newline.
                if key_event.phase == Phase::Down {
                    submit = true;
                }
                cx.mark_consumed(index);
            } else if let Some(press) = edit::edit_action(key_event, ctrl, shift, alt) {
                presses.push(press);
                cx.mark_consumed(index);
            }
        }
        if submit {
            cx.emit(Event::Click);
        } else {
            let pasted = clipboard.take_paste();
            // Single-line holds no newlines: flatten typed + pasted to spaces.
            let flattened_typed;
            let typed = if self.single_line && typed.contains('\n') {
                flattened_typed = typed.replace('\n', " ");
                flattened_typed.as_str()
            } else {
                typed
            };
            let pasted = if self.single_line {
                pasted
                    .and_then(|item| item.as_text())
                    .map(|t| ClipboardItem::text(&t.replace('\n', " ")))
            } else {
                pasted
            };
            if !presses.is_empty() || !typed.is_empty() || pasted.is_some() {
                self.scroll_to_caret.set(true);
                let before = self.text.clone();
                edit::apply(
                    &mut self.text,
                    &mut self.state,
                    typed,
                    &presses,
                    clipboard,
                    pasted.as_ref(),
                );
                if self.text != before {
                    cx.emit(Event::Edited(self.text.clone()));
                }
            }
        }
        true
    }
    fn accepts_focus(&self) -> bool {
        true
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn window_hints(&self) -> WindowHints {
        let line_height = if self.line_height > 0.0 {
            self.line_height
        } else {
            18.0
        };
        let h = line_height + 2.0 * self.theme.field_pad_y;
        WindowHints {
            min: Some(Vec2::new(50.0, h)),
            preserve_min: self.fill_height,
            ..Default::default()
        }
    }
    fn caret_rect(&self) -> Option<Rect> {
        if self.focused && self.scroll_to_caret.get() {
            self.scroll_to_caret.set(false);
            let cursor = self.state.cur();
            let (_, caret_y) = self.index_to_pos(cursor.caret.min(self.text.len()));
            let line_height = if self.line_height > 0.0 {
                self.line_height
            } else {
                18.0
            };
            Some(Rect::new(
                0.0,
                self.theme.field_pad_y + caret_y,
                2.0,
                line_height,
            ))
        } else {
            None
        }
    }
}
