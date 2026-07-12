//! Per-window window configuration for a backend's `run`/`run_multi`.

/// Per-window configuration: title, app id, render mode and decorations. The UI
/// font is *not* here — it is a run-level resource injected per run, so this
/// stays a portable per-window descriptor.
///
/// Built fluently — [`WindowConfig::new`] for the title, then the chained setters
/// ([`decorations`](Self::decorations), [`fullscreen`](Self::fullscreen),
/// [`continuous`](Self::continuous), …). The fields are private so the builder
/// is the single way to set them; backends read them through the
/// `is_*`/[`title`](Self::title) getters.
pub struct WindowConfig {
    /// Window title.
    title: String,
    /// The application id advertised to the window system (the Wayland
    /// `app_id`). Compositors match it against the launching `.desktop` file
    /// (icon, taskbar grouping, launch feedback), so it should be that file's
    /// basename. `None` falls back to a backend default.
    app_id: Option<String>,
    /// Whether the system draws window decorations (title bar + border). When
    /// `false`, the client area is the whole window — a borderless window the app
    /// owns entirely (e.g. for custom chrome). Default `true`.
    decorations: bool,
    /// Whether the window opens fullscreen. Default `false`; toggled at runtime
    /// with `UpdateCx::set_fullscreen`.
    fullscreen: bool,
    /// Render every frame, never idling — the opt-in for an FPS-unlocked game or
    /// profiling. Animation/deferred work do *not* need it: a widget drives those
    /// on demand via
    /// `request_redraw` /
    /// `request_redraw_after`, so
    /// the loop paces itself and sleeps when idle. Default `false`.
    continuous: bool,
}

impl WindowConfig {
    /// A config with the given title and sensible defaults.
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            app_id: None,
            decorations: true,
            fullscreen: false,
            continuous: false,
        }
    }

    /// The window title.
    pub fn title(&self) -> &str {
        &self.title
    }

    /// The application id advertised to the window system, when set.
    pub fn application_id(&self) -> Option<&str> {
        self.app_id.as_deref()
    }

    /// Whether the system draws window decorations (`false` = borderless).
    pub fn is_decorated(&self) -> bool {
        self.decorations
    }

    /// Whether the window opens fullscreen.
    pub fn is_fullscreen(&self) -> bool {
        self.fullscreen
    }

    /// Whether the window renders every frame instead of on demand.
    pub fn is_continuous(&self) -> bool {
        self.continuous
    }

    /// Sets whether the system draws decorations. `decorations(false)` makes a
    /// borderless window (no title bar or frame).
    pub fn decorations(mut self, decorations: bool) -> Self {
        self.decorations = decorations;
        self
    }

    /// Opens the window fullscreen.
    pub fn fullscreen(mut self, fullscreen: bool) -> Self {
        self.fullscreen = fullscreen;
        self
    }

    /// Renders every frame, never idling — the explicit opt-in for an
    /// FPS-unlocked game or profiling. For animation or deferred work, prefer
    /// the on-demand
    /// `UpdateCx::request_redraw` /
    /// `request_redraw_after`,
    /// which let the loop sleep when idle.
    pub fn continuous(mut self, continuous: bool) -> Self {
        self.continuous = continuous;
        self
    }

    /// Sets the application id advertised to the window system (the Wayland
    /// `app_id`). Use the basename of the app's `.desktop` file so the
    /// compositor can match the window to it (icon, grouping, launch
    /// feedback).
    pub fn app_id(mut self, app_id: impl Into<String>) -> Self {
        self.app_id = Some(app_id.into());
        self
    }
}
