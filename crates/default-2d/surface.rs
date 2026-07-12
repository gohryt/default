//! [`ReactiveSurface`]: the `default-host` [`Surface`] impl for a reactive
//! [`Shell`]. Bundles the shell with its baked [`Font`] and the [`FontManager`]
//! registry — the font bake/sync the neutral `WindowDriver<S>` used to own lives
//! here now, so the driver drives the UI without naming `Shell`/`Font`/`FontManager`.

use std::{sync::Arc, time::Duration};

use anyhow::Result;
use default_draw::{DrawList, Vec2};
use default_host::{
    Clipboard, CursorIcon, FileDialogRequest, FontAtlas, Input, Surface, WindowAction, WindowConfig,
};

use crate::{
    host::{DefaultFontManager, FontManager},
    shell::Shell,
    text::Font,
};

/// Wraps each `(Shell, WindowConfig)` spec into a windowing [`Surface`] the backend drives —
/// bundling the shell with the run's font provider (the default when the app gave none). The
/// per-platform GPU glue (`default-{wayland,windows}-gpu`) calls this, so neither backend names
/// `Shell`/`FontManager`.
pub fn surfaces(
    windows: Vec<(Shell, WindowConfig)>,
    fonts: Option<Arc<dyn FontManager>>,
) -> Vec<(Box<dyn Surface>, WindowConfig)> {
    let fonts = fonts.unwrap_or_else(|| Arc::new(DefaultFontManager::default()));
    windows
        .into_iter()
        .map(|(shell, config)| {
            (
                Box::new(ReactiveSurface::new(shell, fonts.clone())) as Box<dyn Surface>,
                config,
            )
        })
        .collect()
}

/// A reactive [`Shell`] as a windowing [`Surface`]: owns the shell, its baked font
/// at the current scale, and the shared font registry.
pub struct ReactiveSurface {
    shell: Shell,
    fonts: Arc<dyn FontManager>,
    font: Option<Font>,
    /// The [`FontManager`] revision the baked `font` reflects; a runtime
    /// add/remove bumps it, prompting a re-sync in [`sync_fonts`](Surface::sync_fonts).
    synced_font_revision: u64,
}

impl ReactiveSurface {
    /// Wraps `shell` with the run's `fonts` provider. The font is baked on
    /// [`resume`](Surface::resume), once the window's scale is known.
    pub fn new(shell: Shell, fonts: Arc<dyn FontManager>) -> Self {
        Self {
            shell,
            fonts,
            font: None,
            synced_font_revision: 0,
        }
    }

    /// Swaps the font provider — `pub(crate)` only so a driver test can substitute
    /// a broken source mid-lifecycle (to pin the "keep the previous bake on a
    /// re-bake failure" contract).
    #[cfg(test)]
    pub(crate) fn set_fonts(&mut self, fonts: Arc<dyn FontManager>) {
        self.fonts = fonts;
    }
}

impl Surface for ReactiveSurface {
    fn resume(&mut self, scale: f32) -> Result<()> {
        self.font = Some(self.fonts.load(scale)?);
        self.synced_font_revision = self.fonts.revision();
        Ok(())
    }

    fn rescale(&mut self, scale: f32) -> Result<()> {
        // Best-effort: on a bake failure keep the previous font (wrong-resolution
        // text beats losing the window) — the driver still resizes the swapchain.
        match self.fonts.load(scale) {
            Ok(font) => {
                self.synced_font_revision = self.fonts.revision();
                self.font = Some(font);
            }
            Err(error) => tracing::error!(
                ?error,
                "failed to re-bake the UI font at the new scale; keeping the previous bake"
            ),
        }
        Ok(())
    }

    fn sync_fonts(&mut self, scale: f32) -> Result<()> {
        if self.fonts.revision() != self.synced_font_revision {
            self.synced_font_revision = self.fonts.revision();
            if let Some(font) = self.font.as_mut() {
                self.fonts.sync(font, scale)?;
            }
        }
        Ok(())
    }

    fn atlas(&self) -> &dyn FontAtlas {
        self.font.as_ref().expect("font built on resume")
    }

    fn frame(
        &mut self,
        window: Vec2,
        input: &Input,
        clipboard: &mut dyn Clipboard,
        screenshot: &mut bool,
    ) -> bool {
        // Disjoint field borrows: the font (shared) and the shell (mut).
        let font = self.font.as_ref().expect("font built on resume");
        self.shell
            .frame(font, window, input, clipboard, screenshot)
            .is_some()
    }

    fn painted(&self) -> &DrawList {
        self.shell.painted()
    }

    fn redraw_after(&self) -> Option<Duration> {
        self.shell.redraw_after()
    }

    fn cursor(&self) -> CursorIcon {
        self.shell.cursor()
    }

    fn is_focused(&self) -> bool {
        self.shell.is_focused()
    }

    fn wants_redraw(&self) -> bool {
        // Also a pending font-registry re-sync wants a frame (the driver folded
        // this in before the split).
        self.shell.wants_redraw() || self.fonts.revision() != self.synced_font_revision
    }

    fn window_action(&self) -> Option<WindowAction> {
        self.shell.window_action()
    }

    fn fullscreen_request(&self) -> Option<bool> {
        self.shell.fullscreen_request()
    }

    fn pointer_lock_request(&self) -> Option<bool> {
        self.shell.pointer_lock_request()
    }

    fn min_size(&self) -> Vec2 {
        self.shell.min_size()
    }

    fn initial_size(&self) -> Vec2 {
        self.shell.initial_size()
    }

    fn take_file_dialog_request(&mut self) -> Option<FileDialogRequest> {
        self.shell.take_file_dialog_request()
    }
}
