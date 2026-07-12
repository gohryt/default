//! Behaviour tests for the standard components, driven through the **public** API
//! only. The core ships no test driver, so a component is exercised exactly as an
//! app drives it: build a [`Shell::reactive`], feed it [`Input`] frames (pointer,
//! typed text, and synthesized [`Keys`]), and observe two public surfaces — the
//! widget's own state (recorded into shared cells the view's callbacks write) and
//! the painted [`DrawList`]. There is no element-tree inspection here; a laid-out
//! height is read as the bottom extent of the painted content (`content_height`).
//!
//! These need a real system font to measure and lay out text. A missing font is a
//! test-environment error, not a successful test run.

use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

use default_2d::{
    Clipboard, ClipboardItem, Input, KeyCode, KeyEvent, Keymap, Keys, Phase, Shell,
    reactive::{Column, Widget, column, label},
    text::Font,
};
#[cfg(feature = "pulldown-cmark")]
use default_2d::{reactive::AnyView, text::FontId};
use default_draw::{Color, DrawList, Vec2};

#[cfg(feature = "jiff")]
use crate::date::{
    DP_DAY_ROW0, DP_FOOTER_ROW, DP_OPEN_ROWS, DP_TIME_ROW, Date, DatePicker, MultiDatePicker,
    date_picker, first_weekday, multi_date_picker,
};
#[cfg(feature = "pulldown-cmark")]
use crate::markdown::{MarkdownStyle, markdown};
use crate::{
    Checkbox, ListBox, Progress, Segmented, Select, Slider, Source, SystemPalette, TextInput,
    Theme, ThemeSpec, Wrap, checkbox, list_box, progress, segmented, select, slider, text_input,
};

const INK: Color = Color::rgb(0.85, 0.86, 0.90);
const WINDOW: Vec2 = Vec2::new(400.0, 600.0);

static TEST_DB: std::sync::LazyLock<fontdb::Database> = std::sync::LazyLock::new(|| {
    let mut db = fontdb::Database::new();
    db.load_system_fonts();
    db
});

fn font() -> Font {
    Font::system(&TEST_DB, 16.0, 1.0).expect("the test environment provides a system font")
}

/// A clipboard that does not participate — for the tests that never copy/paste.
struct NoClip;
impl Clipboard for NoClip {
    fn set(&mut self, _item: ClipboardItem) {}
}

/// A clipboard recording the last `set` and replaying it for a requested paste.
/// Synchronous: a `request_paste` is answered by the next `take_paste`.
#[derive(Default)]
struct RecordClip {
    content: String,
    requested: bool,
}
impl Clipboard for RecordClip {
    fn set(&mut self, item: ClipboardItem) {
        self.content = item.as_text().unwrap_or_default();
    }
    fn request_paste(&mut self, _mimes: &[&str]) {
        self.requested = true;
    }
    fn take_paste(&mut self) -> Option<ClipboardItem> {
        std::mem::take(&mut self.requested).then(|| ClipboardItem::text(&self.content))
    }
}

/// Drive one frame with no clipboard; returns the painted list (cloned so the test
/// keeps an owned snapshot across later frames).
fn frame(shell: &mut Shell, font: &Font, input: &Input) -> DrawList {
    let mut screenshot = false;
    shell.frame(font, WINDOW, input, &mut NoClip, &mut screenshot);
    shell.painted().clone()
}

/// Drive one frame against `clip`.
fn frame_clip(shell: &mut Shell, font: &Font, input: &Input, clip: &mut dyn Clipboard) -> DrawList {
    let mut screenshot = false;
    shell.frame(font, WINDOW, input, clip, &mut screenshot);
    shell.painted().clone()
}

/// The bottom extent of the painted content — a public-API proxy for the laid-out
/// height. The components paint a full-size background, so the largest painted
/// vertex `y` tracks the placed height (content starts at `y = 0`).
fn content_height(list: &DrawList) -> f32 {
    list.vertices.iter().map(|v| v.pos[1]).fold(0.0, f32::max)
}

/// A left-button press at `(x, y)`.
fn click(x: f32, y: f32) -> Input {
    Input {
        pointer: Vec2::new(x, y),
        click: true,
        left_down: true,
        ..Default::default()
    }
}

/// A left-button press at `(x, y)` with Alt held — adds a text cursor.
fn alt_click(x: f32, y: f32) -> Input {
    Input {
        pointer: Vec2::new(x, y),
        click: true,
        left_down: true,
        keys: Keys::synthesize(&[KeyCode::AltLeft], Vec::new()),
        ..Default::default()
    }
}

/// A frame of typed text (no key edges).
fn typed(text: &str) -> Input {
    Input {
        typed: text.to_string(),
        ..Default::default()
    }
}

/// A frame of key presses: `held` modifiers down, each of `pressed` a Down edge
/// (logical == physical). Built through the public [`Keys::synthesize`].
fn key_frame(held: &[KeyCode], pressed: &[KeyCode]) -> Input {
    let events = pressed
        .iter()
        .map(|&code| KeyEvent {
            code,
            logical: Some(code),
            phase: Phase::Down,
        })
        .collect();
    Input {
        keys: Keys::synthesize(held, events),
        ..Default::default()
    }
}

#[test]
fn theme_source_resolution_cascades() {
    let explicit = Color::rgb(1.0, 0.0, 0.0);
    let system = Color::rgb(0.0, 1.0, 0.0);
    let default = Color::rgb(0.0, 0.0, 1.0);
    // Explicit wins over everything.
    assert_eq!(
        Source::Explicit(explicit).resolve(Some(system), default),
        explicit
    );
    // System takes the platform value when present, else the default.
    assert_eq!(Source::System.resolve(Some(system), default), system);
    assert_eq!(Source::<Color>::System.resolve(None, default), default);
    // Default ignores the system value.
    assert_eq!(
        Source::<Color>::Default.resolve(Some(system), default),
        default
    );
}

#[test]
fn theme_spec_default_with_empty_palette_equals_flat_default() {
    // The all-`System` default spec with no platform info → every token defaults.
    let resolved = ThemeSpec::default().resolve(&SystemPalette::default());
    assert_eq!(resolved, Theme::default());
}

#[test]
fn system_palette_from_os_appearance_carries_the_accent() {
    use default_2d::{Appearance, ColorScheme};
    // No accent reported → no system overrides (every token defaults).
    assert_eq!(
        SystemPalette::from_appearance(&Appearance::default()),
        SystemPalette::default()
    );
    // An OS accent flows into the accent token; a Dark scheme keeps the (dark)
    // defaults, so the neutral tokens stay unset.
    let palette = SystemPalette::from_appearance(&Appearance {
        color_scheme: ColorScheme::Dark,
        accent: Some([0.9, 0.2, 0.5]),
    });
    assert_eq!(palette.accent, Some(Color::rgb(0.9, 0.2, 0.5)));
    assert_eq!(palette.ink, None, "Dark keeps the default (dark) grays");
    // End-to-end: a default (all-System) spec then follows the OS accent.
    let theme = ThemeSpec::default().resolve(&palette);
    assert_eq!(theme.accent, Color::rgb(0.9, 0.2, 0.5));
}

#[test]
fn theme_follows_the_system_color_scheme() {
    use default_2d::{Appearance, ColorScheme};
    let resolve = |scheme, accent| {
        ThemeSpec::default().resolve(&SystemPalette::from_appearance(&Appearance {
            color_scheme: scheme,
            accent,
        }))
    };
    // Light scheme → the built-in light palette's neutral tokens.
    let light = resolve(ColorScheme::Light, None);
    assert_eq!(
        light.background,
        Theme::light().background,
        "light background"
    );
    assert_eq!(light.ink, Theme::light().ink, "dark ink on light");
    // Dark / no preference → the (dark) defaults.
    let dark = resolve(ColorScheme::Dark, None);
    assert_eq!(
        dark.background,
        Theme::default().background,
        "dark background"
    );
    // Light scheme with an OS accent: light grays, but the OS accent wins.
    let branded = resolve(ColorScheme::Light, Some([0.9, 0.1, 0.4]));
    assert_eq!(branded.background, Theme::light().background, "still light");
    assert_eq!(
        branded.accent,
        Color::rgb(0.9, 0.1, 0.4),
        "OS accent over light's"
    );
}

#[test]
fn theme_spec_follows_system_accent_unless_overridden() {
    let os_accent = Color::rgb(0.1, 0.7, 0.3);
    let palette = SystemPalette {
        accent: Some(os_accent),
        ..Default::default()
    };
    // A `System` accent follows the OS; an unprovided colour (ink) falls to default.
    let followed = ThemeSpec::default().resolve(&palette);
    assert_eq!(followed.accent, os_accent, "accent followed the OS palette");
    assert_eq!(
        followed.ink,
        Theme::default().ink,
        "ink had no system value → default"
    );

    // An explicit accent wins over the OS one.
    let brand = Color::rgb(0.9, 0.2, 0.5);
    let branded = ThemeSpec {
        accent: Source::Explicit(brand),
        ..Default::default()
    }
    .resolve(&palette);
    assert_eq!(
        branded.accent, brand,
        "explicit accent overrides the system"
    );
}

#[test]
fn slider_drags_and_captures_outside_its_row() {
    let font = font();
    // The slider is the top child of a column; pressing captures, so a drag that
    // leaves the slider's row still routes to it (through the column) until release.
    struct Volume {
        level: Rc<Cell<f32>>,
    }
    impl Widget for Volume {
        type View = Column<(Slider<Volume>, default_2d::reactive::Label)>;
        fn view(&self) -> Self::View {
            column((
                slider(
                    Theme::default(),
                    self.level.get(),
                    0.0,
                    100.0,
                    |v: &mut Volume, n| v.level.set(n),
                ),
                label(format!("{:.0}", self.level.get()), INK),
            ))
        }
    }
    let level = Rc::new(Cell::new(0.0));
    let mut shell = Shell::reactive(Volume {
        level: level.clone(),
    });
    // First frame builds the lazy reactive host (font in hand) and lays out; the
    // slider fills the 400-wide row at y≈0.
    frame(&mut shell, &font, &Input::default());

    // Press at mid-track (x=200/400) → ~50.
    frame(&mut shell, &font, &click(200.0, 5.0));
    assert!(
        (level.get() - 50.0).abs() < 3.0,
        "press jumped to mid: {}",
        level.get()
    );

    // Drag right to x=300 while held, with the pointer far BELOW the slider row
    // (y=500): capture keeps routing the drag to the slider → ~75.
    frame(
        &mut shell,
        &font,
        &Input {
            pointer: Vec2::new(300.0, 500.0),
            left_down: true,
            ..Default::default()
        },
    );
    assert!(
        (level.get() - 75.0).abs() < 3.0,
        "a drag below the row still tracked (capture): {}",
        level.get()
    );

    // Release, then a later move changes nothing (capture cleared).
    frame(
        &mut shell,
        &font,
        &Input {
            pointer: Vec2::new(300.0, 500.0),
            left_down: false,
            ..Default::default()
        },
    );
    frame(
        &mut shell,
        &font,
        &Input {
            pointer: Vec2::new(40.0, 5.0),
            left_down: false,
            ..Default::default()
        },
    );
    assert!(
        (level.get() - 75.0).abs() < 3.0,
        "no tracking after release: {}",
        level.get()
    );
}

#[test]
fn slider_keyboard_steps_and_snaps() {
    let font = font();
    // A `step(10)` slider: a press snaps to the grid and focuses; the arrow keys
    // then nudge by one step, and Home jumps to the minimum — all from the keyboard.
    struct Vol {
        level: Rc<Cell<f32>>,
    }
    impl Widget for Vol {
        type View = Slider<Vol>;
        fn view(&self) -> Self::View {
            slider(
                Theme::default(),
                self.level.get(),
                0.0,
                100.0,
                |v: &mut Vol, n| v.level.set(n),
            )
            .step(10.0)
        }
    }
    let level = Rc::new(Cell::new(0.0));
    let mut shell = Shell::reactive(Vol {
        level: level.clone(),
    });
    frame(&mut shell, &font, &Input::default());

    // Press at mid-track (x=200/400) → snaps to 50 and takes focus.
    frame(&mut shell, &font, &click(200.0, 5.0));
    assert!(
        (level.get() - 50.0).abs() < 0.01,
        "press snapped to the step grid: {}",
        level.get()
    );

    // Right arrow → +1 step = 60.
    frame(&mut shell, &font, &key_frame(&[], &[KeyCode::ArrowRight]));
    assert!(
        (level.get() - 60.0).abs() < 0.01,
        "arrow stepped up one step: {}",
        level.get()
    );

    // Home → minimum.
    frame(&mut shell, &font, &key_frame(&[], &[KeyCode::Home]));
    assert!(
        level.get().abs() < 0.01,
        "Home went to min: {}",
        level.get()
    );
}

#[test]
fn checkbox_toggles_on_click() {
    let font = font();
    struct Toggle {
        on: Rc<Cell<bool>>,
    }
    impl Widget for Toggle {
        type View = Checkbox<Toggle>;
        fn view(&self) -> Self::View {
            checkbox(
                Theme::default(),
                "enabled",
                self.on.get(),
                |t: &mut Toggle| t.on.set(!t.on.get()),
            )
        }
    }
    let on = Rc::new(Cell::new(false));
    let mut shell = Shell::reactive(Toggle { on: on.clone() });
    frame(&mut shell, &font, &Input::default());

    // A press on the box (top-left) toggles it; the whole row is the hit target.
    frame(&mut shell, &font, &click(5.0, 6.0));
    assert!(on.get(), "the click toggled it on");
    frame(&mut shell, &font, &click(5.0, 6.0));
    assert!(!on.get(), "the click toggled it back off");
}

#[test]
fn select_opens_expands_picks_and_closes() {
    let font = font();
    struct Quality {
        level: Rc<Cell<usize>>,
    }
    impl Widget for Quality {
        type View = Select<Quality>;
        fn view(&self) -> Self::View {
            select(
                Theme::default(),
                ["low", "medium", "high"],
                self.level.get(),
                |q: &mut Quality, i| q.level.set(i),
            )
        }
    }
    let level = Rc::new(Cell::new(0));
    let mut shell = Shell::reactive(Quality {
        level: level.clone(),
    });
    // Closed: one header row. Its painted bottom is one row tall.
    let row = content_height(&frame(&mut shell, &font, &Input::default()));

    // Press the header → opens (takes focus), expanding to header + 3 options.
    let opened = content_height(&frame(&mut shell, &font, &click(20.0, row * 0.5)));
    assert!(
        opened > row * 2.0,
        "opening expanded the drop-down inline ({opened} vs row {row})"
    );

    // Press the third option's row (index 2, centered at y = 3.5 rows) → pick it,
    // which closes the drop-down back to one row.
    let closed = content_height(&frame(&mut shell, &font, &click(20.0, row * 3.5)));
    assert_eq!(level.get(), 2, "picked the third option");
    assert!(
        (closed - row).abs() < row * 0.5,
        "closed after picking ({closed} vs row {row})"
    );
}

#[test]
fn segmented_picks_segment_under_press() {
    let font = font();
    struct Pick {
        sel: Rc<Cell<usize>>,
    }
    impl Widget for Pick {
        type View = Segmented<Pick>;
        fn view(&self) -> Self::View {
            segmented(
                Theme::default(),
                ["one", "two", "three"],
                self.sel.get(),
                |p: &mut Pick, i| p.sel.set(i),
            )
        }
    }
    let sel = Rc::new(Cell::new(0));
    let mut shell = Shell::reactive(Pick { sel: sel.clone() });
    // Lay the control out at the window origin (one row of three segments).
    frame(&mut shell, &font, &Input::default());

    // Each segment is `measure(label) + 2*pad` wide; press inside the second one.
    let theme = Theme::default();
    let w0 = font.measure("one") + 2.0 * theme.pad;
    let w1 = font.measure("two") + 2.0 * theme.pad;
    frame(&mut shell, &font, &click(w0 + w1 * 0.5, 5.0));
    assert_eq!(sel.get(), 1, "pressing the second segment selects index 1");

    // Press back inside the first segment.
    frame(&mut shell, &font, &click(w0 * 0.5, 5.0));
    assert_eq!(sel.get(), 0, "pressing the first segment selects index 0");
}

#[test]
fn list_box_picks_row_under_press() {
    let font = font();
    struct Pick {
        sel: Rc<Cell<Option<usize>>>,
    }
    impl Widget for Pick {
        type View = ListBox<Pick>;
        fn view(&self) -> Self::View {
            list_box(
                Theme::default(),
                ["alpha", "beta", "gamma"],
                self.sel.get(),
                |p: &mut Pick, i| p.sel.set(Some(i)),
            )
        }
    }
    let sel = Rc::new(Cell::new(None));
    let mut shell = Shell::reactive(Pick { sel: sel.clone() });
    // Lay out: three stacked rows. Their total height / 3 is the row pitch.
    let total = content_height(&frame(&mut shell, &font, &Input::default()));
    let row_pitch = total / 3.0;

    // Press inside the second row (index 1).
    frame(&mut shell, &font, &click(20.0, row_pitch * 1.5));
    assert_eq!(
        sel.get(),
        Some(1),
        "pressing the second row selects index 1"
    );
}

#[test]
fn progress_fills_half_the_track_at_one_half() {
    let font = font();
    struct Bar;
    impl Widget for Bar {
        type View = Progress;
        fn view(&self) -> Self::View {
            progress(Theme::default(), 0.5)
        }
    }
    let mut shell = Shell::reactive(Bar);
    let painted = frame(&mut shell, &font, &Input::default());
    // One bar-height row. The control deliberately follows the selected system
    // font's line height, so compare against that metric instead of assuming a
    // particular platform font.
    let h = content_height(&painted);
    let expected_h = font.line_height() * 0.8;
    assert!(
        h > 0.0 && (h - expected_h).abs() < 0.01,
        "progress lays out at the font-relative bar height ({h}, expected {expected_h})"
    );
    // The accent fill spans half the track at fraction 0.5 — the proof the value
    // drives the fill, not just that something painted. The track (control_bg)
    // paints first and full-width, so its colour tags the non-fill vertices.
    let track = &painted.vertices[..4];
    let track_w = track[1].pos[0] - track[0].pos[0];
    let fill_color = painted
        .vertices
        .iter()
        .map(|v| v.color)
        .find(|&c| c != track[0].color)
        .expect("a 0.5 fraction paints a fill quad");
    let xs = painted
        .vertices
        .iter()
        .filter(|v| v.color == fill_color)
        .map(|v| v.pos[0]);
    let (lo, hi) = xs.fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), x| {
        (lo.min(x), hi.max(x))
    });
    let fill_w = hi - lo;
    assert!(
        (fill_w - 0.5 * track_w).abs() < 1.0,
        "the fill spans half the track ({fill_w} of {track_w})"
    );
}

#[test]
fn field_fires_on_submit_on_enter() {
    let font = font();
    struct Form {
        submitted: Rc<Cell<u32>>,
    }
    impl Widget for Form {
        type View = TextInput<Form>;
        fn view(&self) -> Self::View {
            let counter = self.submitted.clone();
            text_input(Theme::default(), "ready", |_f: &mut Form, _v| {})
                .on_submit(move |_f: &mut Form| counter.set(counter.get() + 1))
        }
    }
    let submitted = Rc::new(Cell::new(0));
    let mut shell = Shell::reactive(Form {
        submitted: submitted.clone(),
    });
    frame(&mut shell, &font, &Input::default()); // lay out
    frame(&mut shell, &font, &click(10.0, 5.0)); // focus the field
    frame(&mut shell, &font, &key_frame(&[], &[KeyCode::Enter]));
    assert_eq!(submitted.get(), 1, "plain Enter fired on_submit once");
}

#[cfg(feature = "jiff")]
#[test]
fn date_picker_opens_and_picks_a_day() {
    let font = font();
    struct Cal {
        date: Rc<Cell<Date>>,
    }
    impl Widget for Cal {
        type View = DatePicker<Cal>;
        fn view(&self) -> Self::View {
            date_picker(Theme::default(), self.date.get(), |c: &mut Cal, d| {
                c.date.set(d)
            })
        }
    }
    let date = Rc::new(Cell::new(Date::new(2024, 3, 1, 9, 0, 0)));
    let mut shell = Shell::reactive(Cal { date: date.clone() });
    // Closed: a single header row tall.
    let rh = content_height(&frame(&mut shell, &font, &Input::default()));
    // Press the header → opens (calendar + time expand inline).
    let opened = content_height(&frame(&mut shell, &font, &click(20.0, rh * 0.5)));
    assert!(
        opened > rh * 5.0,
        "the picker expanded ({opened} vs row {rh})"
    );

    // Press day 15: weeks start Monday (default), so day 1 sits at this column.
    let day1_col = ((first_weekday(2024, 3) + 6) % 7) as usize;
    let cell = day1_col + (15 - 1);
    let (col, week) = (cell % 7, cell / 7);
    let cw = WINDOW.x / 7.0;
    let x = col as f32 * cw + cw / 2.0;
    let y = (DP_DAY_ROW0 + week) as f32 * rh + rh / 2.0;
    frame(&mut shell, &font, &click(x, y));
    assert_eq!(date.get().day, 15, "clicking day 15 selected it");
    assert_eq!(date.get().month, 3, "still in March");
    assert_eq!(date.get().hour, 9, "the hour is unchanged");
}

#[cfg(feature = "jiff")]
#[test]
fn date_picker_picks_an_adjacent_month_day() {
    let font = font();
    struct Cal {
        date: Rc<Cell<Date>>,
    }
    impl Widget for Cal {
        type View = DatePicker<Cal>;
        fn view(&self) -> Self::View {
            date_picker(Theme::default(), self.date.get(), |c: &mut Cal, d| {
                c.date.set(d)
            })
        }
    }
    // March 2024 with Monday-start weeks: the very first grid cell is a leading day
    // from February, so clicking it selects (and navigates to) the previous month.
    let date = Rc::new(Cell::new(Date::new(2024, 3, 1, 0, 0, 0)));
    let mut shell = Shell::reactive(Cal { date: date.clone() });
    let rh = content_height(&frame(&mut shell, &font, &Input::default()));
    frame(&mut shell, &font, &click(20.0, rh * 0.5)); // open
    let cw = WINDOW.x / 7.0;
    // Top-left cell (Monday of the first row).
    frame(
        &mut shell,
        &font,
        &click(cw / 2.0, (DP_DAY_ROW0 as f32 + 0.5) * rh),
    );
    assert_eq!(
        date.get().month,
        2,
        "a leading cell selected the previous month"
    );
}

#[cfg(feature = "jiff")]
#[test]
fn multi_date_picker_toggles_the_clicked_day() {
    let font = font();
    struct Cal {
        dates: Rc<RefCell<Vec<Date>>>,
    }
    impl Widget for Cal {
        type View = MultiDatePicker<Cal>;
        fn view(&self) -> Self::View {
            multi_date_picker(
                Theme::default(),
                self.dates.borrow().clone(),
                |c: &mut Cal, d| {
                    let mut v = c.dates.borrow_mut();
                    match v
                        .iter()
                        .position(|x| (x.year, x.month, x.day) == (d.year, d.month, d.day))
                    {
                        Some(i) => {
                            v.remove(i);
                        }
                        None => v.push(d),
                    }
                },
            )
        }
    }
    // Anchored on the first point (March 2024).
    let dates = Rc::new(RefCell::new(vec![Date::new(2024, 3, 10, 0, 0, 0)]));
    let mut shell = Shell::reactive(Cal {
        dates: dates.clone(),
    });
    let rh = content_height(&frame(&mut shell, &font, &Input::default()));
    frame(&mut shell, &font, &click(20.0, rh * 0.5)); // open
    let cw = WINDOW.x / 7.0;
    let day1_col = ((first_weekday(2024, 3) + 6) % 7) as usize;
    let cell15 = day1_col + (15 - 1);
    let (x, y) = (
        (cell15 % 7) as f32 * cw + cw / 2.0,
        (DP_DAY_ROW0 + cell15 / 7) as f32 * rh + rh / 2.0,
    );
    // Day 15 is unselected → adds it.
    frame(&mut shell, &font, &click(x, y));
    assert_eq!(dates.borrow().len(), 2, "day 15 was added");
    assert!(
        dates.borrow().iter().any(|d| d.day == 15),
        "set now holds day 15"
    );
    // Clicking it again → removes it.
    frame(&mut shell, &font, &click(x, y));
    assert_eq!(dates.borrow().len(), 1, "day 15 toggled back off");
    assert!(
        !dates.borrow().iter().any(|d| d.day == 15),
        "day 15 is gone"
    );
}

#[cfg(feature = "jiff")]
#[test]
fn date_picker_ignores_a_disallowed_day() {
    let font = font();
    struct Cal {
        date: Rc<Cell<Date>>,
    }
    impl Widget for Cal {
        type View = DatePicker<Cal>;
        fn view(&self) -> Self::View {
            // Only the second half of March 2024 is pickable.
            date_picker(Theme::default(), self.date.get(), |c: &mut Cal, d| {
                c.date.set(d)
            })
            .allowed([(
                Date::new(2024, 3, 16, 0, 0, 0),
                Date::new(2024, 3, 31, 0, 0, 0),
            )])
        }
    }
    let date = Rc::new(Cell::new(Date::new(2024, 3, 20, 0, 0, 0)));
    let mut shell = Shell::reactive(Cal { date: date.clone() });
    let rh = content_height(&frame(&mut shell, &font, &Input::default()));
    frame(&mut shell, &font, &click(20.0, rh * 0.5)); // open
    let cw = WINDOW.x / 7.0;
    let day1_col = ((first_weekday(2024, 3) + 6) % 7) as usize;
    let click_day = |shell: &mut _, n: usize| {
        let cell = day1_col + (n - 1);
        let (x, y) = (
            (cell % 7) as f32 * cw + cw / 2.0,
            (DP_DAY_ROW0 + cell / 7) as f32 * rh + rh / 2.0,
        );
        frame(shell, &font, &click(x, y));
    };
    // Day 5 is outside the allowed interval → ignored.
    click_day(&mut shell, 5);
    assert_eq!(date.get().day, 20, "a disallowed day is ignored");
    // Day 22 is allowed → selected.
    click_day(&mut shell, 22);
    assert_eq!(date.get().day, 22, "an allowed day is picked");
}

#[cfg(feature = "jiff")]
#[test]
fn date_picker_drills_through_the_month_grid() {
    let font = font();
    struct Cal {
        date: Rc<Cell<Date>>,
    }
    impl Widget for Cal {
        type View = DatePicker<Cal>;
        fn view(&self) -> Self::View {
            date_picker(Theme::default(), self.date.get(), |c: &mut Cal, d| {
                c.date.set(d)
            })
        }
    }
    let date = Rc::new(Cell::new(Date::new(2024, 3, 10, 0, 0, 0)));
    let mut shell = Shell::reactive(Cal { date: date.clone() });
    let rh = content_height(&frame(&mut shell, &font, &Input::default()));
    frame(&mut shell, &font, &click(20.0, rh * 0.5)); // open (Days)
    // Title reads "YYYY Mon"; click the month half (right of centre) → the month grid.
    frame(&mut shell, &font, &click(WINDOW.x * 0.6, 1.5 * rh));
    // Pick July (month 7 → grid index 6: column 0, grid row 2). Cells are 3×4,
    // filling the body rows 2..DP_OPEN_ROWS.
    let cw = WINDOW.x / 3.0;
    let ch = (DP_OPEN_ROWS as f32 - 2.0) * rh / 4.0;
    let (col, gr) = (6 % 3, 6 / 3);
    frame(
        &mut shell,
        &font,
        &click(
            col as f32 * cw + cw / 2.0,
            2.0 * rh + gr as f32 * ch + ch / 2.0,
        ),
    );
    // Back in the day grid, now on July — pick day 15.
    let day1_col = ((first_weekday(2024, 7) + 6) % 7) as usize;
    let cell = day1_col + (15 - 1);
    frame(
        &mut shell,
        &font,
        &click(
            (cell % 7) as f32 * (WINDOW.x / 7.0) + WINDOW.x / 14.0,
            (DP_DAY_ROW0 + cell / 7) as f32 * rh + rh / 2.0,
        ),
    );
    assert_eq!(date.get().month, 7, "drilled into July via the month grid");
    assert_eq!(date.get().day, 15, "then picked day 15");
}

#[cfg(feature = "jiff")]
#[test]
fn date_picker_time_steppers_and_now() {
    let font = font();
    struct Cal {
        date: Rc<Cell<Date>>,
    }
    impl Widget for Cal {
        type View = DatePicker<Cal>;
        fn view(&self) -> Self::View {
            date_picker(Theme::default(), self.date.get(), |c: &mut Cal, d| {
                c.date.set(d)
            })
        }
    }
    let date = Rc::new(Cell::new(Date::new(2024, 3, 10, 12, 0, 0)));
    let mut shell = Shell::reactive(Cal { date: date.clone() });
    let rh = content_height(&frame(&mut shell, &font, &Input::default()));
    frame(&mut shell, &font, &click(20.0, rh * 0.5)); // open
    let seg_w = WINDOW.x / 3.0;
    let ty = (DP_TIME_ROW as f32 + 0.5) * rh;
    // `+` on the minutes segment (index 1, right third): 00 → 01.
    frame(&mut shell, &font, &click(seg_w + seg_w * 0.9, ty));
    assert_eq!(date.get().minute, 1, "the minute stepper incremented");
    // `-` on the hours segment (index 0, left third): 12 → 11.
    frame(&mut shell, &font, &click(seg_w * 0.1, ty));
    assert_eq!(date.get().hour, 11, "the hour stepper decremented");
    // The "now" footer jumps to the current date.
    let today = Date::now();
    frame(
        &mut shell,
        &font,
        &click(WINDOW.x / 2.0, (DP_FOOTER_ROW as f32 + 0.5) * rh),
    );
    assert_eq!(date.get().year, today.year, "now jumped to this year");
    assert_eq!(date.get().month, today.month, "now jumped to this month");
}

#[cfg(feature = "jiff")]
#[test]
fn date_picker_year_title_drills_to_the_year_grid() {
    let font = font();
    struct Cal {
        date: Rc<Cell<Date>>,
    }
    impl Widget for Cal {
        type View = DatePicker<Cal>;
        fn view(&self) -> Self::View {
            date_picker(Theme::default(), self.date.get(), |c: &mut Cal, d| {
                c.date.set(d)
            })
        }
    }
    let date = Rc::new(Cell::new(Date::new(2024, 3, 10, 0, 0, 0)));
    let mut shell = Shell::reactive(Cal { date: date.clone() });
    let rh = content_height(&frame(&mut shell, &font, &Input::default()));
    frame(&mut shell, &font, &click(20.0, rh * 0.5)); // open (Days)
    let cw = WINDOW.x / 3.0;
    let ch = (DP_FOOTER_ROW as f32 - 2.0) * rh / 4.0;
    let grid_center = |index: usize| {
        let (col, gr) = (index % 3, index / 3);
        (
            col as f32 * cw + cw / 2.0,
            2.0 * rh + gr as f32 * ch + ch / 2.0,
        )
    };
    // Title reads "YYYY Mon"; click the year half (left of centre) → the year grid.
    frame(&mut shell, &font, &click(WINDOW.x * 0.4, 1.5 * rh));
    // The grid shows 2019..2030 (decade ± 1); 2026 is index 7.
    let (yx, yy) = grid_center(2026 - 2019);
    frame(&mut shell, &font, &click(yx, yy)); // → Months of 2026
    // Pick January (index 0) → Days of Jan 2026.
    let (mx, my) = grid_center(0);
    frame(&mut shell, &font, &click(mx, my));
    // Pick day 15.
    let day1_col = ((first_weekday(2026, 1) + 6) % 7) as usize;
    let cell = day1_col + (15 - 1);
    frame(
        &mut shell,
        &font,
        &click(
            (cell % 7) as f32 * (WINDOW.x / 7.0) + WINDOW.x / 14.0,
            (DP_DAY_ROW0 + cell / 7) as f32 * rh + rh / 2.0,
        ),
    );
    assert_eq!(
        date.get().year,
        2026,
        "year title drilled into the 2026 grid cell"
    );
    assert_eq!(date.get().month, 1, "then January");
    assert_eq!(date.get().day, 15, "then day 15");
}

#[cfg(feature = "pulldown-cmark")]
#[test]
fn markdown_parses_and_paints_blocks() {
    let font = font();
    struct Doc;
    impl Widget for Doc {
        type View = Column<Vec<Box<dyn AnyView<Doc>>>>;
        fn view(&self) -> Self::View {
            markdown(
                "# Title\n\nHello **bold** world and `code`.\n\n- one\n- two\n",
                MarkdownStyle::plain(FontId::DEFAULT, INK),
            )
        }
    }
    let mut shell = Shell::reactive(Doc);
    let list = frame(&mut shell, &font, &Input::default());
    assert!(
        !list.vertices.is_empty(),
        "markdown paints its text into the draw list"
    );
    // Heading + paragraph + two list items → several lines of stacked blocks.
    assert!(
        content_height(&list) > 3.0 * font.line_height(),
        "multiple blocks stack vertically"
    );
}

#[test]
fn text_area_scroll_mode_does_not_soft_wrap() {
    let font = font();
    struct Doc {
        wrap: Wrap,
    }
    impl Widget for Doc {
        type View = TextInput<Doc>;
        fn view(&self) -> Self::View {
            text_input(
                Theme::default(),
                "a very long single line of text that would soft-wrap several times in a narrow box",
                |_: &mut Doc, _| {},
            )
            .rows(1)
            .wrap(self.wrap)
        }
    }
    let soft = content_height(&frame(
        &mut Shell::reactive(Doc { wrap: Wrap::Soft }),
        &font,
        &Input::default(),
    ));
    let scroll = content_height(&frame(
        &mut Shell::reactive(Doc { wrap: Wrap::Scroll }),
        &font,
        &Input::default(),
    ));
    assert!(
        soft > scroll,
        "soft-wrap grows tall ({soft}); scroll keeps one line ({scroll})"
    );
    assert!(
        scroll < 2.0 * font.line_height(),
        "scroll mode stays a single line ({scroll})"
    );
}

#[test]
fn ctrl_d_multi_cursor_edits_every_occurrence() {
    let font = font();
    struct Doc {
        text: Rc<RefCell<String>>,
    }
    impl Widget for Doc {
        type View = TextInput<Doc>;
        fn view(&self) -> Self::View {
            text_input(
                Theme::default(),
                self.text.borrow().clone(),
                |d: &mut Doc, t| *d.text.borrow_mut() = t,
            )
            .rows(2)
        }
    }
    let text = Rc::new(RefCell::new("foo foo".to_string()));
    let mut shell = Shell::reactive(Doc { text: text.clone() });
    frame(&mut shell, &font, &Input::default());
    frame(&mut shell, &font, &click(8.0, 8.0)); // focus, caret in the first "foo"
    // Ctrl+D selects "foo", a second Ctrl+D adds a cursor on the next "foo".
    frame(
        &mut shell,
        &font,
        &key_frame(&[KeyCode::ControlLeft], &[KeyCode::D]),
    );
    frame(
        &mut shell,
        &font,
        &key_frame(&[KeyCode::ControlLeft], &[KeyCode::D]),
    );
    // Typing now replaces both selections at once.
    frame(&mut shell, &font, &typed("X"));
    assert_eq!(
        *text.borrow(),
        "X X",
        "both occurrences were edited together"
    );
}

#[test]
fn alt_click_adds_a_cursor() {
    let font = font();
    struct Doc {
        text: Rc<RefCell<String>>,
    }
    impl Widget for Doc {
        type View = TextInput<Doc>;
        fn view(&self) -> Self::View {
            text_input(
                Theme::default(),
                self.text.borrow().clone(),
                |d: &mut Doc, t| *d.text.borrow_mut() = t,
            )
            .rows(2)
        }
    }
    let text = Rc::new(RefCell::new("ab".to_string()));
    let mut shell = Shell::reactive(Doc { text: text.clone() });
    frame(&mut shell, &font, &Input::default());
    frame(&mut shell, &font, &click(1.0, 8.0)); // focus, caret at the start
    frame(&mut shell, &font, &alt_click(200.0, 8.0)); // add a caret at the end
    frame(&mut shell, &font, &typed("X")); // both carets insert
    assert_eq!(
        text.borrow().matches('X').count(),
        2,
        "two cursors each inserted: {:?}",
        text.borrow()
    );
}

#[test]
fn alt_click_toggles_a_cursor() {
    let font = font();
    struct Doc {
        text: Rc<RefCell<String>>,
    }
    impl Widget for Doc {
        type View = TextInput<Doc>;
        fn view(&self) -> Self::View {
            text_input(
                Theme::default(),
                self.text.borrow().clone(),
                |d: &mut Doc, t| *d.text.borrow_mut() = t,
            )
            .rows(2)
        }
    }
    let text = Rc::new(RefCell::new("ab".to_string()));
    let mut shell = Shell::reactive(Doc { text: text.clone() });
    frame(&mut shell, &font, &Input::default());
    frame(&mut shell, &font, &click(1.0, 8.0)); // caret at the start
    frame(&mut shell, &font, &alt_click(200.0, 8.0)); // add a caret at the end
    frame(&mut shell, &font, &alt_click(200.0, 8.0)); // alt-click it again → remove
    frame(&mut shell, &font, &typed("X")); // only the one remaining caret inserts
    assert_eq!(
        text.borrow().matches('X').count(),
        1,
        "the second alt-click removed the cursor: {:?}",
        text.borrow()
    );
}

#[test]
fn escape_clears_cursors_then_blurs() {
    let font = font();
    struct Doc {
        text: Rc<RefCell<String>>,
    }
    impl Widget for Doc {
        type View = TextInput<Doc>;
        fn view(&self) -> Self::View {
            text_input(
                Theme::default(),
                self.text.borrow().clone(),
                |d: &mut Doc, t| *d.text.borrow_mut() = t,
            )
            .rows(2)
        }
    }
    let text = Rc::new(RefCell::new("foo foo".to_string()));
    let mut shell = Shell::reactive(Doc { text: text.clone() });
    frame(&mut shell, &font, &Input::default());
    frame(&mut shell, &font, &click(8.0, 8.0)); // focus, caret in the first "foo"
    frame(
        &mut shell,
        &font,
        &key_frame(&[KeyCode::ControlLeft], &[KeyCode::D]),
    );
    frame(
        &mut shell,
        &font,
        &key_frame(&[KeyCode::ControlLeft], &[KeyCode::D]),
    );
    // First Escape clears the extra cursors but keeps focus.
    frame(&mut shell, &font, &key_frame(&[], &[KeyCode::Escape]));
    frame(&mut shell, &font, &typed("Z"));
    assert_eq!(*text.borrow(), "Z foo", "one cursor edited; focus was kept");
    // Second Escape (no extras left) blurs, so further typing does nothing.
    frame(&mut shell, &font, &key_frame(&[], &[KeyCode::Escape]));
    frame(&mut shell, &font, &typed("Q"));
    assert_eq!(
        *text.borrow(),
        "Z foo",
        "the second Escape blurred the field"
    );
}

#[test]
fn multiline_text_input_indents_on_tab() {
    let font = font();
    struct Doc {
        text: Rc<RefCell<String>>,
    }
    impl Widget for Doc {
        type View = TextInput<Doc>;
        fn view(&self) -> Self::View {
            text_input(
                Theme::default(),
                self.text.borrow().clone(),
                |d: &mut Doc, t| *d.text.borrow_mut() = t,
            )
            .rows(3)
        }
    }
    let text = Rc::new(RefCell::new("x".to_string()));
    let mut shell = Shell::reactive(Doc { text: text.clone() });
    frame(&mut shell, &font, &Input::default());
    frame(&mut shell, &font, &click(10.0, 10.0)); // focus
    frame(&mut shell, &font, &key_frame(&[], &[KeyCode::Tab])); // Tab indents (consumed)
    assert_eq!(
        text.borrow().len(),
        5,
        "a multi-line input captured Tab and inserted an indent: {:?}",
        text.borrow()
    );
}

#[test]
fn field_focuses_types_and_backspaces() {
    let font = font();
    struct Form {
        name: Rc<RefCell<String>>,
    }
    impl Widget for Form {
        type View = TextInput<Form>;
        fn view(&self) -> Self::View {
            text_input(
                Theme::default(),
                self.name.borrow().clone(),
                |f: &mut Form, text| *f.name.borrow_mut() = text,
            )
        }
    }
    let name = Rc::new(RefCell::new(String::new()));
    let mut shell = Shell::reactive(Form { name: name.clone() });
    frame(&mut shell, &font, &Input::default());

    // Press inside the field → focus (caret to the end).
    frame(&mut shell, &font, &click(20.0, 10.0));
    // Typed text inserts at the caret.
    frame(&mut shell, &font, &typed("hi"));
    assert_eq!(
        *name.borrow(),
        "hi",
        "typed text routed to the field's state"
    );
    // Backspace deletes the char before the caret.
    frame(&mut shell, &font, &key_frame(&[], &[KeyCode::Backspace]));
    assert_eq!(*name.borrow(), "h", "backspace edited through the field");
}

#[test]
fn autofocus_takes_focus_without_a_click() {
    let font = font();
    struct Form {
        name: Rc<RefCell<String>>,
    }
    impl Widget for Form {
        type View = TextInput<Form>;
        fn view(&self) -> Self::View {
            text_input(
                Theme::default(),
                self.name.borrow().clone(),
                |f: &mut Form, text| *f.name.borrow_mut() = text,
            )
            .autofocus()
        }
    }
    let name = Rc::new(RefCell::new(String::new()));
    let mut shell = Shell::reactive(Form { name: name.clone() });
    // First frame builds the field and it auto-focuses — no click anywhere.
    frame(&mut shell, &font, &Input::default());
    // Typed text lands in the field even though it was never clicked.
    frame(&mut shell, &font, &typed("hi"));
    assert_eq!(
        *name.borrow(),
        "hi",
        "autofocus routed typed text without a click"
    );
}

#[test]
fn tab_cycles_field_focus_and_escape_blurs() {
    let font = font();
    struct TwoFields {
        a: Rc<RefCell<String>>,
        b: Rc<RefCell<String>>,
    }
    impl Widget for TwoFields {
        type View = Column<(TextInput<TwoFields>, TextInput<TwoFields>)>;
        fn view(&self) -> Self::View {
            column((
                text_input(
                    Theme::default(),
                    self.a.borrow().clone(),
                    |f: &mut TwoFields, t| *f.a.borrow_mut() = t,
                ),
                text_input(
                    Theme::default(),
                    self.b.borrow().clone(),
                    |f: &mut TwoFields, t| *f.b.borrow_mut() = t,
                ),
            ))
        }
    }
    let a = Rc::new(RefCell::new(String::new()));
    let b = Rc::new(RefCell::new(String::new()));
    let mut shell = Shell::reactive(TwoFields {
        a: a.clone(),
        b: b.clone(),
    });
    frame(&mut shell, &font, &Input::default());

    // Click the first field (top row), type into it.
    frame(&mut shell, &font, &click(20.0, 5.0));
    frame(&mut shell, &font, &typed("x"));
    assert_eq!(*a.borrow(), "x");
    assert_eq!(*b.borrow(), "", "only the focused field received the text");

    // Tab → focus the second field; typing now targets it.
    frame(&mut shell, &font, &key_frame(&[], &[KeyCode::Tab]));
    frame(&mut shell, &font, &typed("y"));
    assert_eq!(*a.borrow(), "x", "the first field is untouched after Tab");
    assert_eq!(*b.borrow(), "y", "Tab moved focus to the second field");

    // Escape blurs; subsequent typing reaches no field.
    frame(&mut shell, &font, &key_frame(&[], &[KeyCode::Escape]));
    frame(&mut shell, &font, &typed("z"));
    assert_eq!(*b.borrow(), "y", "Escape blurred → typing is ignored");
}

#[test]
fn field_copies_and_pastes_through_the_clipboard() {
    let font = font();
    struct Form {
        name: Rc<RefCell<String>>,
    }
    impl Widget for Form {
        type View = TextInput<Form>;
        fn view(&self) -> Self::View {
            text_input(
                Theme::default(),
                self.name.borrow().clone(),
                |f: &mut Form, text| *f.name.borrow_mut() = text,
            )
        }
    }
    let name = Rc::new(RefCell::new("hi".to_string()));
    let mut shell = Shell::reactive(Form { name: name.clone() });
    let mut clip = RecordClip::default();
    frame_clip(&mut shell, &font, &Input::default(), &mut clip);

    // Focus the field (caret to the end).
    frame_clip(&mut shell, &font, &click(20.0, 10.0), &mut clip);
    // Select all, copy → the clipboard holds the field's text.
    frame_clip(
        &mut shell,
        &font,
        &key_frame(&[KeyCode::ControlLeft], &[KeyCode::A, KeyCode::C]),
        &mut clip,
    );
    assert_eq!(
        clip.content, "hi",
        "copy wrote the selection to the clipboard"
    );

    // Collapse the selection to the end (plain ArrowRight)…
    frame_clip(
        &mut shell,
        &font,
        &key_frame(&[], &[KeyCode::ArrowRight]),
        &mut clip,
    );
    // …then paste at the caret (Ctrl+V).
    frame_clip(
        &mut shell,
        &font,
        &key_frame(&[KeyCode::ControlLeft], &[KeyCode::V]),
        &mut clip,
    );
    assert_eq!(
        *name.borrow(),
        "hihi",
        "paste inserted the clipboard text at the caret"
    );
}

#[test]
fn text_area_inserts_newlines_and_grows() {
    let font = font();
    struct Note {
        text: Rc<RefCell<String>>,
    }
    impl Widget for Note {
        type View = TextInput<Note>;
        fn view(&self) -> Self::View {
            text_input(
                Theme::default(),
                self.text.borrow().clone(),
                |w: &mut Note, t| *w.text.borrow_mut() = t,
            )
            .rows(3)
        }
    }
    let text = Rc::new(RefCell::new(String::new()));
    let mut shell = Shell::reactive(Note { text: text.clone() });

    // It reserves at least `rows` (3) lines of height up front (it paints a
    // full-size background, so the painted height tracks the laid-out height).
    let list = frame(&mut shell, &font, &Input::default());
    assert!(
        content_height(&list) >= 3.0 * font.line_height() - 1.0,
        "an empty text area is still `rows` tall"
    );

    // Focus, type a line, press Enter (a newline — not a submit), type more.
    frame(&mut shell, &font, &click(20.0, 10.0));
    frame(&mut shell, &font, &typed("ab"));
    frame(&mut shell, &font, &key_frame(&[], &[KeyCode::Enter]));
    frame(&mut shell, &font, &typed("cd"));
    assert_eq!(
        *text.borrow(),
        "ab\ncd",
        "Enter inserts a newline; typing routes across lines"
    );
}

#[test]
fn text_area_submit_sends_on_enter_and_shift_enter_newlines() {
    let font = font();
    struct Composer {
        text: Rc<RefCell<String>>,
        sent: Rc<Cell<usize>>,
    }
    impl Widget for Composer {
        type View = TextInput<Composer>;
        fn view(&self) -> Self::View {
            let sent = self.sent.clone();
            text_input(
                Theme::default(),
                self.text.borrow().clone(),
                |c: &mut Composer, t| *c.text.borrow_mut() = t,
            )
            .rows(1)
            .placeholder("Message…")
            .on_submit(move |_: &mut Composer| sent.set(sent.get() + 1))
        }
    }
    let text = Rc::new(RefCell::new(String::new()));
    let sent = Rc::new(Cell::new(0));
    let mut shell = Shell::reactive(Composer {
        text: text.clone(),
        sent: sent.clone(),
    });
    frame(&mut shell, &font, &click(20.0, 10.0));
    frame(&mut shell, &font, &typed("hi"));
    frame(&mut shell, &font, &key_frame(&[], &[KeyCode::Enter]));
    assert_eq!(sent.get(), 1, "plain Enter submits");
    assert_eq!(*text.borrow(), "hi", "Enter did not insert a newline");
    frame(
        &mut shell,
        &font,
        &key_frame(&[KeyCode::ShiftLeft], &[KeyCode::Enter]),
    );
    assert_eq!(sent.get(), 1, "Shift+Enter does not submit");
    assert_eq!(*text.borrow(), "hi\n", "Shift+Enter inserts a newline");
}

#[test]
fn text_area_soft_wraps_to_width() {
    let font = font();
    struct LongInput;
    impl Widget for LongInput {
        type View = TextInput<LongInput>;
        fn view(&self) -> Self::View {
            text_input(
                Theme::default(),
                "the quick brown fox jumps over the lazy dog again and again and again",
                |_: &mut LongInput, _| {},
            )
            .rows(1)
        }
    }
    let measure = |window: Vec2| -> f32 {
        let mut shell = Shell::reactive(LongInput);
        let mut screenshot = false;
        shell.frame(
            &font,
            window,
            &Input::default(),
            &mut NoClip,
            &mut screenshot,
        );
        content_height(shell.painted())
    };
    let wide = measure(Vec2::new(2000.0, 600.0));
    let narrow = measure(Vec2::new(90.0, 600.0));
    assert!(
        narrow > wide,
        "a narrow width soft-wraps the paragraph onto more lines ({narrow} vs {wide})"
    );
}

#[test]
fn an_open_dropdown_is_modal_and_shadows_the_keymap() {
    let font = font();
    // An open drop-down is modal: while focused it captures the keyboard, so the
    // keymap is shadowed — even a Ctrl shortcut (which otherwise stays live while a
    // widget is focused) does not fire until it closes. Closed, the same Ctrl+S fires.
    struct DropdownApp {
        choice: Rc<Cell<usize>>,
        saves: Rc<Cell<u32>>,
    }
    impl Widget for DropdownApp {
        type View = Select<DropdownApp>;
        fn view(&self) -> Self::View {
            select(
                Theme::default(),
                ["a", "b"],
                self.choice.get(),
                |app: &mut DropdownApp, i| app.choice.set(i),
            )
        }
        fn command(&mut self, command: &str) {
            if command == "file.save" {
                self.saves.set(self.saves.get() + 1);
            }
        }
    }

    let saves = Rc::new(Cell::new(0));
    let mut keymap = Keymap::new();
    keymap.bind("ctrl+s", "file.save").unwrap();
    let mut shell = Shell::reactive(DropdownApp {
        choice: Rc::new(Cell::new(0)),
        saves: saves.clone(),
    });
    shell.set_keymap(keymap);

    let ctrl_s = || key_frame(&[KeyCode::ControlLeft], &[KeyCode::S]);

    // Closed: Ctrl+S fires the binding (Ctrl stays live even while focused).
    frame(&mut shell, &font, &ctrl_s());
    assert_eq!(saves.get(), 1, "closed: Ctrl+S fires");

    // Press the header to open (focus) the drop-down.
    frame(&mut shell, &font, &click(8.0, 6.0));

    // Open: the modal capture shadows the keymap — Ctrl+S does not fire.
    frame(&mut shell, &font, &ctrl_s());
    assert_eq!(
        saves.get(),
        1,
        "open drop-down is modal: it shadows the keymap, even a Ctrl shortcut"
    );

    // Escape closes it; Ctrl+S fires again.
    frame(&mut shell, &font, &key_frame(&[], &[KeyCode::Escape]));
    frame(&mut shell, &font, &ctrl_s());
    assert_eq!(saves.get(), 2, "closed again: Ctrl+S fires");
}
