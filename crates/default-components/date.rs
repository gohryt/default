//! Date+time picker — a [`Date`] value type and an inline calendar/clock
//! [`date_picker`], gated behind the `jiff` cargo feature. Calendar arithmetic and
//! the current (local) time come from [`jiff`]; the framework drops this module
//! entirely when the feature is off.

use std::any::Any;

use default_2d::{
    Clipboard, Keys,
    reactive::{
        Callback, Cx, Element, Event, EventCx, Handled, Id, PointerInput, View, WindowHints,
    },
    text::Font,
};
use default_draw::{DrawList, Rect, Vec2};

use crate::Theme;

/// A calendar date with a time, the value of a [`date_picker`]. Displays as
/// `YYYY-MM-DD HH:MM:SS`; [`FromStr`](std::str::FromStr) parses that back. The field
/// order makes the derived ordering chronological.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Date {
    pub year: i32,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub minute: u32,
    pub second: u32,
}

impl Date {
    /// A date clamped to valid ranges (month 1–12, day within the month, hh/mm/ss).
    pub fn new(year: i32, month: u32, day: u32, hour: u32, minute: u32, second: u32) -> Self {
        let month = month.clamp(1, 12);
        let day = day.clamp(1, days_in_month(year, month));
        Self {
            year,
            month,
            day,
            hour: hour.min(23),
            minute: minute.min(59),
            second: second.min(59),
        }
    }

    /// The current date and time in the system's local time zone (via `jiff`).
    pub fn now() -> Self {
        let dt = jiff::Zoned::now().datetime();
        Self::new(
            dt.year() as i32,
            dt.month() as u32,
            dt.day() as u32,
            dt.hour() as u32,
            dt.minute() as u32,
            dt.second() as u32,
        )
    }
}

impl std::fmt::Display for Date {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
            self.year, self.month, self.day, self.hour, self.minute, self.second
        )
    }
}

impl std::str::FromStr for Date {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        let (date, time) = trimmed.split_once(' ').unwrap_or((trimmed, "0:0:0"));
        let mut parts = date.split('-');
        let mut part = || parts.next().map(str::trim);
        let year: i32 = part().ok_or(())?.parse().map_err(|_| ())?;
        let month: u32 = part().ok_or(())?.parse().map_err(|_| ())?;
        let day: u32 = part().ok_or(())?.parse().map_err(|_| ())?;
        let mut t = time.split(':').map(|p| p.trim().parse().unwrap_or(0));
        Ok(Date::new(
            year,
            month,
            day,
            t.next().unwrap_or(0),
            t.next().unwrap_or(0),
            t.next().unwrap_or(0),
        ))
    }
}

/// The picker's user-facing text — weekday/month names, the "now" shortcut, and
/// the multi-picker's count word — so a non-English app can localise the calendar.
/// Default is English; pass your own via [`DatePicker::labels`] / [`MultiDatePicker::labels`].
#[derive(Clone, Copy, Debug)]
pub struct DateLabels {
    /// Column headers, Sunday-first (the picker indexes by `week_start`).
    pub weekdays: [&'static str; 7],
    /// Month names — the header title and the month drill-up grid — January-first.
    pub months: [&'static str; 12],
    /// The footer's "jump to the current date + time" shortcut.
    pub now: &'static str,
    /// The multi-picker's count word, shown as `"{n} {selected}"`.
    pub selected: &'static str,
}

impl Default for DateLabels {
    fn default() -> Self {
        Self {
            weekdays: ["Su", "Mo", "Tu", "We", "Th", "Fr", "Sa"],
            months: [
                "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
            ],
            now: "now",
            selected: "selected",
        }
    }
}

/// Days in `(year, month)`, via `jiff`'s calendar (handles leap years).
fn days_in_month(year: i32, month: u32) -> u32 {
    jiff::civil::Date::new(year as i16, month as i8, 1).map_or(30, |d| d.days_in_month() as u32)
}

/// Weekday of the 1st of `(year, month)` — 0 = Sunday … 6 = Saturday, via `jiff`.
pub(crate) fn first_weekday(year: i32, month: u32) -> u32 {
    jiff::civil::Date::new(year as i16, month as i8, 1)
        .map_or(0, |d| d.weekday().to_sunday_zero_offset() as u32)
}

fn prev_month(year: i32, month: u32) -> (i32, u32) {
    if month == 1 {
        (year - 1, 12)
    } else {
        (year, month - 1)
    }
}
fn next_month(year: i32, month: u32) -> (i32, u32) {
    if month == 12 {
        (year + 1, 1)
    } else {
        (year, month + 1)
    }
}

// Open-popup row layout (in row units below the header).
const DP_NAV_ROW: usize = 1;
const DP_WEEKDAY_ROW: usize = 2;
pub(crate) const DP_DAY_ROW0: usize = 3;
const DP_DAY_ROWS: usize = 6;
pub(crate) const DP_TIME_ROW: usize = DP_DAY_ROW0 + DP_DAY_ROWS; // 9
/// "Now" shortcut row, shown at every zoom level.
pub(crate) const DP_FOOTER_ROW: usize = DP_TIME_ROW + 1; // 10
pub(crate) const DP_OPEN_ROWS: usize = DP_FOOTER_ROW + 1; // 11
/// Default first day of the week — Monday (0 = Sunday … 6 = Saturday).
const DP_DEFAULT_WEEK_START: u32 = 1;
/// Minimum width so the seven day columns + the time stay legible.
const DP_MIN_WIDTH: f32 = 224.0;
/// Month/year drill-up grid: 12 cells as 3 columns × 4 rows, filling the body
/// (rows 2..[`DP_OPEN_ROWS`]) below the header + nav.
const DP_GRID_COLS: usize = 3;
const DP_GRID_ROWS: usize = 4;

/// Which calendar level the open picker shows. Clicking the title zooms out
/// (`Days → Months → Years`); clicking a cell zooms back in.
#[derive(Clone, Copy, PartialEq)]
enum Zoom {
    Days,
    Months,
    Years,
}

/// Retained element shared by [`DatePicker`] (single) and [`MultiDatePicker`]
/// (a set of points). `value` is the *working* date-time — shown in the header,
/// edited by the time row, anchoring the viewed month, and the time stamped onto a
/// newly picked day. `selected` are the days drawn filled (one entry for the single
/// picker); `allowed`, if non-empty, are the only date intervals that can be picked.
/// `view_year`/`view_month` are the navigated month; `week_start` the leftmost column.
pub struct DatePickerElement {
    id: Id,
    value: Date,
    selected: Vec<Date>,
    allowed: Vec<(Date, Date)>,
    multi: bool,
    today: Date,
    view_year: i32,
    view_month: u32,
    week_start: u32,
    zoom: Zoom,
    focused: bool,
    labels: DateLabels,
    row_height: f32,
    origin: Vec2,
    size: Vec2,
    theme: Theme,
}

impl DatePickerElement {
    fn rect(&self) -> Rect {
        Rect::at(self.origin, self.size)
    }
    /// Baseline for text in popup `row` (0 = header).
    fn baseline(&self, font: &Font, row: usize) -> f32 {
        self.origin.y + row as f32 * self.row_height + self.theme.field_pad_y + font.ascent()
    }
    /// Is `(year, month, day)` one of the selected points (date part only)?
    fn is_selected(&self, ymd: (i32, u32, u32)) -> bool {
        self.selected
            .iter()
            .any(|d| (d.year, d.month, d.day) == ymd)
    }
    /// Is `(year, month, day)` pickable? With no `allowed` intervals, every day is;
    /// otherwise it must fall within one (inclusive, date part only).
    fn is_allowed(&self, ymd: (i32, u32, u32)) -> bool {
        self.allowed.is_empty()
            || self.allowed.iter().any(|(from, to)| {
                (from.year, from.month, from.day) <= ymd && ymd <= (to.year, to.month, to.day)
            })
    }
    /// First year shown in the [`Zoom::Years`] grid — the decade containing
    /// `view_year`, with one leading year (so cell 0 is `decade − 1`, cells 1..=10 the
    /// decade, cell 11 the year after).
    fn year_grid_base(&self) -> i32 {
        self.view_year.div_euclid(10) * 10 - 1
    }
    /// Rect of drill-up grid cell `index` (0..12) — 3 columns × 4 rows filling the
    /// body below the header + nav.
    fn grid_cell(&self, index: usize) -> Rect {
        let cw = self.size.x / DP_GRID_COLS as f32;
        let ch = (DP_FOOTER_ROW as f32 - 2.0) * self.row_height / DP_GRID_ROWS as f32;
        let (col, gr) = (index % DP_GRID_COLS, index / DP_GRID_COLS);
        Rect::new(
            self.origin.x + col as f32 * cw,
            self.origin.y + 2.0 * self.row_height + gr as f32 * ch,
            cw,
            ch,
        )
    }
    /// Drill-up grid cell index (0..12) under `local` (relative to the element origin).
    fn grid_index_at(&self, local: Vec2) -> usize {
        let cw = self.size.x / DP_GRID_COLS as f32;
        let ch = (DP_FOOTER_ROW as f32 - 2.0) * self.row_height / DP_GRID_ROWS as f32;
        let col = ((local.x / cw) as usize).min(DP_GRID_COLS - 1);
        let gr = (((local.y - 2.0 * self.row_height).max(0.0) / ch) as usize).min(DP_GRID_ROWS - 1);
        gr * DP_GRID_COLS + col
    }
    /// The viewed month's grid invariants: the column the 1st lands in, and the
    /// month's day count. Computed once per grid (each does a `jiff` calendar
    /// construction), not per cell — see [`cell_ymd`](Self::cell_ymd).
    fn month_grid_params(&self) -> (i32, i32) {
        let day1_col =
            ((first_weekday(self.view_year, self.view_month) + 7 - self.week_start) % 7) as i32;
        let dim = days_in_month(self.view_year, self.view_month) as i32;
        (day1_col, dim)
    }
    /// The `(year, month, day)` shown in day-grid cell `index` (0-based, row-major),
    /// given the grid's `day1_col`/`dim` (from [`month_grid_params`](Self::month_grid_params)),
    /// spilling into the previous/next month for the leading/trailing cells — so the
    /// whole 6×7 grid is filled, like a wall calendar.
    fn cell_ymd(&self, index: usize, day1_col: i32, dim: i32) -> (i32, u32, u32) {
        let offset = index as i32 - day1_col;
        if offset < 0 {
            let (y, m) = prev_month(self.view_year, self.view_month);
            (y, m, (days_in_month(y, m) as i32 + offset + 1) as u32)
        } else if offset >= dim {
            let (y, m) = next_month(self.view_year, self.view_month);
            (y, m, (offset - dim + 1) as u32)
        } else {
            (self.view_year, self.view_month, (offset + 1) as u32)
        }
    }
}

impl Element for DatePickerElement {
    fn id(&self) -> Id {
        self.id
    }
    fn size(&self) -> Vec2 {
        self.size
    }
    fn layout(&mut self, font: &Font, available: Vec2) -> Vec2 {
        self.row_height = font.line_height() + 2.0 * self.theme.field_pad_y;
        let rows = if self.focused { DP_OPEN_ROWS } else { 1 };
        self.size = Vec2::new(available.x, self.row_height * rows as f32);
        self.size
    }
    fn place(&mut self, origin: Vec2) {
        self.origin = origin;
    }
    fn paint(&self, font: &Font, list: &mut DrawList) {
        let rh = self.row_height;
        let (pad, ink, muted, accent) = (
            self.theme.pad,
            self.theme.ink,
            self.theme.muted,
            self.theme.accent,
        );
        // Header — the working value, or a count when several points are selected.
        list.quad(
            Rect::new(self.origin.x, self.origin.y, self.size.x, rh),
            self.theme.control_bg,
        );
        let header = if self.multi {
            format!("{} {}", self.selected.len(), self.labels.selected)
        } else {
            self.value.to_string()
        };
        font.draw_text(
            list,
            &header,
            self.origin.x + pad,
            self.baseline(font, 0),
            ink,
        );
        font.draw_text(
            list,
            "v",
            self.origin.x + self.size.x - pad * 1.5,
            self.baseline(font, 0),
            ink,
        );
        if !self.focused {
            return;
        }
        // Popup background under the header — a solid elevated surface.
        list.quad(
            Rect::new(
                self.origin.x,
                self.origin.y + rh,
                self.size.x,
                self.size.y - rh,
            ),
            self.theme.surface,
        );
        let centered =
            |list: &mut DrawList, s: &str, cell_x: f32, cell_w: f32, base: f32, color| {
                let w = font.measure(s);
                font.draw_text(list, s, cell_x + (cell_w - w) / 2.0, base, color);
            };
        // Nav row: `< [title] >`. The title (zoom out) and what `<`/`>` step depend on
        // the zoom level.
        font.draw_text(
            list,
            "<",
            self.origin.x + pad,
            self.baseline(font, DP_NAV_ROW),
            ink,
        );
        let title = match self.zoom {
            Zoom::Days => format!(
                "{} {}",
                self.view_year,
                self.labels.months[(self.view_month.clamp(1, 12) - 1) as usize]
            ),
            Zoom::Months => self.view_year.to_string(),
            Zoom::Years => {
                let base = self.year_grid_base();
                format!("{} – {}", base + 1, base + 10)
            }
        };
        centered(
            list,
            &title,
            self.origin.x,
            self.size.x,
            self.baseline(font, DP_NAV_ROW),
            ink,
        );
        font.draw_text(
            list,
            ">",
            self.origin.x + self.size.x - pad - font.measure(">"),
            self.baseline(font, DP_NAV_ROW),
            ink,
        );

        match self.zoom {
            Zoom::Days => {
                // Weekday header (starting at `week_start`) + the day grid.
                let cw = self.size.x / 7.0;
                for i in 0..7u32 {
                    let wd = self.labels.weekdays[((self.week_start + i) % 7) as usize];
                    centered(
                        list,
                        wd,
                        self.origin.x + i as f32 * cw,
                        cw,
                        self.baseline(font, DP_WEEKDAY_ROW),
                        muted,
                    );
                }
                let today_ymd = (self.today.year, self.today.month, self.today.day);
                let (day1_col, dim) = self.month_grid_params();
                for index in 0..DP_DAY_ROWS * 7 {
                    let ymd @ (cy, cm, cd) = self.cell_ymd(index, day1_col, dim);
                    let (col, week) = (index % 7, index / 7);
                    let x = self.origin.x + col as f32 * cw;
                    let y = self.origin.y + (DP_DAY_ROW0 + week) as f32 * rh;
                    let allowed = self.is_allowed(ymd);
                    // Selected day → filled; today → a thin outline (distinct).
                    if self.is_selected(ymd) {
                        list.quad(Rect::new(x, y, cw, rh), accent);
                    }
                    if ymd == today_ymd {
                        let t = 1.5;
                        list.quad(Rect::new(x, y, cw, t), accent);
                        list.quad(Rect::new(x, y + rh - t, cw, t), accent);
                        list.quad(Rect::new(x, y, t, rh), accent);
                        list.quad(Rect::new(x + cw - t, y, t, rh), accent);
                    }
                    // Disabled dimmed; viewed month `ink`, spill-over neighbours `muted`.
                    let in_month = cy == self.view_year && cm == self.view_month;
                    let color = if !allowed {
                        // Disabled: a dimmer `muted` (follows the theme, so it reads on
                        // a light surface too — not a frozen white tint).
                        self.theme.muted.with_alpha(0.45)
                    } else if in_month {
                        ink
                    } else {
                        muted
                    };
                    centered(
                        list,
                        &cd.to_string(),
                        x,
                        cw,
                        self.baseline(font, DP_DAY_ROW0 + week),
                        color,
                    );
                }
                // Time row — three `- NN +` steppers (click the `-`/`+`, or scroll).
                let seg_w = self.size.x / 3.0;
                let base = self.baseline(font, DP_TIME_ROW);
                let parts = [self.value.hour, self.value.minute, self.value.second];
                for (i, v) in parts.iter().enumerate() {
                    let sx = self.origin.x + i as f32 * seg_w;
                    font.draw_text(list, "-", sx + pad, base, muted);
                    font.draw_text(list, "+", sx + seg_w - pad - font.measure("+"), base, muted);
                    centered(list, &format!("{v:02}"), sx, seg_w, base, ink);
                }
            }
            Zoom::Months => {
                for (index, name) in self.labels.months.iter().enumerate() {
                    let cell = self.grid_cell(index);
                    let base = cell.y + (cell.size.y - font.line_height()) * 0.5 + font.ascent();
                    if index as u32 + 1 == self.view_month {
                        list.quad(cell, accent);
                    }
                    centered(list, name, cell.x, cell.size.x, base, ink);
                }
            }
            Zoom::Years => {
                let base = self.year_grid_base();
                for index in 0..12 {
                    let year = base + index as i32;
                    let cell = self.grid_cell(index);
                    let baseline =
                        cell.y + (cell.size.y - font.line_height()) * 0.5 + font.ascent();
                    if year == self.view_year {
                        list.quad(cell, accent);
                    }
                    // The leading/trailing year (outside the decade) reads `muted`.
                    let color = if (1..=10).contains(&index) {
                        ink
                    } else {
                        muted
                    };
                    centered(
                        list,
                        &year.to_string(),
                        cell.x,
                        cell.size.x,
                        baseline,
                        color,
                    );
                }
            }
        }
        // Footer — a "now" shortcut (jump to the current date + time), at every zoom.
        centered(
            list,
            self.labels.now,
            self.origin.x,
            self.size.x,
            self.baseline(font, DP_FOOTER_ROW),
            accent,
        );
    }
    fn hit(&self, _point: Vec2, _path: &mut Vec<Id>) -> bool {
        // Interaction is in `pointer` (open / navigate / pick).
        false
    }
    fn on_pointer(&mut self, input: &PointerInput, cx: &mut EventCx) -> Handled {
        if !self.rect().contains(input.pos.x, input.pos.y) {
            return Handled::Ignored;
        }
        let row = ((input.pos.y - self.origin.y) / self.row_height) as usize;
        let local_x = input.pos.x - self.origin.x;
        // Scroll over a time segment (hh | mm | ss) bumps it (no buttons; days zoom).
        if self.focused && self.zoom == Zoom::Days && input.wheel.y != 0.0 && row == DP_TIME_ROW {
            let step = if input.wheel.y > 0.0 { 1 } else { -1 };
            let bump = |v: u32, m: i32| (v as i32 + step).rem_euclid(m) as u32;
            let mut picked = self.value;
            match (local_x / (self.size.x / 3.0)) as u32 {
                0 => picked.hour = bump(picked.hour, 24),
                1 => picked.minute = bump(picked.minute, 60),
                _ => picked.second = bump(picked.second, 60),
            }
            self.value = picked; // the working time (stamped onto the next picked day)
            // Single picker: the value itself changed. Multi: only the working time
            // moved — existing points keep theirs, so nothing is emitted.
            if !self.multi {
                cx.emit(Event::Edited(picked.to_string()));
            }
            cx.request_focus(self.id); // stay open
            return Handled::Consumed;
        }
        if !input.pressed {
            return Handled::Ignored;
        }
        if !self.focused {
            cx.request_focus(self.id); // open
            return Handled::Consumed;
        }
        if row == 0 {
            // header → close (don't re-take focus; the host blurs the press)
            return Handled::Consumed;
        }
        if row == DP_NAV_ROW {
            let third = self.size.x / 3.0;
            let dir = if local_x < third {
                -1
            } else if local_x > 2.0 * third {
                1
            } else {
                0
            };
            if dir == 0 {
                // The title zooms out. In the day view it splits like the caption
                // reads ("YYYY Mon") — the year half (left) → Years, the month half
                // (right) → Months; the month view → Years.
                self.zoom = match self.zoom {
                    Zoom::Days if local_x < self.size.x / 2.0 => Zoom::Years,
                    Zoom::Days => Zoom::Months,
                    Zoom::Months | Zoom::Years => Zoom::Years,
                };
            } else {
                // `<` / `>` step within the current level.
                match self.zoom {
                    Zoom::Days if dir < 0 => {
                        (self.view_year, self.view_month) =
                            prev_month(self.view_year, self.view_month)
                    }
                    Zoom::Days => {
                        (self.view_year, self.view_month) =
                            next_month(self.view_year, self.view_month)
                    }
                    Zoom::Months => self.view_year += dir,
                    Zoom::Years => self.view_year += dir * 10,
                }
            }
        } else if row == DP_FOOTER_ROW {
            // "now" → jump to the current date + time at the day level. Single sets
            // the value; multi just moves the working time + view (no toggle).
            let now = Date::now();
            (self.view_year, self.view_month) = (now.year, now.month);
            self.zoom = Zoom::Days;
            self.value = now;
            if !self.multi {
                cx.emit(Event::Edited(now.to_string()));
            }
        } else {
            // Body press — meaning depends on the zoom level.
            let local = Vec2::new(local_x, input.pos.y - self.origin.y);
            match self.zoom {
                Zoom::Days if (DP_DAY_ROW0..DP_DAY_ROW0 + DP_DAY_ROWS).contains(&row) => {
                    let week = row - DP_DAY_ROW0;
                    let col = ((local_x / (self.size.x / 7.0)) as usize).min(6);
                    let (day1_col, dim) = self.month_grid_params();
                    let ymd @ (cy, cm, cd) = self.cell_ymd(week * 7 + col, day1_col, dim);
                    if self.is_allowed(ymd) {
                        // The clicked day is stamped with the working time. Single →
                        // sets the value; multi → toggles a point (app owns the count).
                        (self.view_year, self.view_month) = (cy, cm);
                        let picked = Date {
                            year: cy,
                            month: cm,
                            day: cd,
                            ..self.value
                        };
                        cx.emit(Event::Edited(picked.to_string()));
                    }
                }
                Zoom::Days if row == DP_TIME_ROW => {
                    // Click the `-` (left third) / `+` (right third) of a segment.
                    let seg_w = self.size.x / 3.0;
                    let i = ((local_x / seg_w) as usize).min(2);
                    let within = local_x - i as f32 * seg_w;
                    let dir = if within < seg_w / 3.0 {
                        -1
                    } else if within > seg_w * 2.0 / 3.0 {
                        1
                    } else {
                        0
                    };
                    if dir != 0 {
                        let bump = |v: u32, m: i32| (v as i32 + dir).rem_euclid(m) as u32;
                        let mut picked = self.value;
                        match i {
                            0 => picked.hour = bump(picked.hour, 24),
                            1 => picked.minute = bump(picked.minute, 60),
                            _ => picked.second = bump(picked.second, 60),
                        }
                        self.value = picked;
                        if !self.multi {
                            cx.emit(Event::Edited(picked.to_string()));
                        }
                    }
                }
                Zoom::Months => {
                    // Pick a month → drill back into its days.
                    self.view_month = self.grid_index_at(local) as u32 + 1;
                    self.zoom = Zoom::Days;
                }
                Zoom::Years => {
                    // Pick a year → drill back into its months.
                    self.view_year = self.year_grid_base() + self.grid_index_at(local) as i32;
                    self.zoom = Zoom::Months;
                }
                _ => {}
            }
        }
        cx.request_focus(self.id); // any press below the header keeps the picker open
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
        let now = Some(self.id) == focus;
        if now && !self.focused {
            // Just opened — show the value's month at the day level.
            self.view_year = self.value.year;
            self.view_month = self.value.month;
            self.zoom = Zoom::Days;
        }
        self.focused = now;
        if now {
            cx.capture_keys(); // modal while open, like the select drop-down
        }
        now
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
        // Only an OPEN calendar needs the width floor (7 columns + the time row), so
        // only contribute it while open — a collapsed inline picker shouldn't drive
        // the window's minimum size.
        WindowHints {
            layout: None,
            initial: None,
            min: self.focused.then(|| Vec2::new(DP_MIN_WIDTH, 0.0)),
            preserve_min: false,
        }
    }
}

/// An inline date+time picker showing `value` (`YYYY-MM-DD HH:MM:SS`). Click the
/// header to open: a month calendar (with `<`/`>` navigation; weeks start at
/// [`week_start`](DatePicker::week_start), Monday by default) and an `HH:MM:SS` time
/// row expand inline (like the select drop-down). Pick a day, or scroll a time
/// segment, to update it (`on_change(&mut State, Date)`); it stays open so you can
/// set both, and a click away / Escape closes.
pub struct DatePicker<State> {
    value: Date,
    week_start: u32,
    allowed: Vec<(Date, Date)>,
    labels: DateLabels,
    on_change: Callback<State, Date>,
    theme: Theme,
}

impl<State> DatePicker<State> {
    /// Sets the leftmost weekday column (0 = Sunday … 6 = Saturday). Default Monday.
    pub fn week_start(mut self, weekday: u32) -> Self {
        self.week_start = weekday % 7;
        self
    }

    /// Localises the calendar's text (weekday/month names, "now", count word).
    /// Default is English — see [`DateLabels`].
    pub fn labels(mut self, labels: DateLabels) -> Self {
        self.labels = labels;
        self
    }
    /// Restricts pickable days to these inclusive `(from, to)` date intervals (by
    /// date, ignoring time). Empty (default) allows every day. E.g. a return date no
    /// earlier than departure: `.allowed([(depart, far_future)])`.
    pub fn allowed(mut self, intervals: impl IntoIterator<Item = (Date, Date)>) -> Self {
        self.allowed = intervals.into_iter().collect();
        self
    }
}

impl<State: 'static> View<State> for DatePicker<State> {
    type Element = DatePickerElement;
    type ViewState = ();

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let id = cx.alloc_id();
        (
            id,
            (),
            DatePickerElement {
                id,
                value: self.value,
                selected: vec![self.value],
                allowed: self.allowed.clone(),
                multi: false,
                today: Date::now(),
                view_year: self.value.year,
                view_month: self.value.month,
                week_start: self.week_start,
                zoom: Zoom::Days,
                focused: false,
                labels: self.labels,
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
        _prev: &Self,
        _id: &mut Id,
        _view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        // The app's value is the source of truth; the navigated month persists.
        element.value = self.value;
        element.selected = vec![self.value];
        element.allowed = self.allowed.clone();
        element.week_start = self.week_start;
        element.labels = self.labels;
        // Refresh "today" so its calendar marker stays correct across midnight.
        element.today = Date::now();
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
            && let Event::Edited(text) = event
            && let Ok(date) = text.parse::<Date>()
        {
            (self.on_change)(app, date);
        }
    }
}

/// An inline date+time picker over `value`; `on_change` receives the new [`Date`].
/// See [`DatePicker`].
pub fn date_picker<State>(
    theme: Theme,
    value: Date,
    on_change: impl Fn(&mut State, Date) + 'static,
) -> DatePicker<State> {
    DatePicker {
        value,
        week_start: DP_DEFAULT_WEEK_START,
        allowed: Vec::new(),
        labels: DateLabels::default(),
        on_change: Box::new(on_change),
        theme,
    }
}

/// An inline calendar that selects **a set of date-time points** — click a day to
/// toggle it (`on_toggle(&mut State, Date)`); the app holds the `Vec<Date>` and so
/// owns the count policy (fixed, bounded, or unbounded). The time row sets the
/// *working time* stamped onto each newly picked day (existing points keep theirs).
/// Like [`DatePicker`] otherwise (same calendar, today marker, `allowed` intervals).
pub struct MultiDatePicker<State> {
    selected: Vec<Date>,
    week_start: u32,
    allowed: Vec<(Date, Date)>,
    labels: DateLabels,
    on_toggle: Callback<State, Date>,
    theme: Theme,
}

impl<State> MultiDatePicker<State> {
    /// Sets the leftmost weekday column (0 = Sunday … 6 = Saturday). Default Monday.
    pub fn week_start(mut self, weekday: u32) -> Self {
        self.week_start = weekday % 7;
        self
    }

    /// Localises the calendar's text — see [`DateLabels`] / [`DatePicker::labels`].
    pub fn labels(mut self, labels: DateLabels) -> Self {
        self.labels = labels;
        self
    }
    /// Restricts pickable days to these inclusive `(from, to)` date intervals. Empty
    /// (default) allows every day. See [`DatePicker::allowed`].
    pub fn allowed(mut self, intervals: impl IntoIterator<Item = (Date, Date)>) -> Self {
        self.allowed = intervals.into_iter().collect();
        self
    }
}

impl<State: 'static> View<State> for MultiDatePicker<State> {
    type Element = DatePickerElement;
    type ViewState = ();

    fn build(&self, cx: &mut Cx) -> (Id, Self::ViewState, Self::Element) {
        let id = cx.alloc_id();
        // Anchor the view + working time on the first point, else today.
        let anchor = self.selected.first().copied().unwrap_or_else(Date::now);
        (
            id,
            (),
            DatePickerElement {
                id,
                value: anchor,
                selected: self.selected.clone(),
                allowed: self.allowed.clone(),
                multi: true,
                today: Date::now(),
                view_year: anchor.year,
                view_month: anchor.month,
                week_start: self.week_start,
                zoom: Zoom::Days,
                focused: false,
                labels: self.labels,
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
        _prev: &Self,
        _id: &mut Id,
        _view_state: &mut Self::ViewState,
        element: &mut Self::Element,
    ) {
        // The set + constraints come from the app; the working time (`value`) and the
        // navigated month are local picker state, left untouched.
        element.selected = self.selected.clone();
        element.allowed = self.allowed.clone();
        element.week_start = self.week_start;
        element.labels = self.labels;
        // Refresh "today" so its calendar marker stays correct across midnight.
        element.today = Date::now();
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
            && let Event::Edited(text) = event
            && let Ok(date) = text.parse::<Date>()
        {
            (self.on_toggle)(app, date);
        }
    }
}

/// An inline multi-select calendar over `selected`; `on_toggle` fires for the clicked
/// day (add it if absent, remove it if present — the app owns the set). See
/// [`MultiDatePicker`].
pub fn multi_date_picker<State>(
    theme: Theme,
    selected: impl IntoIterator<Item = Date>,
    on_toggle: impl Fn(&mut State, Date) + 'static,
) -> MultiDatePicker<State> {
    MultiDatePicker {
        selected: selected.into_iter().collect(),
        week_start: DP_DEFAULT_WEEK_START,
        allowed: Vec::new(),
        labels: DateLabels::default(),
        on_toggle: Box::new(on_toggle),
        theme,
    }
}
