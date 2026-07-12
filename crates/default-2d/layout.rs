//! Window layout: a [`Layout`] (authored via [`Layout::builder`] or
//! `Layout::from_json`) places named panels and resolves them to per-panel
//! rectangles at any window size ([`Layout::solve`]). Model: a nested-stack grid
//! plus absolute "floating" overlays; a panel has no say in where it sits.

use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result, bail};
use default_draw::{Rect, Vec2};

mod grid;
#[cfg(feature = "json")]
mod json;
mod tree;

pub use grid::{Axis, Node, Splitter};
use grid::{PanelConstraint, SolveItem};
pub use tree::{LayoutItem, col, panel, row, split};

/// Fallback window size for an axis the layout does not fully determine.
const DEFAULT_WIDTH: f32 = 1280.0;
const DEFAULT_HEIGHT: f32 = 720.0;

/// A resolved layout: the compiled grid tree, floating overlays, and the derived
/// initial/minimum window size. Grid and floating panels share one flat name
/// namespace — a name identifies exactly one panel in [`solve`](Layout::solve)'s
/// rect map and in [`panel_order`](Layout::panel_order); the build rejects clashes.
#[derive(Clone)]
pub struct Layout {
    root: Node,
    floating: Vec<(String, Edges)>,
    initial: Vec2,
    min: Vec2,
    /// Back-to-front render order, fixed at build time (the panel set never
    /// changes), so frames borrow it instead of rebuilding the list each time.
    order: Vec<String>,
    /// Each panel name's position in [`order`](Self::order), computed at build
    /// time so the per-frame [`solve_into`](Self::solve_into) writes rects
    /// into a flat order-indexed buffer with no name clones or re-hashing.
    index_of: HashMap<String, usize>,
    /// The splitter index: `(id, path to the stack, child before the cut)`
    /// per draggable boundary. *Derived* from the marks on the tree
    /// ([`grid::collect_splitters`]) and rebuilt after every structural edit
    /// — the marks travel with their subtrees, so ids stay stable while
    /// paths change.
    splitters: Vec<(usize, Vec<usize>, usize)>,
    /// The next splitter id [`insert`](Self::insert) hands out; ids are never
    /// reused, so an in-flight drag can survive a structural edit.
    next_splitter_id: usize,
}

impl Layout {
    /// Starts a [`Builder`] for authoring a layout from Rust.
    pub fn builder() -> Builder {
        Builder::default()
    }

    /// Parses a layout from its JSON form. Requires the `json` feature.
    #[cfg(feature = "json")]
    pub fn from_json(source: &str) -> Result<Self> {
        json::parse(source)
    }

    /// The size the window should open at — the layout's required size, falling
    /// back to a default on any axis the layout leaves flexible.
    pub fn initial_size(&self) -> Vec2 {
        self.initial
    }

    /// The smallest size the window may shrink to, from retained panels.
    pub fn min_size(&self) -> Vec2 {
        self.min
    }

    /// Like [`min_size`](Self::min_size), but each panel also contributes its
    /// content's minimum size (looked up by name) — so a demanding widget in a panel
    /// keeps the window wide/tall enough to show it.
    pub fn min_size_with(&self, content_min: impl Fn(&str) -> Vec2) -> Vec2 {
        Vec2::new(
            grid::min_required_with(&self.root, Axis::Horizontal, &|n| content_min(n).x),
            grid::min_required_with(&self.root, Axis::Vertical, &|n| content_min(n).y),
        )
    }

    /// Panel names in back-to-front render order: grid panels (in template
    /// order) first, then floating overlays on top.
    pub fn panel_order(&self) -> &[String] {
        &self.order
    }

    /// Resolves every panel (grid and floating) to a rectangle for the given
    /// window size. A convenience over the crate-private `solve_into` — the
    /// per-frame render path uses that allocation-free form directly.
    pub fn solve(&self, window: Vec2) -> HashMap<String, Rect> {
        let mut rects = Vec::new();
        let mut splitters = Vec::new();
        self.solve_into(window, &mut rects, &mut splitters);
        self.order
            .iter()
            .zip(&rects)
            .filter_map(|(name, rect)| rect.map(|rect| (name.clone(), rect)))
            .collect()
    }

    /// Resolves the resize boundaries between panels for `window` — read-only
    /// [`Splitter`] geometry so a UI can draw dividers/grab handles in its own style.
    /// The layout never paints them; the drag mechanics are
    /// [`drag_splitter`](Self::drag_splitter). Parallel to [`solve`](Self::solve) (the
    /// reactive element keeps the same strips it already solves, so a renderer there
    /// needs no extra solve).
    pub fn splitters(&self, window: Vec2) -> Vec<Splitter> {
        let mut rects = Vec::new();
        let mut splitters = Vec::new();
        self.solve_into(window, &mut rects, &mut splitters);
        splitters
    }

    /// Resolves every panel into `out`, indexed by [`panel_order`](Self::panel_order)
    /// position — the allocation-free form the reactive element re-solves each frame
    /// (`out`/`splitters` are reused scratch buffers; lookups are array indexing, not
    /// string hashing). A name repeated in the order receives one rect. Splitter grab
    /// strips land in `splitters`, in the same coordinates.
    pub(crate) fn solve_into(
        &self,
        window: Vec2,
        out: &mut Vec<Option<Rect>>,
        splitters: &mut Vec<Splitter>,
    ) {
        out.clear();
        out.resize(self.order.len(), None);
        splitters.clear();
        grid::solve(
            &self.root,
            Rect::new(0.0, 0.0, window.x, window.y),
            &mut |item| match item {
                SolveItem::Panel(name, rect) => {
                    if let Some(&index) = self.index_of.get(name) {
                        out[index] = Some(rect);
                    }
                }
                SolveItem::Splitter(strip) => splitters.push(strip),
            },
        );
        // Floating panels occupy the order's tail, in declaration order.
        let floating_base = self.floating_base();
        for (offset, (_, edges)) in self.floating.iter().enumerate() {
            out[floating_base + offset] = Some(edges.resolve(window));
        }
    }

    /// Where the floating tail starts in [`panel_order`](Self::panel_order):
    /// indices from here on are floating overlays, in declaration (z-) order.
    pub(crate) fn floating_base(&self) -> usize {
        self.order.len() - self.floating.len()
    }

    /// Moves a draggable boundary by `delta` along its axis (layout solved for
    /// `window`); `id` is the splitter's declaration index. Returns the delta
    /// actually applied — the drag clamps at a neighbor floor, an unknown `id`
    /// applies nothing. Later [`solve`](Self::solve) calls distribute the new
    /// arrangement (a retained neighbor keeps its pixels, flexible ones rescale).
    pub fn drag_splitter(&mut self, id: usize, delta: f32, window: Vec2) -> f32 {
        self.drag_splitter_with_min(id, delta, window, &HashMap::new())
    }

    /// Moves a draggable boundary by `delta` along its axis, clamping with panel minimums.
    pub fn drag_splitter_with_min(
        &mut self,
        id: usize,
        delta: f32,
        window: Vec2,
        min_sizes: &HashMap<String, Vec2>,
    ) -> f32 {
        let Some((_, path, after)) = self.splitters.iter().find(|(sid, ..)| *sid == id) else {
            return 0.0;
        };
        grid::drag_boundary(&mut self.root, path, *after, delta, window, min_sizes)
    }

    /// Resizes `panel` along its parent stack's axis at runtime — the app-driven
    /// counterpart of a splitter drag (same rebase-and-shift, neighbor floor;
    /// solved for `window`). Returns whether the panel sits in a resizable stack.
    pub fn resize_panel(&mut self, panel: &str, size: f32, window: Vec2) -> bool {
        grid::resize_leaf(&mut self.root, panel, size, window, &HashMap::new())
    }

    /// Docks a new panel beside an existing one at runtime (an editor opening a tool
    /// window). The new panel takes its [`Dock`]-requested share of the anchor's
    /// current extent (only the anchor shrinks); the new boundary is draggable.
    /// Fails on an unknown anchor or a duplicate name.
    pub fn insert(&mut self, panel: &str, dock: Dock, window: Vec2) -> Result<()> {
        if panel.is_empty() {
            bail!("a panel needs a name");
        }
        if self.index_of.contains_key(panel) {
            bail!("panel `{panel}` already exists in the layout");
        }
        let (axis, before) = dock.side.placement();
        let id = self.next_splitter_id;
        grid::insert_beside(
            &mut self.root,
            panel,
            &dock.anchor,
            axis,
            before,
            dock.px,
            dock.retain,
            id,
            window,
        )
        .map_err(anyhow::Error::msg)?;
        self.next_splitter_id += 1;
        self.refresh();
        Ok(())
    }

    /// Removes a grid panel at runtime: its space heals into the neighbors,
    /// a stack left with one child collapses. The widget stays in the reactive
    /// layout element (keyed by name), ready for a later
    /// [`insert`](Self::insert) of the same panel.
    pub fn remove(&mut self, panel: &str) -> Result<()> {
        if matches!(&self.root.kind, grid::NodeKind::Panel(name) if name == panel) {
            bail!("cannot remove `{panel}`: a layout keeps at least one panel");
        }
        if !grid::remove_leaf(&mut self.root, panel) {
            bail!("`{panel}` is not a grid panel");
        }
        self.refresh();
        Ok(())
    }

    /// Re-derives everything `build` computes from the tree — render order,
    /// the name index, the splitter index, the window minimum — after a
    /// structural edit. (`initial` keeps its built value: the window is
    /// already open when the tree is edited at runtime.)
    fn refresh(&mut self) {
        let mut names = Vec::new();
        grid::panel_names(&self.root, &mut names);
        self.order = names;
        self.order
            .extend(self.floating.iter().map(|(name, _)| name.clone()));
        self.index_of = self
            .order
            .iter()
            .enumerate()
            .map(|(index, name)| (name.clone(), index))
            .collect();
        self.splitters.clear();
        let mut path = Vec::new();
        grid::collect_splitters(&mut self.root, &mut path, &mut self.splitters);
        self.min = Vec2::new(
            grid::min_required(&self.root, Axis::Horizontal),
            grid::min_required(&self.root, Axis::Vertical),
        );
    }

    fn build(
        rows: Vec<Vec<String>>,
        tree: Option<LayoutItem>,
        constraints: HashMap<String, PanelConstraint>,
        floating: Vec<(String, Edges)>,
        splitters: Vec<(String, String)>,
    ) -> Result<Self> {
        let mut next_splitter_id = 0;
        let mut root = match tree {
            Some(item) => {
                let mut item = item.into_node();
                if !rows.is_empty() {
                    bail!("a layout is authored as either rows or a tree, not both");
                }
                let mut names = Vec::new();
                grid::validate_and_assign_ids(&mut item, &mut next_splitter_id, &mut names)
                    .map_err(anyhow::Error::msg)?;
                item
            }
            None => grid::compile(&rows).map_err(anyhow::Error::msg)?,
        };
        grid::apply_constraints(&mut root, &constraints);

        // Resolve each pair-declared splitter to its boundary and mark it in
        // the tree (tree-declared `split()`s are already marked).
        for (a, b) in &splitters {
            grid::mark_splitter(&mut root, a, b, next_splitter_id).map_err(anyhow::Error::msg)?;
            next_splitter_id += 1;
        }

        let mut names = Vec::new();
        grid::panel_names(&root, &mut names);
        for name in constraints.keys() {
            if !names.contains(name) {
                bail!("resize/retain refers to unknown panel `{name}`");
            }
        }

        // Grid and floating panels share one flat namespace: `solve` keys its
        // rect map and `order` lists panels by name, so a clash would have a
        // floating rect silently overwrite a grid one and render/hit-test the
        // name twice. A grid leaf may legitimately repeat (a panel spanning
        // cells appears once per cell in the template), so collapse the grid
        // names to a set before checking — that repetition is not a collision.
        let grid_names: HashSet<&String> = names.iter().collect();
        let mut floating_names: HashSet<&String> = HashSet::new();
        for (name, _) in &floating {
            if grid_names.contains(name) {
                bail!("floating panel `{name}` collides with a grid panel of the same name");
            }
            if !floating_names.insert(name) {
                bail!("duplicate floating panel `{name}`");
            }
        }

        let initial = Vec2::new(
            grid::required(&root, Axis::Horizontal).unwrap_or(DEFAULT_WIDTH),
            grid::required(&root, Axis::Vertical).unwrap_or(DEFAULT_HEIGHT),
        );
        grid::init_basis(&mut root, initial.x, initial.y);

        // Everything derived from the tree — order, name index, splitter
        // index, the window minimum — comes from the same `refresh` that
        // runtime edits use; build computes none of it twice.
        let mut layout = Self {
            root,
            floating,
            initial,
            min: Vec2::default(),
            order: Vec::new(),
            index_of: HashMap::new(),
            splitters: Vec::new(),
            next_splitter_id,
        };
        layout.refresh();
        Ok(layout)
    }
}

/// Which side of the anchor a panel docks to ([`Layout::insert`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Side {
    Left,
    Right,
    Above,
    Below,
}

impl Side {
    /// The dock axis and whether the new panel lands on the near side.
    fn placement(self) -> (Axis, bool) {
        match self {
            Side::Left => (Axis::Horizontal, true),
            Side::Right => (Axis::Horizontal, false),
            Side::Above => (Axis::Vertical, true),
            Side::Below => (Axis::Vertical, false),
        }
    }
}

/// Where and how a panel docks at runtime — the descriptor
/// [`Layout::insert`] takes:
///
/// ```no_run
/// # use default_2d::layout::{Dock, Layout};
/// # use default_draw::Vec2;
/// # let mut layout = Layout::builder().row(["main"]).build().unwrap();
/// # let window = Vec2::new(1280.0, 720.0);
/// layout.insert("inspector", Dock::right("main").px(300.0).retain(), window)?;
/// # anyhow::Ok(())
/// ```
pub struct Dock {
    side: Side,
    anchor: String,
    /// The requested share in pixels; `None` takes half the anchor.
    px: Option<f32>,
    retain: bool,
}

impl Dock {
    fn new(side: Side, anchor: &str) -> Self {
        Self {
            side,
            anchor: anchor.to_string(),
            px: None,
            retain: false,
        }
    }

    /// Docks to the anchor's left edge.
    pub fn left(anchor: &str) -> Self {
        Self::new(Side::Left, anchor)
    }

    /// Docks to the anchor's right edge.
    pub fn right(anchor: &str) -> Self {
        Self::new(Side::Right, anchor)
    }

    /// Docks above the anchor.
    pub fn above(anchor: &str) -> Self {
        Self::new(Side::Above, anchor)
    }

    /// Docks below the anchor.
    pub fn below(anchor: &str) -> Self {
        Self::new(Side::Below, anchor)
    }

    /// The share of the anchor the new panel takes, in pixels (clamped so
    /// both sides stay usable). Defaults to half the anchor.
    pub fn px(mut self, px: f32) -> Self {
        self.px = Some(px);
        self
    }

    /// Pins the docked size across window resizes (a tool window keeping its
    /// pixels), instead of scaling proportionally. The splitter still
    /// re-tunes it.
    pub fn retain(mut self) -> Self {
        self.retain = true;
        self
    }
}

/// Builds a [`Layout`] from Rust. Two exclusive authoring forms share this builder:
///
/// * the **combinator [`tree`](Builder::tree)** (`col`/`row`/[`panel`]/[`split`]) —
///   the default: each panel named once, splitters written inline, and a whole
///   group constrainable (which the template cannot).
/// * **template [`row`](Builder::row)s** of area names + name-keyed
///   [`width`](Builder::width)/[`splitter`](Builder::splitter) setters — the
///   CSS-grid-template-areas style.
///
/// [`floating`](Builder::floating) overlays compose with either.
#[derive(Default)]
pub struct Builder {
    rows: Vec<Vec<String>>,
    tree: Option<LayoutItem>,
    constraints: HashMap<String, PanelConstraint>,
    floating: Vec<(String, Edges)>,
    splitters: Vec<(String, String)>,
}

impl Builder {
    /// Appends a template row of area names.
    pub fn row<I, S>(mut self, names: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.rows.push(names.into_iter().map(Into::into).collect());
        self
    }

    /// Authors the grid as a combinator tree (`col`/`row`/[`panel`]/[`split`])
    /// instead of template rows — see [`Node`]. Exclusive with
    /// [`row`](Builder::row); [`floating`](Builder::floating) and the rest of
    /// the builder compose as usual.
    pub fn tree(mut self, root: LayoutItem) -> Self {
        self.tree = Some(root);
        self
    }

    /// Sets a panel's explicit width in pixels.
    pub fn width(mut self, panel: &str, px: f32) -> Self {
        self.entry(panel).size.x = px;
        self
    }

    /// Sets a panel's explicit height in pixels.
    pub fn height(mut self, panel: &str, px: f32) -> Self {
        self.entry(panel).size.y = px;
        self
    }

    /// Keeps a panel's width fixed when the window resizes horizontally.
    pub fn retain_width(mut self, panel: &str) -> Self {
        self.entry(panel).retain_width = true;
        self
    }

    /// Keeps a panel's height fixed when the window resizes vertically.
    pub fn retain_height(mut self, panel: &str) -> Self {
        self.entry(panel).retain_height = true;
        self
    }

    /// Adds a floating panel positioned absolutely over the grid. It shares the
    /// flat name namespace (a clash fails [`build`](Builder::build)); declaration
    /// order is back-to-front z-order (earlier renders below later).
    pub fn floating(mut self, panel: &str, edges: Edges) -> Self {
        self.floating.push((panel.to_string(), edges));
        self
    }

    /// Makes the boundary between panels `a` and `b` user-draggable (a splitter:
    /// a grab strip with a resize cursor). The two must sit on opposite sides of
    /// one stack boundary — adjacent cells, or a cell next to a whole group (named
    /// by any panel inside it). [`build`](Builder::build) rejects anything else
    /// (unknown names, non-adjacent panels, a boundary declared twice).
    pub fn splitter(mut self, a: &str, b: &str) -> Self {
        self.splitters.push((a.to_string(), b.to_string()));
        self
    }

    /// Compiles the layout, returning an error for malformed templates.
    pub fn build(self) -> Result<Layout> {
        Layout::build(
            self.rows,
            self.tree,
            self.constraints,
            self.floating,
            self.splitters,
        )
        .context("failed to build layout")
    }

    fn entry(&mut self, panel: &str) -> &mut PanelConstraint {
        self.constraints.entry(panel.to_string()).or_default()
    }
}

/// Absolute edge constraints for a floating panel. Any combination of edges and
/// a size resolves to a rectangle; unspecified opposite edges stretch to fill.
#[derive(Default, Clone, Copy)]
pub struct Edges {
    pub left: Option<f32>,
    pub right: Option<f32>,
    pub top: Option<f32>,
    pub bottom: Option<f32>,
    /// Explicit size; a `0.0` component means "unset" (stretch between edges).
    pub size: Vec2,
}

impl Edges {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn left(mut self, px: f32) -> Self {
        self.left = Some(px);
        self
    }

    pub fn right(mut self, px: f32) -> Self {
        self.right = Some(px);
        self
    }

    pub fn top(mut self, px: f32) -> Self {
        self.top = Some(px);
        self
    }

    pub fn bottom(mut self, px: f32) -> Self {
        self.bottom = Some(px);
        self
    }

    pub fn size(mut self, size: Vec2) -> Self {
        self.size = size;
        self
    }

    fn resolve(&self, window: Vec2) -> Rect {
        let want = |v: f32| (v != 0.0).then_some(v);
        let (x, w) = resolve_axis(self.left, self.right, want(self.size.x), window.x);
        let (y, h) = resolve_axis(self.top, self.bottom, want(self.size.y), window.y);
        Rect::new(x, y, w, h)
    }
}

/// Resolves one axis of a floating panel into `(start, size)`.
fn resolve_axis(near: Option<f32>, far: Option<f32>, size: Option<f32>, total: f32) -> (f32, f32) {
    match (near, far, size) {
        (Some(n), _, Some(s)) => (n, s),
        (_, Some(f), Some(s)) => (total - f - s, s),
        (Some(n), Some(f), None) => (n, (total - n - f).max(0.0)),
        (Some(n), None, None) => (n, (total - n).max(0.0)),
        (None, Some(f), None) => (0.0, (total - f).max(0.0)),
        (None, None, Some(s)) => ((total - s) / 2.0, s),
        (None, None, None) => (0.0, total),
    }
}

#[cfg(test)]
#[path = "layout_test.rs"]
mod layout_test;
