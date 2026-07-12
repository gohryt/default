//! The grid engine. A template compiles into nested stacks via recursive
//! guillotine slicing (split on any "clean" cut no panel straddles) — so columns
//! are not shared across rows; each stack distributes its main axis independently.
//!
//! Sizing: `required`/`min_required` derive the window's initial/min size
//! bottom-up; `init_basis` records each node's initial main-axis `basis`; `solve`
//! distributes any size by scaling non-retained children by their basis, retained
//! children keeping theirs.

use std::collections::HashMap;

use default_draw::{Rect, Vec2};

/// Width of the grab strip emitted for a draggable boundary (a splitter). The
/// visual line drawn over it is thinner; this is the pointer target.
pub(crate) const SPLITTER_GRAB: f32 = 6.0;
/// A splitter drag never shrinks either neighbor below this, so a panel can't
/// be dragged into an unrecoverable sliver (a UX floor, not a content limit).
pub(crate) const SPLITTER_MIN_PANEL: f32 = 48.0;

/// A layout axis, used both as a stack's distribution direction and as a
/// dimension selector (`Horizontal` = width/x, `Vertical` = height/y).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Axis {
    Horizontal,
    Vertical,
}

impl Axis {
    fn cross(self) -> Axis {
        match self {
            Axis::Horizontal => Axis::Vertical,
            Axis::Vertical => Axis::Horizontal,
        }
    }

    /// The component of `v` this axis selects (`Horizontal` = x, `Vertical` = y)
    /// — the one axis-to-component mapping, used everywhere a size or position
    /// is read along an axis.
    pub(crate) fn pick(self, v: Vec2) -> f32 {
        match self {
            Axis::Horizontal => v.x,
            Axis::Vertical => v.y,
        }
    }
}

/// Per-panel size and resize constraints, applied to leaves after compilation.
#[derive(Default, Clone, Copy)]
pub(crate) struct PanelConstraint {
    /// Explicit size in pixels; a `0.0` component is unspecified (a panel can
    /// never be zero-sized, so `0.0` is a safe "flexible" sentinel — no `Option`
    /// needed).
    pub size: Vec2,
    pub retain_width: bool,
    pub retain_height: bool,
}

#[derive(Clone)]
pub(crate) enum NodeKind {
    Panel(String),
    Stack { main: Axis, children: Vec<Node> },
}

#[derive(Clone)]
pub struct Node {
    pub(crate) kind: NodeKind,
    /// Explicit size in pixels; a `0.0` component is unspecified (flexible).
    /// On a *stack* this is a group constraint (set by the tree API), taking
    /// precedence over the children-derived size.
    pub(crate) size: Vec2,
    pub(crate) retain_width: bool,
    pub(crate) retain_height: bool,
    /// Size along the parent stack's main axis at the initial window size.
    pub(crate) basis: f32,
    /// When the boundary after this child is a splitter: the splitter's id.
    /// The mark on the tree is the source of truth — it travels with the
    /// subtree through structural edits; [`collect_splitters`] re-derives the
    /// id → address index from it.
    pub(crate) splitter_after: Option<usize>,
}

impl Node {
    pub(crate) fn leaf(name: String) -> Self {
        Self {
            kind: NodeKind::Panel(name),
            size: Vec2::default(),
            retain_width: false,
            retain_height: false,
            basis: 0.0,
            splitter_after: None,
        }
    }

    pub(crate) fn stack(main: Axis, children: Vec<Node>) -> Self {
        Self {
            kind: NodeKind::Stack { main, children },
            size: Vec2::default(),
            retain_width: false,
            retain_height: false,
            basis: 0.0,
            splitter_after: None,
        }
    }

    /// Explicit width in pixels (scales with the window unless retained).
    pub fn width(mut self, px: f32) -> Self {
        self.size.x = px;
        self
    }

    /// Explicit height in pixels (scales with the window unless retained).
    pub fn height(mut self, px: f32) -> Self {
        self.size.y = px;
        self
    }

    /// Explicit initial size in pixels.
    pub fn size(mut self, width: f32, height: f32) -> Self {
        self.size = Vec2::new(width, height);
        self
    }

    /// A width that holds when the window resizes: `width` + retain in one.
    pub fn fixed_width(mut self, px: f32) -> Self {
        self.size.x = px;
        self.retain_width = true;
        self
    }

    /// A height that holds when the window resizes: `height` + retain in one.
    pub fn fixed_height(mut self, px: f32) -> Self {
        self.size.y = px;
        self.retain_height = true;
        self
    }

    /// The explicit size on `axis`, or `0.0` when flexible.
    fn explicit_on(&self, axis: Axis) -> f32 {
        axis.pick(self.size)
    }

    fn retain_on(&self, axis: Axis) -> bool {
        match axis {
            Axis::Horizontal => self.retain_width,
            Axis::Vertical => self.retain_height,
        }
    }
}

/// Compiles a rectangular grid template (rows of area names) into a node tree.
pub(crate) fn compile(rows: &[Vec<String>]) -> Result<Node, String> {
    if rows.is_empty() || rows[0].is_empty() {
        return Err("layout template must have at least one cell".into());
    }
    let cols = rows[0].len();
    if rows.iter().any(|row| row.len() != cols) {
        return Err("layout template rows must all have the same length".into());
    }
    compile_region(rows, 0, rows.len(), 0, cols)
}

fn compile_region(
    rows: &[Vec<String>],
    r0: usize,
    r1: usize,
    c0: usize,
    c1: usize,
) -> Result<Node, String> {
    let first = &rows[r0][c0];
    let uniform = (r0..r1).all(|r| (c0..c1).all(|c| &rows[r][c] == first));
    if uniform {
        return Ok(Node::leaf(first.clone()));
    }

    // Prefer horizontal slices (rows stacked vertically), then vertical.
    let horizontal_cuts: Vec<usize> = (r0 + 1..r1)
        .filter(|&r| {
            clean_cut(
                region_names(rows, r0, r, c0, c1),
                region_names(rows, r, r1, c0, c1),
            )
        })
        .collect();
    if !horizontal_cuts.is_empty() {
        let children = bands(r0, r1, &horizontal_cuts)
            .into_iter()
            .map(|(a, b)| compile_region(rows, a, b, c0, c1))
            .collect::<Result<_, _>>()?;
        return Ok(Node::stack(Axis::Vertical, children));
    }

    let vertical_cuts: Vec<usize> = (c0 + 1..c1)
        .filter(|&c| {
            clean_cut(
                region_names(rows, r0, r1, c0, c),
                region_names(rows, r0, r1, c, c1),
            )
        })
        .collect();
    if !vertical_cuts.is_empty() {
        let children = bands(c0, c1, &vertical_cuts)
            .into_iter()
            .map(|(a, b)| compile_region(rows, r0, r1, a, b))
            .collect::<Result<_, _>>()?;
        return Ok(Node::stack(Axis::Horizontal, children));
    }

    Err("layout template is not sliceable (a panel straddles every cut)".into())
}

/// Splits `[start, end)` at each cut into consecutive `(a, b)` bands.
fn bands(start: usize, end: usize, cuts: &[usize]) -> Vec<(usize, usize)> {
    let mut bounds = vec![start];
    bounds.extend_from_slice(cuts);
    bounds.push(end);
    bounds.windows(2).map(|w| (w[0], w[1])).collect()
}

/// The cell names of the template sub-region `rows[r0..r1] × cols[c0..c1]`.
fn region_names(
    rows: &[Vec<String>],
    r0: usize,
    r1: usize,
    c0: usize,
    c1: usize,
) -> impl Iterator<Item = &String> + Clone {
    rows[r0..r1].iter().flat_map(move |row| &row[c0..c1])
}

/// A cut between the sub-regions `a` and `b` is clean iff no panel name
/// appears on both sides — no panel straddles it.
fn clean_cut<'a>(
    mut a: impl Iterator<Item = &'a String>,
    b: impl Iterator<Item = &'a String> + Clone,
) -> bool {
    a.all(|name| b.clone().all(|other| other != name))
}

/// Applies per-panel constraints to the leaves of the tree.
pub(crate) fn apply_constraints(node: &mut Node, constraints: &HashMap<String, PanelConstraint>) {
    match &mut node.kind {
        NodeKind::Panel(name) => {
            if let Some(constraint) = constraints.get(name) {
                node.size = constraint.size;
                node.retain_width = constraint.retain_width;
                node.retain_height = constraint.retain_height;
            }
        }
        NodeKind::Stack { children, .. } => {
            for child in children {
                apply_constraints(child, constraints);
            }
        }
    }
}

/// The path to the stack directly holding leaf `panel` plus the child index —
/// `None` when the panel is absent (or is the root, with no stack to resize
/// within).
fn find_leaf_site(node: &Node, panel: &str, path: &mut Vec<usize>) -> Option<usize> {
    let NodeKind::Stack { children, .. } = &node.kind else {
        return None;
    };
    for (index, child) in children.iter().enumerate() {
        match &child.kind {
            NodeKind::Panel(name) if name == panel => return Some(index),
            _ => {
                path.push(index);
                if let Some(found) = find_leaf_site(child, panel, path) {
                    return Some(found);
                }
                path.pop();
            }
        }
    }
    None
}

/// Sets leaf `panel`'s size along its parent stack's main axis (root tree occupying
/// `size`) — the app-driven counterpart of a splitter drag. Same mutation: the
/// stack rebases and the delta moves across the boundary with the previous sibling
/// (the following one when first), same neighbor floor. Returns whether the panel
/// sits in a resizable stack.
pub(crate) fn resize_leaf(
    root: &mut Node,
    panel: &str,
    main_size: f32,
    size: Vec2,
    min_sizes: &HashMap<String, Vec2>,
) -> bool {
    let mut path = Vec::new();
    let Some(index) = find_leaf_site(root, panel, &mut path) else {
        return false;
    };
    let (node, node_size) = walk_to(root, &path, size);
    let NodeKind::Stack { main, children } = &mut node.kind else {
        return false;
    };
    if children.len() < 2 {
        return false;
    }
    let main = *main;
    rebase(children, main, main.pick(node_size));

    let grow = main_size - children[index].basis;
    let (after, delta) = if index > 0 {
        // Moving the boundary above: shrinking the previous sibling grows the
        // panel.
        (index - 1, -grow)
    } else {
        (index, grow)
    };
    let low_floor = drag_floor(&children[after], main, min_sizes);
    let high_floor = drag_floor(&children[after + 1], main, min_sizes);
    let low = (low_floor - children[after].basis).min(0.0);
    let high = (children[after + 1].basis - high_floor).max(0.0);
    let applied = delta.clamp(low, high);
    children[after].basis += applied;
    children[after + 1].basis -= applied;
    true
}

/// Collects every panel name in the tree.
pub(crate) fn panel_names(node: &Node, out: &mut Vec<String>) {
    match &node.kind {
        NodeKind::Panel(name) => out.push(name.clone()),
        NodeKind::Stack { children, .. } => {
            for child in children {
                panel_names(child, out);
            }
        }
    }
}

/// The size the layout *requires* along `axis`, or `None` when it is flexible
/// (a stack whose main axis contains any flexible child can be any size, so the
/// window falls back to a default there). Along a stack's main axis sizes are
/// summed; along its cross axis the determined children are maxed.
pub(crate) fn required(node: &Node, axis: Axis) -> Option<f32> {
    // An explicit size wins on any node: for a leaf it is the panel's
    // constraint, for a stack a *group* constraint over all its children.
    let size = node.explicit_on(axis);
    if size != 0.0 {
        return Some(size);
    }
    match &node.kind {
        NodeKind::Panel(_) => None,
        NodeKind::Stack { main, children } => {
            let sizes = children.iter().map(|c| required(c, axis));
            if axis == *main {
                // Summed — flexible if any child is flexible.
                sizes.sum::<Option<f32>>()
            } else {
                // Maxed — determined children set a floor, flexible ones are
                // ignored; flexible only if every child is flexible.
                sizes.flatten().reduce(f32::max)
            }
        }
    }
}

/// The minimum the window can shrink to along `axis`: only retained sizes count.
pub(crate) fn min_required(node: &Node, axis: Axis) -> f32 {
    min_required_with(node, axis, &|_| 0.0)
}

/// Like [`min_required`], but each panel also contributes its content's minimum
/// (looked up by name) — so a demanding widget floors the window size.
pub(crate) fn min_required_with(node: &Node, axis: Axis, content_min: &dyn Fn(&str) -> f32) -> f32 {
    // A retained explicit size floors any node, group constraints included.
    if node.retain_on(axis) && node.explicit_on(axis) != 0.0 {
        return node.explicit_on(axis);
    }
    match &node.kind {
        NodeKind::Panel(name) => content_min(name),
        NodeKind::Stack { main, children } => {
            let sizes = children
                .iter()
                .map(|c| min_required_with(c, axis, content_min));
            if axis == *main {
                sizes.sum()
            } else {
                sizes.fold(0.0, f32::max)
            }
        }
    }
}

/// Records each node's initial main-axis size (`basis`) by distributing the
/// initial window size through the tree. Takes width/height (not main/cross)
/// because a child stack's own main axis may be perpendicular to its parent's.
pub(crate) fn init_basis(node: &mut Node, width: f32, height: f32) {
    let NodeKind::Stack { main, children } = &mut node.kind else {
        return;
    };
    let main = *main;
    let cross = main.cross();
    let size = Vec2::new(width, height);
    let main_extent = main.pick(size);
    let cross_extent = cross.pick(size);

    // `required` walks the child's whole subtree; compute it once per child.
    let required_main: Vec<Option<f32>> = children.iter().map(|c| required(c, main)).collect();
    let fixed_sum: f32 = required_main.iter().flatten().sum();
    let flex_count = required_main.iter().filter(|r| r.is_none()).count();
    let leftover = (main_extent - fixed_sum).max(0.0);
    let share = if flex_count > 0 {
        leftover / flex_count as f32
    } else {
        0.0
    };

    for (child, required) in children.iter_mut().zip(required_main) {
        child.basis = required.unwrap_or_else(|| share.max(1.0));
        let child_cross = cross_size(child, cross, cross_extent);
        let (child_w, child_h) = if main == Axis::Horizontal {
            (child.basis, child_cross)
        } else {
            (child_cross, child.basis)
        };
        init_basis(child, child_w, child_h);
    }
}

/// One placement `solve` reports: a panel's rectangle, or a splitter's grab
/// strip at a draggable boundary.
pub(crate) enum SolveItem<'a> {
    Panel(&'a str, Rect),
    Splitter(Splitter),
}

/// A resize boundary between panels — read-only geometry from
/// [`Layout::splitters`](crate::layout::Layout::splitters) so a UI can draw the
/// divider/grab handle in its own style (the layout never paints one). The drag
/// mechanics are the core's ([`Layout::drag_splitter`](crate::layout::Layout::drag_splitter)).
#[derive(Clone, Copy, Debug)]
pub struct Splitter {
    /// Stable id of this boundary (its declaration index) — the same id the drag is
    /// keyed by, so a UI can correlate a rendered handle with the active drag.
    pub id: usize,
    /// The grab/draw rectangle, in the solved region's coordinates. It is
    /// spacing-wide (the hit strip); a thinner divider line is usually drawn centred.
    pub rect: Rect,
    /// The resize direction: `Horizontal` is a boundary dragged left/right (a
    /// vertical strip between side-by-side panels); `Vertical` is dragged up/down.
    pub axis: Axis,
}

/// The scale applied to flexible children's bases when the stack occupies
/// `main_extent` — `solve`'s distribution rule in one number: retained
/// children keep their basis, the rest share what remains proportionally.
fn flex_scale(children: &[Node], main: Axis, main_extent: f32) -> f32 {
    // One pass over the children, splitting each basis into the retained or
    // flexible sum — `solve` runs every frame on every stack.
    let (retained_sum, flex_sum) = children.iter().fold((0.0, 0.0), |(retained, flex), c| {
        if c.retain_on(main) {
            (retained + c.basis, flex)
        } else {
            (retained, flex + c.basis)
        }
    });
    let available = (main_extent - retained_sum).max(0.0);
    if flex_sum > 0.0 {
        available / flex_sum
    } else {
        0.0
    }
}

/// A child's effective main-axis size under a stack's `flex_scale`.
fn effective_main(child: &Node, main: Axis, scale: f32) -> f32 {
    if child.retain_on(main) {
        child.basis
    } else {
        child.basis * scale
    }
}

/// A child's cross-axis size: its retained explicit size when set, else the
/// stack's full cross extent.
fn cross_size(child: &Node, cross: Axis, cross_extent: f32) -> f32 {
    let explicit = child.explicit_on(cross);
    if child.retain_on(cross) && explicit != 0.0 {
        explicit
    } else {
        cross_extent
    }
}

/// Distributes `rect` through the tree, reporting each panel's rectangle (and
/// each splitter's grab strip) to `out`. A callback rather than a map, so the
/// per-frame caller
/// ([`Layout::solve_into`](crate::layout::Layout::solve_into)) can write into
/// a reusable index-keyed buffer with no name clones or hashing.
pub(crate) fn solve(node: &Node, rect: Rect, out: &mut impl FnMut(SolveItem)) {
    match &node.kind {
        NodeKind::Panel(name) => {
            out(SolveItem::Panel(name, rect));
        }
        NodeKind::Stack { main, children } => {
            let main = *main;
            let cross = main.cross();
            let main_extent = main.pick(rect.size);
            let cross_extent = cross.pick(rect.size);
            let scale = flex_scale(children, main, main_extent);

            let origin = Vec2::new(rect.x, rect.y);
            let mut cursor = main.pick(origin);
            let cross_start = cross.pick(origin);
            for child in children {
                let child_main = effective_main(child, main, scale);
                let child_cross = cross_size(child, cross, cross_extent);
                let child_rect = make_rect(main, cursor, cross_start, child_main, child_cross);
                solve(child, child_rect, out);
                cursor += child_main;

                // The boundary just crossed is draggable: emit its grab strip,
                // centered on the cut, spanning the stack's cross extent.
                if let Some(id) = child.splitter_after {
                    let strip = make_rect(
                        main,
                        cursor - SPLITTER_GRAB / 2.0,
                        cross_start,
                        SPLITTER_GRAB,
                        cross_extent,
                    );
                    out(SolveItem::Splitter(Splitter {
                        id,
                        rect: strip,
                        axis: main,
                    }));
                }
            }
        }
    }
}

/// The size of `node`'s child `index` when the node occupies `size` — one
/// step of `solve`'s distribution, so [`drag_boundary`] can walk a path down
/// the tree without solving all of it.
fn child_size(node: &Node, size: Vec2, index: usize) -> Vec2 {
    let NodeKind::Stack { main, children } = &node.kind else {
        return size;
    };
    let main = *main;
    let cross = main.cross();
    let scale = flex_scale(children, main, main.pick(size));
    let child = &children[index];
    let child_main = effective_main(child, main, scale);
    let child_cross = cross_size(child, cross, cross.pick(size));
    match main {
        Axis::Horizontal => Vec2::new(child_main, child_cross),
        Axis::Vertical => Vec2::new(child_cross, child_main),
    }
}

/// The path to a leaf named `name` (child indices from `node` down), pushed
/// onto `path`. Returns whether the leaf was found; a name spanning template
/// cells resolves to its first leaf in tree order.
fn leaf_path(node: &Node, name: &str, path: &mut Vec<usize>) -> bool {
    match &node.kind {
        NodeKind::Panel(panel) => panel == name,
        NodeKind::Stack { children, .. } => {
            for (index, child) in children.iter().enumerate() {
                path.push(index);
                if leaf_path(child, name, path) {
                    return true;
                }
                path.pop();
            }
            false
        }
    }
}

/// Resolves a splitter declaration `(a, b)` to the boundary separating the
/// two panels: the stack where their leaf paths diverge must place them in
/// adjacent children. Marks that boundary in the tree with `id`;
/// [`collect_splitters`] later derives the id → address index from the marks.
pub(crate) fn mark_splitter(root: &mut Node, a: &str, b: &str, id: usize) -> Result<(), String> {
    let mut path_a = Vec::new();
    if !leaf_path(root, a, &mut path_a) {
        return Err(format!("splitter refers to unknown panel `{a}`"));
    }
    let mut path_b = Vec::new();
    if !leaf_path(root, b, &mut path_b) {
        return Err(format!("splitter refers to unknown panel `{b}`"));
    }

    // The boundary lives where the two paths diverge (one leaf can never be
    // the other's ancestor, so equal-until-one-ends means `a == b`).
    let Some(diverge) = path_a.iter().zip(&path_b).position(|(x, y)| x != y) else {
        return Err(format!("splitter `{a}` / `{b}` names a single panel"));
    };
    let (i, j) = (path_a[diverge], path_b[diverge]);
    if i.abs_diff(j) != 1 {
        return Err(format!(
            "no draggable boundary between `{a}` and `{b}` (they are not adjacent)"
        ));
    }
    let after = i.min(j);

    let mut node = &mut *root;
    for &step in &path_a[..diverge] {
        let NodeKind::Stack { children, .. } = &mut node.kind else {
            unreachable!("a leaf path steps through stacks only");
        };
        node = &mut children[step];
    }
    let NodeKind::Stack { children, .. } = &mut node.kind else {
        unreachable!("paths diverge at a stack");
    };
    let child = &mut children[after];
    if child.splitter_after.is_some() {
        return Err(format!(
            "duplicate splitter: the boundary between `{a}` and `{b}` is already declared"
        ));
    }
    child.splitter_after = Some(id);
    Ok(())
}

/// Walks the tree re-deriving the splitter index: `(id, path to the stack,
/// child before the cut)` per mark, in tree order. A mark left dangling by a
/// structural edit (its child is now the stack's last, so the boundary it
/// named is gone) is cleared here.
pub(crate) fn collect_splitters(
    node: &mut Node,
    path: &mut Vec<usize>,
    out: &mut Vec<(usize, Vec<usize>, usize)>,
) {
    let NodeKind::Stack { children, .. } = &mut node.kind else {
        return;
    };
    let count = children.len();
    for (index, child) in children.iter_mut().enumerate() {
        if let Some(id) = child.splitter_after {
            if index + 1 < count {
                out.push((id, path.clone(), index));
            } else {
                child.splitter_after = None;
            }
        }
        path.push(index);
        collect_splitters(child, path, out);
        path.pop();
    }
}

/// Moves the boundary after child `after` of the stack at `path` by `delta`
/// pixels (root tree occupying `size`). Clamped so neither neighbor shrinks below
/// [`SPLITTER_MIN_PANEL`]; returns the applied delta (so a caller tracking the
/// pointer doesn't bank refused movement). The mutation *rebases* the stack —
/// every child's basis becomes its current pixel size, the delta moved between the
/// two neighbors — so only the grabbed boundary moves and the new arrangement
/// survives a resize (retained children keep pixels, flexible ones rescale).
pub(crate) fn drag_boundary(
    root: &mut Node,
    path: &[usize],
    after: usize,
    delta: f32,
    size: Vec2,
    min_sizes: &HashMap<String, Vec2>,
) -> f32 {
    let (node, size) = walk_to(root, path, size);
    let NodeKind::Stack { main, children } = &mut node.kind else {
        return 0.0;
    };
    let main = *main;
    rebase(children, main, main.pick(size));

    // Clamp so neither neighbor drops below the floor — but never *force*
    // growth on a panel already below it (a tiny window can squeeze panels
    // under the floor; the splitter then only moves the boundary away).
    let low_floor = drag_floor(&children[after], main, min_sizes);
    let high_floor = drag_floor(&children[after + 1], main, min_sizes);
    let low = (low_floor - children[after].basis).min(0.0);
    let high = (children[after + 1].basis - high_floor).max(0.0);
    let applied = delta.clamp(low, high);
    children[after].basis += applied;
    children[after + 1].basis -= applied;
    applied
}

/// Walks `path` down from `root`, replaying `solve`'s distribution: the node
/// at the path plus the size it occupies when the root occupies `size` — how
/// every structural edit learns its site's current extent without solving
/// the whole tree.
fn walk_to<'a>(root: &'a mut Node, path: &[usize], mut size: Vec2) -> (&'a mut Node, Vec2) {
    let mut node = root;
    for &step in path {
        size = child_size(node, size, step);
        let NodeKind::Stack { children, .. } = &mut node.kind else {
            unreachable!("a tree path steps through stacks only");
        };
        node = &mut children[step];
    }
    (node, size)
}

/// Rewrites every child's basis to its effective pixel size when the stack
/// occupies `main_extent` (`flex_scale` becomes 1 there) — solve-neutral at
/// this extent, and the starting point for any boundary edit.
fn rebase(children: &mut [Node], main: Axis, main_extent: f32) {
    let scale = flex_scale(children, main, main_extent);
    for child in children.iter_mut() {
        child.basis = effective_main(child, main, scale);
    }
}

/// The share of the anchor's extent a docked panel takes: the request clamped
/// so both sides keep the splitter floor when the extent allows it, half the
/// extent otherwise (a tiny anchor splits evenly rather than refuse).
fn dock_share(extent: f32, requested: Option<f32>) -> f32 {
    if extent >= 2.0 * SPLITTER_MIN_PANEL {
        requested
            .unwrap_or(extent / 2.0)
            .clamp(SPLITTER_MIN_PANEL, extent - SPLITTER_MIN_PANEL)
    } else {
        extent / 2.0
    }
}

/// Docks a new leaf `panel` beside leaf `anchor` along `axis` (root tree occupying
/// `size`): if the anchor's parent stack already runs along `axis` the panel joins
/// it as a sibling (no needless nesting), else the anchor is wrapped in a new
/// stack. The panel takes [`dock_share`] of the anchor's extent (`px` is the
/// request), carved from the anchor alone (the parent is rebased first). `retain`
/// pins the share across resizes; the new boundary is draggable with splitter `id`.
#[expect(
    clippy::too_many_arguments,
    reason = "the flattened Dock descriptor plus the mutation site"
)]
pub(crate) fn insert_beside(
    root: &mut Node,
    panel: &str,
    anchor: &str,
    axis: Axis,
    before: bool,
    px: Option<f32>,
    retain: bool,
    id: usize,
    size: Vec2,
) -> Result<(), String> {
    let mut path = Vec::new();
    if !leaf_path(root, anchor, &mut path) {
        return Err(format!("dock anchor `{anchor}` is not a grid panel"));
    }

    // Whether the anchor's parent stack already runs along the dock axis.
    let joins_parent = !path.is_empty() && {
        let mut node = &*root;
        for &step in &path[..path.len() - 1] {
            let NodeKind::Stack { children, .. } = &node.kind else {
                unreachable!("a leaf path steps through stacks only");
            };
            node = &children[step];
        }
        matches!(&node.kind, NodeKind::Stack { main, .. } if *main == axis)
    };

    // Walk to the mutation site (the parent when joining it, the leaf when
    // wrapping), learning its current extent.
    let depth = if joins_parent {
        path.len() - 1
    } else {
        path.len()
    };
    let (node, extent) = walk_to(root, &path[..depth], size);

    let make_panel = |share: f32| {
        let mut leaf = Node::leaf(panel.to_string());
        leaf.basis = share;
        if retain {
            match axis {
                Axis::Horizontal => {
                    leaf.size.x = share;
                    leaf.retain_width = true;
                }
                Axis::Vertical => {
                    leaf.size.y = share;
                    leaf.retain_height = true;
                }
            }
        }
        leaf
    };

    if joins_parent {
        let NodeKind::Stack { main, children } = &mut node.kind else {
            unreachable!("joins_parent saw a stack here");
        };
        let main = *main;
        rebase(children, main, main.pick(extent));

        let anchor_index = *path.last().expect("joins_parent implies a parent");
        let share = dock_share(children[anchor_index].basis, px);
        children[anchor_index].basis -= share;
        let mut leaf = make_panel(share);
        if before {
            // The new boundary is new|anchor, marked on the new panel.
            leaf.splitter_after = Some(id);
            children.insert(anchor_index, leaf);
        } else {
            // The anchor's old mark named the anchor|next boundary, which is
            // now new|next: it travels to the new panel, and the anchor gets
            // the fresh anchor|new mark.
            leaf.splitter_after = children[anchor_index].splitter_after.take();
            children[anchor_index].splitter_after = Some(id);
            children.insert(anchor_index + 1, leaf);
        }
    } else {
        // Wrap the anchor leaf in a new stack occupying its slot: the slot's
        // constraints, basis, and boundary mark belong to the *position*, so
        // they move to the wrapper.
        let inner_extent = axis.pick(extent);
        let share = dock_share(inner_extent, px);

        let mut anchor_node = std::mem::replace(node, Node::stack(axis, Vec::new()));
        node.size = anchor_node.size;
        node.retain_width = anchor_node.retain_width;
        node.retain_height = anchor_node.retain_height;
        node.basis = anchor_node.basis;
        node.splitter_after = anchor_node.splitter_after.take();

        // Inside the wrapper the anchor no longer owns the dock axis alone:
        // its explicit size there would fight the new panel's share.
        match axis {
            Axis::Horizontal => {
                anchor_node.size.x = 0.0;
                anchor_node.retain_width = false;
            }
            Axis::Vertical => {
                anchor_node.size.y = 0.0;
                anchor_node.retain_height = false;
            }
        }
        anchor_node.basis = (inner_extent - share).max(0.0);

        let mut leaf = make_panel(share);
        let NodeKind::Stack { children, .. } = &mut node.kind else {
            unreachable!("the wrapper was just built as a stack");
        };
        if before {
            leaf.splitter_after = Some(id);
            children.push(leaf);
            children.push(anchor_node);
        } else {
            anchor_node.splitter_after = Some(id);
            children.push(anchor_node);
            children.push(leaf);
        }
    }
    Ok(())
}

/// Removes the leaf named `name` from the tree. The freed space heals by
/// itself (`flex_scale` redistributes at the next solve); a stack left with
/// one child collapses into it, the survivor inheriting the slot — the
/// collapsed stack's basis and boundary mark, plus its constraints where the
/// survivor has none of its own. Returns whether the leaf was found (the
/// root leaf cannot be removed from here — the caller guards "last panel").
pub(crate) fn remove_leaf(node: &mut Node, name: &str) -> bool {
    let NodeKind::Stack { children, .. } = &mut node.kind else {
        return false;
    };
    let direct = children
        .iter()
        .position(|child| matches!(&child.kind, NodeKind::Panel(panel) if panel == name));
    if let Some(index) = direct {
        children.remove(index);
        if children.len() == 1 {
            let mut survivor = children.pop().expect("one child checked");
            survivor.basis = node.basis;
            survivor.splitter_after = node.splitter_after;
            if survivor.size.x == 0.0 {
                survivor.size.x = node.size.x;
                survivor.retain_width = node.retain_width;
            }
            if survivor.size.y == 0.0 {
                survivor.size.y = node.size.y;
                survivor.retain_height = node.retain_height;
            }
            *node = survivor;
        }
        return true;
    }
    for child in children.iter_mut() {
        if remove_leaf(child, name) {
            // The child may have collapsed into a leaf; nothing else to fix
            // here — dangling boundary marks are cleared by the next
            // `collect_splitters` pass.
            return true;
        }
    }
    false
}

fn make_rect(
    main: Axis,
    main_start: f32,
    cross_start: f32,
    main_size: f32,
    cross_size: f32,
) -> Rect {
    match main {
        Axis::Horizontal => Rect::new(main_start, cross_start, main_size, cross_size),
        Axis::Vertical => Rect::new(cross_start, main_start, cross_size, main_size),
    }
}

fn drag_floor(node: &Node, axis: Axis, min_sizes: &HashMap<String, Vec2>) -> f32 {
    match &node.kind {
        NodeKind::Panel(name) => {
            if let Some(min) = min_sizes.get(name) {
                axis.pick(*min).max(SPLITTER_MIN_PANEL)
            } else {
                SPLITTER_MIN_PANEL
            }
        }
        NodeKind::Stack { main, children } => {
            let main = *main;
            if axis == main {
                let mut sum = 0.0;
                for child in children {
                    sum += drag_floor(child, axis, min_sizes);
                }
                sum.max(SPLITTER_MIN_PANEL)
            } else {
                let mut max: f32 = 0.0;
                for child in children {
                    max = max.max(drag_floor(child, axis, min_sizes));
                }
                max.max(SPLITTER_MIN_PANEL)
            }
        }
    }
}

pub(crate) fn validate_and_assign_ids(
    node: &mut Node,
    next_id: &mut usize,
    names: &mut Vec<String>,
) -> Result<(), String> {
    match &mut node.kind {
        NodeKind::Panel(name) => {
            if names.contains(name) {
                return Err(format!("duplicate panel `{name}` in the layout tree"));
            }
            names.push(name.clone());
        }
        NodeKind::Stack { children, .. } => {
            for child in children {
                validate_and_assign_ids(child, next_id, names)?;
            }
        }
    }
    if node.splitter_after == Some(usize::MAX) {
        node.splitter_after = Some(*next_id);
        *next_id += 1;
    }
    Ok(())
}
