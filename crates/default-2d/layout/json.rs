//! JSON authoring for [`Layout`] — the `template`/`resize`/`on.window.resize`/
//! `floating` form into the same model the Rust builder produces. `floating` is
//! an **array** (not a map) because declaration order is the back-to-front
//! z-order, which a map's unspecified iteration order would lose:
//!
//! ```json
//! "floating": [ { "name": "hud", "right": 10, "bottom": 10, "width": 200, "height": 60 } ]
//! ```

use std::collections::HashMap;

use anyhow::{Context, Result};
use default_draw::Vec2;
use serde::Deserialize;

use crate::layout::{Edges, Layout, grid::PanelConstraint};

#[derive(Deserialize)]
struct LayoutJson {
    template: Vec<Vec<String>>,
    #[serde(default)]
    resize: HashMap<String, AxisSizes>,
    #[serde(default)]
    on: Option<OnJson>,
    #[serde(default)]
    floating: Vec<EdgesJson>,
    /// Draggable boundaries, each named by the pair of panels it separates —
    /// `"splitters": [["sidebar", "main"]]` — exactly [`Builder::splitter`].
    ///
    /// [`Builder::splitter`]: crate::layout::Builder::splitter
    #[serde(default)]
    splitters: Vec<(String, String)>,
}

#[derive(Deserialize)]
struct AxisSizes {
    /// `0.0` (the default) means "unset" — the same flexible sentinel
    /// `PanelConstraint::size` uses.
    #[serde(default)]
    x: f32,
    #[serde(default)]
    y: f32,
}

#[derive(Deserialize)]
struct OnJson {
    #[serde(default)]
    window: Option<WindowOn>,
}

#[derive(Deserialize)]
struct WindowOn {
    #[serde(default)]
    resize: HashMap<String, AxisRetain>,
}

#[derive(Deserialize)]
struct AxisRetain {
    #[serde(default)]
    x: ResizeBehavior,
    #[serde(default)]
    y: ResizeBehavior,
}

/// How a panel reacts to the window resizing along one axis. `Auto` (the
/// default) lets the panel grow/shrink with the window; `Retain` keeps its
/// explicit size fixed.
#[derive(Deserialize, Default, Clone, Copy, PartialEq)]
#[serde(rename_all = "lowercase")]
enum ResizeBehavior {
    #[default]
    Auto,
    Retain,
}

#[derive(Deserialize)]
struct EdgesJson {
    /// The floating panel's name. Required (no default): the array carries the
    /// z-order, but each panel still needs an explicit name to key its rect.
    name: String,
    #[serde(default)]
    left: Option<f32>,
    #[serde(default)]
    right: Option<f32>,
    #[serde(default)]
    top: Option<f32>,
    #[serde(default)]
    bottom: Option<f32>,
    #[serde(default)]
    width: Option<f32>,
    #[serde(default)]
    height: Option<f32>,
}

pub(crate) fn parse(source: &str) -> Result<Layout> {
    let json: LayoutJson = serde_json::from_str(source).context("invalid layout JSON")?;

    let mut constraints: HashMap<String, PanelConstraint> = HashMap::new();
    for (name, sizes) in json.resize {
        constraints.entry(name).or_default().size = Vec2::new(sizes.x, sizes.y);
    }
    if let Some(window) = json.on.and_then(|on| on.window) {
        for (name, retain) in window.resize {
            let constraint = constraints.entry(name).or_default();
            constraint.retain_width |= retain.x == ResizeBehavior::Retain;
            constraint.retain_height |= retain.y == ResizeBehavior::Retain;
        }
    }

    // Preserve array order: it is the z-order, and `Layout::build` keeps it.
    let floating = json
        .floating
        .into_iter()
        .map(|edges| {
            (
                edges.name,
                Edges {
                    left: edges.left,
                    right: edges.right,
                    top: edges.top,
                    bottom: edges.bottom,
                    size: Vec2::new(edges.width.unwrap_or(0.0), edges.height.unwrap_or(0.0)),
                },
            )
        })
        .collect();

    Layout::build(json.template, None, constraints, floating, json.splitters)
}
