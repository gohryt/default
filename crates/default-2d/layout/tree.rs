//! Combinator authoring: [`col`]/[`row`] nest stacks, [`panel`] names a leaf,
//! [`split`] marks a draggable boundary. Builds the grid `Node` tree directly.

use default_draw::Vec2;

use crate::layout::grid::{Axis, Node};

/// An item in a layout builder sequence — either a node or a splitter boundary.
pub enum LayoutItem {
    Node(Node),
    Split,
}

impl From<Node> for LayoutItem {
    fn from(node: Node) -> Self {
        LayoutItem::Node(node)
    }
}

/// A vertical stack: children top to bottom.
pub fn col(children: impl IntoIterator<Item = LayoutItem>) -> LayoutItem {
    LayoutItem::Node(build_stack(Axis::Vertical, children))
}

/// A horizontal stack: children left to right.
pub fn row(children: impl IntoIterator<Item = LayoutItem>) -> LayoutItem {
    LayoutItem::Node(build_stack(Axis::Horizontal, children))
}

/// A named panel leaf.
pub fn panel(name: impl Into<String>) -> LayoutItem {
    LayoutItem::Node(Node::leaf(name.into()))
}

/// A draggable boundary between the two neighboring children of a `col`/`row`.
pub fn split() -> LayoutItem {
    LayoutItem::Split
}

fn build_stack(main: Axis, items: impl IntoIterator<Item = LayoutItem>) -> Node {
    let mut children: Vec<Node> = Vec::new();
    let mut pending_split = false;
    for item in items {
        match item {
            LayoutItem::Split => {
                if children.is_empty() || pending_split {
                    panic!("split() must sit between two children of a col()/row()");
                }
                pending_split = true;
            }
            LayoutItem::Node(child) => {
                children.push(child);
                if pending_split {
                    let index = children.len() - 2;
                    // usize::MAX acts as a marker for a tree-authored splitter.
                    // Layout::build will assign it a real ID.
                    children[index].splitter_after = Some(usize::MAX);
                    pending_split = false;
                }
            }
        }
    }
    if pending_split {
        panic!("split() must sit between two children of a col()/row()");
    }
    if children.is_empty() {
        panic!("a col()/row() must have at least one child");
    }
    Node::stack(main, children)
}

impl LayoutItem {
    pub fn width(mut self, px: f32) -> Self {
        if let LayoutItem::Node(ref mut n) = self {
            n.size.x = px;
        } else {
            panic!("Cannot size a split");
        }
        self
    }
    pub fn height(mut self, px: f32) -> Self {
        if let LayoutItem::Node(ref mut n) = self {
            n.size.y = px;
        } else {
            panic!("Cannot size a split");
        }
        self
    }
    pub fn size(mut self, width: f32, height: f32) -> Self {
        if let LayoutItem::Node(ref mut n) = self {
            n.size = Vec2::new(width, height);
        } else {
            panic!("Cannot size a split");
        }
        self
    }
    pub fn fixed_width(mut self, px: f32) -> Self {
        if let LayoutItem::Node(ref mut n) = self {
            n.size.x = px;
            n.retain_width = true;
        } else {
            panic!("Cannot size a split");
        }
        self
    }
    pub fn fixed_height(mut self, px: f32) -> Self {
        if let LayoutItem::Node(ref mut n) = self {
            n.size.y = px;
            n.retain_height = true;
        } else {
            panic!("Cannot size a split");
        }
        self
    }

    pub fn into_node(self) -> Node {
        match self {
            LayoutItem::Node(n) => n,
            LayoutItem::Split => panic!("Cannot use a split as the root layout node"),
        }
    }
}
