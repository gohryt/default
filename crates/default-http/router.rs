//! Flat Arena Radix Router for high-performance HTTP routing.
//!
//! Features:
//! - Arena allocation: Nodes are stored in a contiguous `Vec` using `u32` indices,
//!   preventing heap fragmentation and improving cache locality.
//! - Split method trees: Separate route roots for each HTTP method.
//! - Hot route cache: Thread-local FNV-1a cache for static routes.
//! - Zero-copy parameters: Extracting path variables as `&str` references directly
//!   from the request path buffer.

use std::cell::UnsafeCell;

use default_system::System;

use crate::{
    Method,
    server::{Request, ResponseWriter},
};

/// Index of a node inside the arena.
type NodeIdx = u32;

/// Handler type signature. Handles the request via the response writer.
/// `A` is the allocator used for the compact parameter-entry array.
pub type Handler<State, A> = Box<
    dyn for<'exchange, 'request, 'route, 'params, 'writer> Fn(
            &'exchange dyn System,
            &'request mut Request<'exchange>,
            &'params Params<'route, A>,
            &'writer mut ResponseWriter<'exchange>,
            &mut State,
        ) -> crate::Result<()>
        + Send
        + Sync,
    A,
>;

/// Maximum size of the hot route cache (Direct-Mapped).
const CACHE_SIZE: usize = 64;

/// Route construction or parameter-allocation failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum RouterError {
    InvalidPath,
    DuplicateRoute,
    ParameterConflict,
    TooManyNodes,
    AllocationFailed,
}

impl std::fmt::Display for RouterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidPath => "route path must start with '/'",
            Self::DuplicateRoute => "route handler already registered",
            Self::ParameterConflict => "route path parameter conflict",
            Self::TooManyNodes => "router node index overflow",
            Self::AllocationFailed => "router allocation failed",
        })
    }
}

impl std::error::Error for RouterError {}

fn vec_from_slice_in<T: Clone, A: Allocator>(
    slice: &[T],
    allocator: A,
) -> Result<Vec<T, A>, RouterError> {
    let mut vec = Vec::new_in(allocator);
    vec.try_reserve_exact(slice.len())
        .map_err(|_| RouterError::AllocationFailed)?;
    vec.extend_from_slice(slice);
    Ok(vec)
}

/// Simple fast non-cryptographic FNV-1a hash function.
fn fnv1a_hash(s: &str) -> u64 {
    let mut hash = 0xcbf29ce484222325;
    for byte in s.bytes() {
        hash ^= byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

use std::alloc::Allocator;

/// Dynamic path parameters extracted during routing.
#[derive(Debug)]
pub struct Params<'a, A: Allocator> {
    entries: Vec<Param<'a>, A>,
}

#[derive(Debug)]
struct Param<'a> {
    key: &'a str,
    value: &'a str,
}

impl<'a, A: Allocator + Clone> Params<'a, A> {
    fn new_in(alloc: A) -> Self {
        Self {
            entries: Vec::new_in(alloc),
        }
    }

    /// Adds a zero-copy parameter name/value pair.
    ///
    /// The entry array uses this [`Params`]' allocator; `key` borrows the immutable router and
    /// `value` borrows the request path, so neither string is copied per request.
    fn insert(&mut self, key: &'a str, value: &'a str) -> Result<(), RouterError> {
        self.entries
            .try_reserve(1)
            .map_err(|_| RouterError::AllocationFailed)?;
        self.entries.push(Param { key, value });
        Ok(())
    }

    pub fn get(&self, key: &str) -> Option<&'a str> {
        self.entries
            .iter()
            .find(|entry| entry.key == key)
            .map(|entry| entry.value)
    }

    /// Number of captured parameters.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the route captured no parameters.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Captured `(name, value)` pairs in route order.
    pub fn iter(&self) -> impl Iterator<Item = (&'a str, &'a str)> + '_ {
        self.entries.iter().map(|entry| (entry.key, entry.value))
    }

    fn checkpoint(&self) -> usize {
        self.entries.len()
    }

    fn rollback(&mut self, checkpoint: usize) {
        self.entries.truncate(checkpoint);
    }
}

/// A cache entry for static hot routes.
struct HotRoute<A: Allocator> {
    method: Method,
    hash: u64,
    path: Vec<u8, A>,
    node_idx: NodeIdx,
}

/// A node in the Radix Tree.
struct Node<T, A: Allocator> {
    /// Static prefix of this node.
    prefix: Vec<u8, A>,

    /// Is this a dynamic parameter segment (e.g. `:id`).
    is_wildcard: bool,

    /// Parameter name if `is_wildcard` is true.
    param_name: Option<Vec<u8, A>>,

    /// Indices of child nodes.
    children: Vec<NodeIdx, A>,

    /// Cache of the first byte of each child prefix to optimize branch selection.
    child_bytes: Vec<u8, A>,

    /// HTTP route handler or associated target value `T`.
    handler: Option<T>,
}

enum InsertUndo<A: Allocator> {
    Link {
        parent: NodeIdx,
        children_len: usize,
        child_bytes_len: usize,
    },
    Split {
        parent: NodeIdx,
        split: NodeIdx,
        old_prefix: Vec<u8, A>,
    },
}

impl<T, A: Allocator + Clone> Node<T, A> {
    fn new_in(prefix: Vec<u8, A>, alloc: A) -> Self {
        Self {
            prefix,
            is_wildcard: false,
            param_name: None,
            children: Vec::new_in(alloc.clone()),
            child_bytes: Vec::new_in(alloc),
            handler: None,
        }
    }

    fn new_wildcard_in(param_name: Vec<u8, A>, alloc: A) -> Self {
        Self {
            prefix: Vec::new_in(alloc.clone()),
            is_wildcard: true,
            param_name: Some(param_name),
            children: Vec::new_in(alloc.clone()),
            child_bytes: Vec::new_in(alloc),
            handler: None,
        }
    }
}

/// High-performance router implementing Flat Arena Radix Tree.
///
/// `A` is required (no silent default allocator). `T` defaults to [`Handler`] over the
/// same `A` so path-param storage matches the handler signature.
pub struct Router<State, A: Allocator, T = Handler<State, A>> {
    nodes: Vec<Node<T, A>, A>,
    roots: [Option<NodeIdx>; 8],
    hot_cache: Vec<UnsafeCell<Option<HotRoute<A>>>, A>,
    allocator: A,
    _marker: std::marker::PhantomData<State>,
}

impl<State, A: Allocator + Clone, T> Router<State, A, T> {
    pub fn new_in(allocator: A) -> Result<Self, RouterError> {
        let mut hot_cache = Vec::new_in(allocator.clone());
        hot_cache
            .try_reserve_exact(CACHE_SIZE)
            .map_err(|_| RouterError::AllocationFailed)?;
        for _ in 0..CACHE_SIZE {
            hot_cache.push(UnsafeCell::new(None));
        }

        Ok(Self {
            nodes: Vec::new_in(allocator.clone()),
            roots: [None; 8],
            hot_cache,
            allocator,
            _marker: std::marker::PhantomData,
        })
    }

    fn push_node(&mut self, node: Node<T, A>) -> Result<NodeIdx, RouterError> {
        let index = u32::try_from(self.nodes.len()).map_err(|_| RouterError::TooManyNodes)?;
        self.nodes
            .try_reserve(1)
            .map_err(|_| RouterError::AllocationFailed)?;
        self.nodes.push(node);
        Ok(index)
    }

    fn reserve_child(&mut self, parent: NodeIdx) -> Result<(), RouterError> {
        let parent = &mut self.nodes[parent as usize];
        parent
            .children
            .try_reserve(1)
            .map_err(|_| RouterError::AllocationFailed)?;
        parent
            .child_bytes
            .try_reserve(1)
            .map_err(|_| RouterError::AllocationFailed)?;
        Ok(())
    }

    fn link_reserved_child(&mut self, parent: NodeIdx, child: NodeIdx, byte: u8) {
        let parent = &mut self.nodes[parent as usize];
        parent.children.push(child);
        parent.child_bytes.push(byte);
    }

    #[cfg(test)]
    fn push_and_link_child(
        &mut self,
        parent: NodeIdx,
        node: Node<T, A>,
        byte: u8,
    ) -> Result<NodeIdx, RouterError> {
        self.reserve_child(parent)?;
        let child = self.push_node(node)?;
        self.link_reserved_child(parent, child, byte);
        Ok(child)
    }

    fn push_and_link_child_logged(
        &mut self,
        parent: NodeIdx,
        node: Node<T, A>,
        byte: u8,
        undo: &mut Vec<InsertUndo<A>, A>,
    ) -> Result<NodeIdx, RouterError> {
        undo.try_reserve(1)
            .map_err(|_| RouterError::AllocationFailed)?;
        self.reserve_child(parent)?;
        let child = self.push_node(node)?;
        undo.push(InsertUndo::Link {
            parent,
            children_len: self.nodes[parent as usize].children.len(),
            child_bytes_len: self.nodes[parent as usize].child_bytes.len(),
        });
        self.link_reserved_child(parent, child, byte);
        Ok(child)
    }

    fn rollback_insert(
        &mut self,
        mut undo: Vec<InsertUndo<A>, A>,
        initial_nodes_len: usize,
        initial_roots: [Option<NodeIdx>; 8],
    ) {
        while let Some(operation) = undo.pop() {
            match operation {
                InsertUndo::Link {
                    parent,
                    children_len,
                    child_bytes_len,
                } => {
                    let parent = &mut self.nodes[parent as usize];
                    parent.children.truncate(children_len);
                    parent.child_bytes.truncate(child_bytes_len);
                }
                InsertUndo::Split {
                    parent,
                    split,
                    old_prefix,
                } => {
                    let (children, child_bytes, handler) = {
                        let split = &mut self.nodes[split as usize];
                        (
                            std::mem::replace(
                                &mut split.children,
                                Vec::new_in(self.allocator.clone()),
                            ),
                            std::mem::replace(
                                &mut split.child_bytes,
                                Vec::new_in(self.allocator.clone()),
                            ),
                            split.handler.take(),
                        )
                    };
                    let parent = &mut self.nodes[parent as usize];
                    parent.prefix = old_prefix;
                    parent.children = children;
                    parent.child_bytes = child_bytes;
                    parent.handler = handler;
                }
            }
        }
        self.nodes.truncate(initial_nodes_len);
        self.roots = initial_roots;
    }

    fn clear_hot_cache(&mut self) {
        for slot in &mut self.hot_cache {
            *slot.get_mut() = None;
        }
    }

    /// Map HTTP Method to root index.
    fn method_idx(method: Method) -> usize {
        match method {
            Method::Get => 0,
            Method::Post => 1,
            Method::Put => 2,
            Method::Delete => 3,
            Method::Head => 4,
            Method::Patch => 5,
            Method::Options => 6,
            Method::Query => 7,
        }
    }

    /// Registers a route path with a handler/target.
    pub fn insert(&mut self, method: Method, path: &str, handler: T) -> Result<(), RouterError> {
        if path.is_empty() || !path.starts_with('/') {
            return Err(RouterError::InvalidPath);
        }

        let root_slot = Self::method_idx(method);
        let segments = parse_segments(path, self.allocator.clone())?;
        let undo_capacity = segments
            .len()
            .checked_mul(2)
            .and_then(|capacity| capacity.checked_add(1))
            .ok_or(RouterError::AllocationFailed)?;
        let mut undo = Vec::new_in(self.allocator.clone());
        undo.try_reserve_exact(undo_capacity)
            .map_err(|_| RouterError::AllocationFailed)?;
        let initial_nodes_len = self.nodes.len();
        let initial_roots = self.roots;

        let current_idx = match self.roots[root_slot] {
            Some(idx) => idx,
            None => {
                // Initialize method root
                let prefix = vec_from_slice_in(b"/", self.allocator.clone())?;
                let root_node = Node::new_in(prefix, self.allocator.clone());
                let idx = self.push_node(root_node)?;
                self.roots[root_slot] = Some(idx);
                idx
            }
        };

        let result = self.insert_segments(current_idx, &segments, 0, handler, &mut undo);
        if result.is_err() {
            self.rollback_insert(undo, initial_nodes_len, initial_roots);
        } else {
            // A radix split may move an existing handler to a new node. Registration is cold,
            // so eagerly clearing all 64 direct-mapped entries is both simple and cheaper than
            // adding generation checks to every lookup.
            self.clear_hot_cache();
        }
        result
    }

    fn insert_segments(
        &mut self,
        node_idx: NodeIdx,
        segments: &[Segment<A>],
        seg_idx: usize,
        handler: T,
        undo: &mut Vec<InsertUndo<A>, A>,
    ) -> Result<(), RouterError> {
        if seg_idx >= segments.len() {
            // Reached the end, assign the handler
            if self.nodes[node_idx as usize].handler.is_some() {
                return Err(RouterError::DuplicateRoute);
            }
            self.nodes[node_idx as usize].handler = Some(handler);
            return Ok(());
        }

        let segment = &segments[seg_idx];
        match segment {
            Segment::Param(param_name) => {
                // Check if we can route to an existing wildcard child
                let mut wildcard_child = None;
                for &child_idx in &self.nodes[node_idx as usize].children {
                    if self.nodes[child_idx as usize].is_wildcard {
                        wildcard_child = Some(child_idx);
                        break;
                    }
                }

                let next_idx = match wildcard_child {
                    Some(child_idx) => {
                        let child = &self.nodes[child_idx as usize];
                        if child.param_name.as_ref() != Some(param_name) {
                            return Err(RouterError::ParameterConflict);
                        }
                        child_idx
                    }
                    None => {
                        // Create a new wildcard node
                        let param_name = vec_from_slice_in(param_name, self.allocator.clone())?;
                        let new_node = Node::new_wildcard_in(param_name, self.allocator.clone());
                        self.push_and_link_child_logged(node_idx, new_node, b':', undo)?
                    }
                };

                self.insert_segments(next_idx, segments, seg_idx + 1, handler, undo)
            }
            Segment::Static(static_str) => {
                // Determine insertion in static prefix node
                let current_prefix = vec_from_slice_in(
                    &self.nodes[node_idx as usize].prefix,
                    self.allocator.clone(),
                )?;
                let common_len = common_prefix_len(&current_prefix, static_str);

                if common_len < current_prefix.len() {
                    // Split the current node
                    let left_prefix =
                        vec_from_slice_in(&current_prefix[..common_len], self.allocator.clone())?;
                    let right_prefix =
                        vec_from_slice_in(&current_prefix[common_len..], self.allocator.clone())?;
                    let split_first_byte = right_prefix[0];

                    self.nodes
                        .try_reserve(1)
                        .map_err(|_| RouterError::AllocationFailed)?;
                    let mut new_parent_children = Vec::new_in(self.allocator.clone());
                    new_parent_children
                        .try_reserve_exact(1)
                        .map_err(|_| RouterError::AllocationFailed)?;
                    let mut new_parent_child_bytes = Vec::new_in(self.allocator.clone());
                    new_parent_child_bytes
                        .try_reserve_exact(1)
                        .map_err(|_| RouterError::AllocationFailed)?;

                    let split_idx =
                        u32::try_from(self.nodes.len()).map_err(|_| RouterError::TooManyNodes)?;
                    undo.try_reserve(1)
                        .map_err(|_| RouterError::AllocationFailed)?;
                    undo.push(InsertUndo::Split {
                        parent: node_idx,
                        split: split_idx,
                        old_prefix: current_prefix,
                    });

                    // Create split child node holding the original node's state
                    let mut split_node = Node::new_in(right_prefix, self.allocator.clone());
                    split_node.children = std::mem::replace(
                        &mut self.nodes[node_idx as usize].children,
                        new_parent_children,
                    );
                    split_node.child_bytes = std::mem::replace(
                        &mut self.nodes[node_idx as usize].child_bytes,
                        new_parent_child_bytes,
                    );
                    split_node.handler = self.nodes[node_idx as usize].handler.take();

                    // Capacity and the u32 index were checked before the first mutation.
                    self.nodes.push(split_node);

                    // Update parent prefix and link to split node
                    let parent = &mut self.nodes[node_idx as usize];
                    parent.prefix = left_prefix;
                    parent.children.push(split_idx);
                    parent.child_bytes.push(split_first_byte);
                }

                // If there's remaining static string to match
                if common_len < static_str.len() {
                    let suffix = &static_str[common_len..];
                    let first_byte = suffix[0];

                    // Look for existing child matching the first byte
                    let mut matched_child = None;
                    for (i, &child_idx) in self.nodes[node_idx as usize].children.iter().enumerate()
                    {
                        if self.nodes[node_idx as usize].child_bytes[i] == first_byte {
                            matched_child = Some(child_idx);
                            break;
                        }
                    }

                    match matched_child {
                        Some(child_idx) => {
                            // Replace this segment with the suffix and recurse
                            let mut updated_segments =
                                clone_segments_in(segments, self.allocator.clone())?;
                            let suffix_vec = vec_from_slice_in(suffix, self.allocator.clone())?;
                            updated_segments[seg_idx] = Segment::Static(suffix_vec);
                            self.insert_segments(
                                child_idx,
                                &updated_segments,
                                seg_idx,
                                handler,
                                undo,
                            )
                        }
                        None => {
                            // Create a new static node for the suffix
                            let suffix_vec = vec_from_slice_in(suffix, self.allocator.clone())?;
                            let new_node = Node::new_in(suffix_vec, self.allocator.clone());
                            let new_idx = self
                                .push_and_link_child_logged(node_idx, new_node, first_byte, undo)?;

                            self.insert_segments(new_idx, segments, seg_idx + 1, handler, undo)
                        }
                    }
                } else {
                    // Static segment matches node prefix exactly, proceed to next segment
                    self.insert_segments(node_idx, segments, seg_idx + 1, handler, undo)
                }
            }
        }
    }

    /// Matches a request path; path-param keys use `params_allocator`
    /// (values are zero-copy borrows of `path`).
    pub fn match_route_in<'a, A2: Allocator + Clone>(
        &'a self,
        method: Method,
        path: &'a str,
        params_allocator: A2,
    ) -> Result<Option<(&'a T, Params<'a, A2>)>, RouterError> {
        let root_slot = Self::method_idx(method);
        let Some(root_idx) = self.roots[root_slot] else {
            return Ok(None);
        };

        // 1. Check hot cache for static paths (only if no parameters are expected)
        let hash = fnv1a_hash(path);
        let cache_idx = (hash % CACHE_SIZE as u64) as usize;
        unsafe {
            if let Some(ref entry) = *self.hot_cache[cache_idx].get()
                && entry.method == method
                && entry.hash == hash
                && entry.path == path.as_bytes()
                && let Some(ref handler) = self.nodes[entry.node_idx as usize].handler
            {
                return Ok(Some((handler, Params::new_in(params_allocator))));
            }
        }

        // 2. Fall back to traversing the Radix tree
        let mut params = Params::new_in(params_allocator);
        if let Some(node_idx) = self.find_match(root_idx, path, &mut params)? {
            let node = &self.nodes[node_idx as usize];
            if let Some(ref handler) = node.handler {
                // If route contains no wildcard segments, cache it as a static hot route
                if params.entries.is_empty() {
                    let mut path_vec = Vec::new_in(self.allocator.clone());
                    if path_vec.try_reserve_exact(path.len()).is_ok() {
                        path_vec.extend_from_slice(path.as_bytes());
                        let entry = HotRoute {
                            method,
                            hash,
                            path: path_vec,
                            node_idx,
                        };
                        unsafe {
                            let cache_ref = &mut *self.hot_cache[cache_idx].get();
                            *cache_ref = Some(entry);
                        }
                    }
                }
                return Ok(Some((handler, params)));
            }
        }

        Ok(None)
    }

    /// Matches a path allocating param keys on the router's own allocator.
    pub fn match_route<'a>(
        &'a self,
        method: Method,
        path: &'a str,
    ) -> Result<Option<(&'a T, Params<'a, A>)>, RouterError> {
        self.match_route_in(method, path, self.allocator.clone())
    }

    /// Like [`Self::match_route`], but returns only the handler — no `Params` construction.
    /// Prefer this for static routes (or when path params are unused) to avoid even the
    /// empty-`Vec` + allocator-clone work on the hot path. Wildcard routes that would
    /// capture params are not matched (use [`Self::match_route`] / [`Self::match_route_in`]
    /// instead).
    pub fn match_handler(&self, method: Method, path: &str) -> Option<&T> {
        let root_slot = Self::method_idx(method);
        let root_idx = self.roots[root_slot]?;

        let hash = fnv1a_hash(path);
        let cache_idx = (hash % CACHE_SIZE as u64) as usize;
        unsafe {
            if let Some(ref entry) = *self.hot_cache[cache_idx].get()
                && entry.method == method
                && entry.hash == hash
                && entry.path == path.as_bytes()
                && let Some(ref handler) = self.nodes[entry.node_idx as usize].handler
            {
                return Some(handler);
            }
        }

        let node_idx = self.find_match_static(root_idx, path)?;
        let node = &self.nodes[node_idx as usize];
        let handler = node.handler.as_ref()?;
        // Populate hot cache for static routes (same as match_route_in).
        let mut path_vec = Vec::new_in(self.allocator.clone());
        if path_vec.try_reserve_exact(path.len()).is_ok() {
            path_vec.extend_from_slice(path.as_bytes());
            let entry = HotRoute {
                method,
                hash,
                path: path_vec,
                node_idx,
            };
            unsafe {
                let cache_ref = &mut *self.hot_cache[cache_idx].get();
                *cache_ref = Some(entry);
            }
        }
        Some(handler)
    }

    /// Static-only tree walk (mirrors [`find_match`] but skips wildcard children).
    fn find_match_static(&self, node_idx: NodeIdx, path: &str) -> Option<NodeIdx> {
        let node = &self.nodes[node_idx as usize];
        if node.is_wildcard {
            return None;
        }

        let prefix = &node.prefix;
        if !path.as_bytes().starts_with(prefix) {
            return None;
        }

        let remaining_path = &path[prefix.len()..];
        if remaining_path.is_empty() {
            return node.handler.is_some().then_some(node_idx);
        }

        let first_byte = remaining_path.as_bytes().first()?;
        for (i, &child_idx) in node.children.iter().enumerate() {
            let child_byte = node.child_bytes[i];
            // Skip wildcard children (`:`) — those need params extraction.
            if child_byte == b':' {
                continue;
            }
            if child_byte == *first_byte
                && let Some(matched) = self.find_match_static(child_idx, remaining_path)
            {
                return Some(matched);
            }
        }
        None
    }

    fn find_match<'a, A2: Allocator + Clone>(
        &'a self,
        node_idx: NodeIdx,
        path: &'a str,
        params: &mut Params<'a, A2>,
    ) -> Result<Option<NodeIdx>, RouterError> {
        let node = &self.nodes[node_idx as usize];

        if node.is_wildcard {
            let wildcard_checkpoint = params.checkpoint();
            // Match parameter until next '/'
            let param_end = path.find('/').unwrap_or(path.len());
            if param_end == 0 {
                return Ok(None);
            }
            let param_value = &path[..param_end];
            let remaining_path = &path[param_end..];

            let param_name = node
                .param_name
                .as_deref()
                .and_then(|name| std::str::from_utf8(name).ok())
                .ok_or(RouterError::InvalidPath)?;
            params.insert(param_name, param_value)?;

            if remaining_path.is_empty() && node.handler.is_some() {
                return Ok(Some(node_idx));
            }

            // Recurse into children with remaining path
            for &child_idx in &node.children {
                let branch_checkpoint = params.checkpoint();
                match self.find_match(child_idx, remaining_path, params)? {
                    Some(matched) => return Ok(Some(matched)),
                    None => params.rollback(branch_checkpoint),
                }
            }
            params.rollback(wildcard_checkpoint);
            return Ok(None);
        }

        // Static node matching
        let prefix = &node.prefix;
        if !path.as_bytes().starts_with(prefix) {
            return Ok(None);
        }

        let remaining_path = &path[prefix.len()..];
        if remaining_path.is_empty() && node.handler.is_some() {
            return Ok(Some(node_idx));
        }

        // Branching using first byte lookup
        let Some(first_byte) = remaining_path.as_bytes().first() else {
            return Ok(None);
        };
        // Static routes have deterministic precedence over wildcard routes, independent
        // of registration order. Each candidate is speculative: a failed descendant must
        // not leak captured parameters into the next branch.
        for wildcard_pass in [false, true] {
            for (i, &child_idx) in node.children.iter().enumerate() {
                let child_byte = node.child_bytes[i];
                let candidate = if wildcard_pass {
                    child_byte == b':'
                } else {
                    child_byte == *first_byte
                };
                if !candidate {
                    continue;
                }

                let branch_checkpoint = params.checkpoint();
                match self.find_match(child_idx, remaining_path, params)? {
                    Some(matched) => return Ok(Some(matched)),
                    None => params.rollback(branch_checkpoint),
                }
            }
        }

        Ok(None)
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Segment<A: Allocator> {
    Static(Vec<u8, A>),
    Param(Vec<u8, A>),
}

fn clone_segments_in<A: Allocator + Clone>(
    segments: &[Segment<A>],
    alloc: A,
) -> Result<Vec<Segment<A>, A>, RouterError> {
    let mut cloned = Vec::new_in(alloc.clone());
    cloned
        .try_reserve_exact(segments.len())
        .map_err(|_| RouterError::AllocationFailed)?;
    for segment in segments {
        cloned.push(match segment {
            Segment::Static(bytes) => Segment::Static(vec_from_slice_in(bytes, alloc.clone())?),
            Segment::Param(bytes) => Segment::Param(vec_from_slice_in(bytes, alloc.clone())?),
        });
    }
    Ok(cloned)
}

fn parse_segments<A: Allocator + Clone>(
    path: &str,
    alloc: A,
) -> Result<Vec<Segment<A>, A>, RouterError> {
    let mut segments = Vec::new_in(alloc.clone());
    let segment_capacity = path
        .bytes()
        .filter(|&byte| byte == b':')
        .count()
        .checked_mul(2)
        .and_then(|count| count.checked_add(1))
        .ok_or(RouterError::AllocationFailed)?;
    segments
        .try_reserve(segment_capacity)
        .map_err(|_| RouterError::AllocationFailed)?;

    let bytes = path.as_bytes();
    let mut static_start = 0usize;
    let mut cursor = 0usize;
    while cursor < bytes.len() {
        if bytes[cursor] != b':' || cursor == 0 || bytes[cursor - 1] != b'/' {
            cursor += 1;
            continue;
        }

        if static_start < cursor {
            segments.push(Segment::Static(vec_from_slice_in(
                &bytes[static_start..cursor],
                alloc.clone(),
            )?));
        }
        let param_start = cursor + 1;
        cursor = param_start;
        while cursor < bytes.len() && bytes[cursor] != b'/' {
            cursor += 1;
        }
        if param_start == cursor {
            return Err(RouterError::InvalidPath);
        }
        segments.push(Segment::Param(vec_from_slice_in(
            &bytes[param_start..cursor],
            alloc.clone(),
        )?));
        static_start = cursor;
    }

    if static_start < bytes.len() {
        segments.push(Segment::Static(vec_from_slice_in(
            &bytes[static_start..],
            alloc,
        )?));
    }

    Ok(segments)
}

fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

#[cfg(test)]
#[path = "router_test.rs"]
mod router_test;
