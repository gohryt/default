//! Tests for the HTTP router (`router`).

use std::{
    alloc::{AllocError, Allocator, Global, Layout},
    cell::Cell,
    ptr::NonNull,
    rc::Rc,
};

use default_memory::{FixedBufferAllocator, Gpa};

use crate::{
    Method,
    router::{CACHE_SIZE, Node, Router, Segment, fnv1a_hash, parse_segments, vec_from_slice_in},
};

#[test]
fn static_routes_match_by_method_and_path() {
    let mut router = Router::<(), Gpa<'static>, &'static str>::new_in(Gpa::process()).unwrap();
    router.insert(Method::Get, "/", "root").unwrap();
    router
        .insert(Method::Get, "/api/v1/status", "status")
        .unwrap();
    router.insert(Method::Post, "/api/v1/data", "data").unwrap();

    // Match GET /
    let (val, params) = router.match_route(Method::Get, "/").unwrap().unwrap();
    assert_eq!(params.get("id"), None);
    assert_eq!(*val, "root");
    assert_eq!(router.match_handler(Method::Get, "/"), Some(&"root"));

    // Match GET /api/v1/status
    let (val, _) = router
        .match_route(Method::Get, "/api/v1/status")
        .unwrap()
        .unwrap();
    assert_eq!(*val, "status");

    // Match POST /api/v1/data
    let (val, _) = router
        .match_route(Method::Post, "/api/v1/data")
        .unwrap()
        .unwrap();
    assert_eq!(*val, "data");
    // Mismatched method
    assert!(
        router
            .match_route(Method::Post, "/api/v1/status")
            .unwrap()
            .is_none()
    );

    // Route not found
    assert!(
        router
            .match_route(Method::Get, "/api/v1/nonexistent")
            .unwrap()
            .is_none()
    );
}

#[test]
fn wildcard_routes_capture_each_named_segment() {
    let mut router = Router::<(), Gpa<'static>, &'static str>::new_in(Gpa::process()).unwrap();
    router.insert(Method::Get, "/users/:id", "user").unwrap();
    router
        .insert(Method::Get, "/users/:id/profile", "profile")
        .unwrap();
    router
        .insert(Method::Get, "/users/:id/photos/:photo_id", "photo")
        .unwrap();

    // Match /users/42
    let (val, params) = router
        .match_route(Method::Get, "/users/42")
        .unwrap()
        .unwrap();
    assert_eq!(params.get("id"), Some("42"));
    assert_eq!(*val, "user");

    // Match /users/42/profile
    let (val, params) = router
        .match_route(Method::Get, "/users/42/profile")
        .unwrap()
        .unwrap();
    assert_eq!(params.get("id"), Some("42"));
    assert_eq!(*val, "profile");

    // Match /users/42/photos/abc
    let (val, params) = router
        .match_route(Method::Get, "/users/42/photos/abc")
        .unwrap()
        .unwrap();
    assert_eq!(params.get("id"), Some("42"));
    assert_eq!(params.get("photo_id"), Some("abc"));
    assert_eq!(params.len(), 2);
    assert!(!params.is_empty());
    assert_eq!(
        params.iter().collect::<Vec<_>>(),
        [("id", "42"), ("photo_id", "abc")]
    );
    assert_eq!(*val, "photo");
}

#[test]
fn static_routes_beat_wildcards_regardless_of_registration_order() {
    for static_first in [false, true] {
        let mut router = Router::<(), Gpa<'static>, &'static str>::new_in(Gpa::process()).unwrap();
        if static_first {
            router.insert(Method::Get, "/users/me", "static").unwrap();
            router
                .insert(Method::Get, "/users/:id", "wildcard")
                .unwrap();
        } else {
            router
                .insert(Method::Get, "/users/:id", "wildcard")
                .unwrap();
            router.insert(Method::Get, "/users/me", "static").unwrap();
        }

        let (handler, params) = router
            .match_route(Method::Get, "/users/me")
            .unwrap()
            .unwrap();
        assert_eq!(*handler, "static");
        assert_eq!(params.get("id"), None);

        let (handler, params) = router
            .match_route(Method::Get, "/users/42")
            .unwrap()
            .unwrap();
        assert_eq!(*handler, "wildcard");
        assert_eq!(params.get("id"), Some("42"));
    }
}

#[test]
fn failed_wildcard_branch_rolls_back_its_parameters() {
    let mut router = Router::<(), Gpa<'static>, &'static str>::new_in(Gpa::process()).unwrap();
    router
        .insert(Method::Get, "/users/:id/profile", "profile")
        .unwrap();
    router
        .insert(Method::Get, "/users/static", "static")
        .unwrap();

    let (handler, params) = router
        .match_route(Method::Get, "/users/static")
        .unwrap()
        .unwrap();
    assert_eq!(*handler, "static");
    assert_eq!(params.get("id"), None);
}

#[test]
fn duplicate_routes_and_conflicting_parameter_names_are_rejected() {
    let mut router = Router::<(), Gpa<'static>, &'static str>::new_in(Gpa::process()).unwrap();
    router.insert(Method::Get, "/users/:id", "1").unwrap();

    // Duplicate route registration should fail
    let res = router.insert(Method::Get, "/users/:id", "2");
    assert!(res.is_err());

    // Parameter name conflict should fail
    let res = router.insert(Method::Get, "/users/:name/profile", "3");
    assert!(res.is_err());
}

#[test]
fn a_successful_static_lookup_populates_and_reuses_the_hot_cache() {
    let mut router = Router::<(), Gpa<'static>, &'static str>::new_in(Gpa::process()).unwrap();
    router.insert(Method::Get, "/static", "static_res").unwrap();

    // 1. Initial lookup (cache miss, populates cache)
    let (val, _) = router.match_route(Method::Get, "/static").unwrap().unwrap();
    assert_eq!(*val, "static_res");

    // Verify cache entry populated
    let hash = fnv1a_hash("/static");
    let cache_idx = (hash % CACHE_SIZE as u64) as usize;
    let cached = unsafe { &*router.hot_cache[cache_idx].get() }
        .as_ref()
        .unwrap();
    assert_eq!(cached.path, "/static".as_bytes());

    // 2. Second lookup (must hit cache)
    let (val, _) = router.match_route(Method::Get, "/static").unwrap().unwrap();
    assert_eq!(*val, "static_res");
}

#[test]
fn inserting_a_prefix_route_cannot_retarget_an_existing_hot_cache_entry() {
    let mut router = Router::<(), Gpa<'static>, &'static str>::new_in(Gpa::process()).unwrap();
    router.insert(Method::Get, "/foo", "foo").unwrap();

    // Populate the direct-mapped cache with the node that currently owns `/foo`.
    assert_eq!(router.match_handler(Method::Get, "/foo"), Some(&"foo"));

    // This insertion splits that node. The old cache entry must not silently
    // point at the newly registered prefix handler after the split.
    router.insert(Method::Get, "/fo", "fo").unwrap();
    assert_eq!(router.match_handler(Method::Get, "/foo"), Some(&"foo"));
    assert_eq!(router.match_handler(Method::Get, "/fo"), Some(&"fo"));
}

#[test]
fn colons_inside_static_segments_are_literal_and_empty_parameters_are_rejected() {
    let mut router = Router::<(), Gpa<'static>, &'static str>::new_in(Gpa::process()).unwrap();
    router
        .insert(Method::Get, "/clock:status", "literal")
        .unwrap();

    assert_eq!(
        router.match_handler(Method::Get, "/clock:status"),
        Some(&"literal")
    );
    assert!(matches!(
        router.insert(Method::Get, "/users/:/profile", "invalid"),
        Err(crate::RouterError::InvalidPath)
    ));

    router
        .insert(Method::Get, "/users/:id/profile", "profile")
        .unwrap();
    assert!(
        router
            .match_route(Method::Get, "/users//profile")
            .unwrap()
            .is_none()
    );
}

#[derive(Clone, Copy)]
struct FailingAllocator;

unsafe impl Allocator for FailingAllocator {
    fn allocate(&self, _layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        Err(AllocError)
    }

    unsafe fn deallocate(&self, _ptr: NonNull<u8>, _layout: Layout) {}
}

#[derive(Clone)]
struct ToggleAllocator(Rc<Cell<bool>>);

unsafe impl Allocator for ToggleAllocator {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        if self.0.get() {
            Err(AllocError)
        } else {
            Global.allocate(layout)
        }
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        unsafe { Global.deallocate(ptr, layout) }
    }
}

#[derive(Clone)]
struct FailOnNthAllocator {
    calls: Rc<Cell<usize>>,
    fail_on: Rc<Cell<Option<usize>>>,
}

unsafe impl Allocator for FailOnNthAllocator {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let call = self.calls.get() + 1;
        self.calls.set(call);
        if self.fail_on.get() == Some(call) {
            self.fail_on.set(None);
            Err(AllocError)
        } else {
            Global.allocate(layout)
        }
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        unsafe { Global.deallocate(ptr, layout) }
    }
}

#[test]
fn router_construction_reports_allocator_exhaustion() {
    assert!(Router::<(), FailingAllocator, ()>::new_in(FailingAllocator).is_err());
}

#[test]
fn only_wildcard_matches_need_parameter_entry_storage() {
    let mut router = Router::<(), Global, &'static str>::new_in(Global).unwrap();
    router.insert(Method::Get, "/static", "static").unwrap();
    router.insert(Method::Get, "/users/:id", "user").unwrap();

    let (handler, params) = router
        .match_route_in(Method::Get, "/static", FailingAllocator)
        .unwrap()
        .unwrap();
    assert_eq!(*handler, "static");
    assert!(params.is_empty());

    assert!(matches!(
        router.match_route_in(Method::Get, "/users/42", FailingAllocator),
        Err(crate::RouterError::AllocationFailed)
    ));
}

#[test]
fn route_segments_reserve_only_their_own_bytes() {
    let mut storage = [0u8; 4096];
    let allocator = FixedBufferAllocator::new(&mut storage);
    let segments = parse_segments("/a/:first/b/:second", &allocator).unwrap();
    let expected = [
        (false, "/a/"),
        (true, "first"),
        (false, "/b/"),
        (true, "second"),
    ];

    assert_eq!(segments.len(), expected.len());
    for (segment, (is_param, value)) in segments.iter().zip(expected) {
        let bytes = match segment {
            Segment::Static(bytes) => {
                assert!(!is_param);
                bytes
            }
            Segment::Param(bytes) => {
                assert!(is_param);
                bytes
            }
        };
        assert_eq!(bytes, value.as_bytes());
        assert_eq!(bytes.capacity(), value.len());
    }
}

#[test]
fn failed_child_link_does_not_publish_an_orphan_node() {
    let fail = Rc::new(Cell::new(false));
    let allocator = ToggleAllocator(fail.clone());
    let mut router = Router::<(), _, ()>::new_in(allocator.clone()).unwrap();
    let root_prefix = vec_from_slice_in(b"/", allocator.clone()).unwrap();
    let root = router
        .push_node(Node::new_in(root_prefix, allocator.clone()))
        .unwrap();
    let child_prefix = vec_from_slice_in(b"child", allocator.clone()).unwrap();
    let child = Node::new_in(child_prefix, allocator);
    let node_count = router.nodes.len();

    fail.set(true);
    assert!(router.push_and_link_child(root, child, b'c').is_err());
    assert_eq!(router.nodes.len(), node_count);
    assert!(router.nodes[root as usize].children.is_empty());
}

#[test]
fn failed_route_insert_rolls_back_every_published_node_and_constraint() {
    let mut observed_failure = false;

    // Sweep every allocation in a multi-segment insertion, including failures after
    // static and wildcard nodes have already been linked.
    for offset in 1..64 {
        let calls = Rc::new(Cell::new(0));
        let fail_on = Rc::new(Cell::new(None));
        let allocator = FailOnNthAllocator {
            calls: calls.clone(),
            fail_on: fail_on.clone(),
        };
        let mut router = Router::<(), _, &'static str>::new_in(allocator).unwrap();
        let initial_nodes_len = router.nodes.len();
        let initial_roots = router.roots;
        fail_on.set(Some(calls.get() + offset));

        match router.insert(Method::Get, "/users/:id/profile", "profile") {
            Err(crate::router::RouterError::AllocationFailed) => {
                observed_failure = true;
                assert_eq!(router.nodes.len(), initial_nodes_len);
                assert_eq!(router.roots, initial_roots);
                assert!(
                    router
                        .match_route(Method::Get, "/users/42/profile")
                        .unwrap()
                        .is_none()
                );

                // A failed `:id` insertion must not constrain a later parameter name.
                router
                    .insert(Method::Get, "/users/:name/photos", "photos")
                    .unwrap();
            }
            Ok(()) => break,
            Err(other) => panic!("unexpected insertion error: {other}"),
        }
    }

    assert!(observed_failure);
}
