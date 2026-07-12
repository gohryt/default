//! Wire-core tests: a deterministic marshal→frame→decode round-trip over a socketpair, and
//! the real `wl_display.get_registry` + `sync` enumeration against a live compositor.

use std::{
    io::{Read, Seek, SeekFrom},
    os::{fd::OwnedFd, unix::net::UnixStream},
    time::{Duration, Instant},
};

use default_runner_linux::Runtime;
use default_system::Socket;

use crate::{ArgReader, Connection, DISPLAY_ID, protocol};

/// Build a message on one end, receive + frame + decode it on the other — exercises the
/// `Request` builder, `flush`/`fill`, framing, and `ArgReader` end to end, no compositor.
#[test]
fn marshals_and_frames_a_message_over_a_socketpair() {
    let (a, b) = UnixStream::pair().unwrap();
    let mut client = Connection::from_socket_in(
        Socket::from_owned(OwnedFd::from(a)),
        default_memory::Gpa::process(),
    );
    let mut peer = Connection::from_socket_in(
        Socket::from_owned(OwnedFd::from(b)),
        default_memory::Gpa::process(),
    );

    let id = client.allocate_id(); // 2
    client
        .request(DISPLAY_ID, 1)
        .new_id(id)
        .uint(7)
        .string("hi")
        .finish();
    client.flush().unwrap();

    assert!(peer.fill().unwrap() > 0, "received the bytes");
    let msg = peer
        .poll_message()
        .unwrap()
        .expect("a complete framed message");
    assert_eq!(msg.object, DISPLAY_ID);
    assert_eq!(msg.opcode, 1);
    let mut args = ArgReader::new(&msg.body, default_memory::Gpa::process());
    assert_eq!(args.new_id(), 2);
    assert_eq!(args.uint(), 7);
    assert_eq!(args.string().as_deref(), Some("hi"));
    assert!(
        peer.poll_message().unwrap().is_none(),
        "exactly one message"
    );
}

/// Against the live compositor: send `get_registry` + `sync`, then read until the sync
/// callback's `done`, enumerating the advertised globals.
#[test]
fn registry_roundtrip_against_the_live_compositor() {
    let mut conn = Connection::connect_in(default_memory::Gpa::process())
        .expect("a live Wayland compositor is available for tests");

    // Marshal via the generated typed proxies (a `new_id` request returns the typed child).
    let display = protocol::wl_display::WlDisplay(DISPLAY_ID);
    let registry = display.get_registry(&mut conn); // -> wl_registry::WlRegistry
    let callback = display.sync(&mut conn); // -> wl_callback::WlCallback
    conn.flush().unwrap();

    let runtime = Runtime::new().unwrap();
    let mut globals: Vec<(u32, String, u32)> = Vec::new();
    let start = Instant::now();
    let mut done = false;
    while !done {
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "registry roundtrip timed out"
        );
        if runtime
            .select_readable(&[conn.as_fd()], Some(Duration::from_millis(500)))
            .unwrap()
            .is_none()
        {
            continue; // timeout tick — re-check the deadline
        }
        if conn.fill().unwrap() == 0 {
            panic!("compositor closed the connection");
        }
        while let Some(msg) = conn.poll_message().unwrap() {
            if msg.object == registry.id() {
                if let Some(protocol::wl_registry::Event::Global {
                    name,
                    interface,
                    version,
                }) =
                    protocol::wl_registry::decode(&mut conn, &msg, default_memory::Gpa::process())
                {
                    globals.push((name, interface.to_string(), version));
                }
            } else if msg.object == callback.id() {
                if let Some(protocol::wl_callback::Event::Done { .. }) =
                    protocol::wl_callback::decode(&mut conn, &msg, default_memory::Gpa::process())
                {
                    done = true; // every global has been announced
                }
            } else if msg.object == DISPLAY_ID
                && let Some(protocol::wl_display::Event::Error { code, message, .. }) =
                    protocol::wl_display::decode(&mut conn, &msg, default_memory::Gpa::process())
            {
                panic!("wl_display.error code={code}: {message}");
            }
        }
    }

    let names: Vec<&str> = globals.iter().map(|(_, i, _)| i.as_str()).collect();
    assert!(
        names.contains(&"wl_compositor"),
        "wl_compositor advertised: {names:?}"
    );
    assert!(names.contains(&"wl_seat"), "wl_seat advertised: {names:?}");
    assert!(
        names.contains(&"xdg_wm_base") || names.contains(&"zwp_linux_dmabuf_v1"),
        "an xdg/dmabuf global advertised: {names:?}"
    );
    eprintln!(
        "enumerated {} globals over our own wire protocol",
        globals.len()
    );
}

/// Maps an xdg-shell toplevel against the live compositor: bind `wl_compositor` + `xdg_wm_base`,
/// create surface → xdg_surface → xdg_toplevel, commit, and drive until the compositor sends the
/// first `xdg_surface.configure` (proving it accepted our window). No buffer = no pixels.
#[test]
fn maps_a_toplevel_window_against_the_live_compositor() {
    let mut conn = Connection::connect_in(default_memory::Gpa::process())
        .expect("a live Wayland compositor is available for tests");
    let runtime = Runtime::new().unwrap();

    let display = protocol::wl_display::WlDisplay(DISPLAY_ID);
    let registry = display.get_registry(&mut conn);
    let synced = display.sync(&mut conn);
    conn.flush().unwrap();

    // Bind wl_compositor + xdg_wm_base as their globals are announced; stop on the sync `done`.
    let mut compositor: Option<protocol::wl_compositor::WlCompositor> = None;
    let mut wm_base: Option<protocol::xdg_wm_base::XdgWmBase> = None;
    let mut done = false;
    let start = Instant::now();
    while !done {
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "registry sync timed out"
        );
        if pump(&runtime, &mut conn) == 0 {
            continue;
        }
        while let Some(msg) = conn.poll_message().unwrap() {
            if msg.object == registry.id() {
                if let Some(protocol::wl_registry::Event::Global {
                    name,
                    interface,
                    version,
                }) =
                    protocol::wl_registry::decode(&mut conn, &msg, default_memory::Gpa::process())
                {
                    if interface == "wl_compositor" {
                        let v = version.min(protocol::wl_compositor::VERSION);
                        compositor = Some(protocol::wl_compositor::WlCompositor(
                            registry.bind(&mut conn, name, &interface, v),
                        ));
                    } else if interface == "xdg_wm_base" {
                        let v = version.min(protocol::xdg_wm_base::VERSION);
                        wm_base = Some(protocol::xdg_wm_base::XdgWmBase(
                            registry.bind(&mut conn, name, &interface, v),
                        ));
                    }
                }
            } else if msg.object == synced.id()
                && matches!(
                    protocol::wl_callback::decode(&mut conn, &msg, default_memory::Gpa::process()),
                    Some(protocol::wl_callback::Event::Done { .. })
                )
            {
                done = true;
            }
        }
    }

    let compositor = compositor.expect("wl_compositor advertised");
    let wm_base = wm_base.expect("xdg_wm_base advertised");

    // Build the window and commit with no buffer — the compositor must answer with a configure.
    let surface = compositor.create_surface(&mut conn);
    let xdg_surface = wm_base.get_xdg_surface(&mut conn, surface);
    let toplevel = xdg_surface.get_toplevel(&mut conn);
    toplevel.set_title(&mut conn, "default-wayland-wire");
    toplevel.set_app_id(&mut conn, "default.wayland.wire");
    surface.commit(&mut conn);
    conn.flush().unwrap();

    // Drive until the surface is configured (answering pings to stay alive).
    let mut configured = false;
    let mut suggested = (0i32, 0i32);
    let start = Instant::now();
    while !configured {
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "no xdg_surface.configure arrived"
        );
        if pump(&runtime, &mut conn) == 0 {
            continue;
        }
        while let Some(msg) = conn.poll_message().unwrap() {
            if msg.object == wm_base.id() {
                if let Some(protocol::xdg_wm_base::Event::Ping { serial }) =
                    protocol::xdg_wm_base::decode(&mut conn, &msg, default_memory::Gpa::process())
                {
                    wm_base.pong(&mut conn, serial);
                }
            } else if msg.object == toplevel.id() {
                if let Some(protocol::xdg_toplevel::Event::Configure { width, height, .. }) =
                    protocol::xdg_toplevel::decode(&mut conn, &msg, default_memory::Gpa::process())
                {
                    suggested = (width, height);
                }
            } else if msg.object == xdg_surface.id() {
                if let Some(protocol::xdg_surface::Event::Configure { serial }) =
                    protocol::xdg_surface::decode(&mut conn, &msg, default_memory::Gpa::process())
                {
                    xdg_surface.ack_configure(&mut conn, serial);
                    configured = true;
                }
            } else if msg.object == DISPLAY_ID
                && let Some(protocol::wl_display::Event::Error { code, message, .. }) =
                    protocol::wl_display::decode(&mut conn, &msg, default_memory::Gpa::process())
            {
                panic!("wl_display.error code={code}: {message}");
            }
        }
        conn.flush().unwrap(); // flush pong / ack_configure
    }

    eprintln!("toplevel configured over our own protocol (suggested size {suggested:?})");
}

/// Binds `wl_seat` + `wl_output`, drives the seat to its keyboard, and validates that the
/// `wl_keyboard.keymap` event delivered a real xkb keymap **fd over our SCM_RIGHTS path** — plus
/// the output's mode. (Real key/pointer events need user input, so this checks the setup.)
#[test]
fn binds_seat_keyboard_and_output_over_our_protocol() {
    use default_runner_linux::Runtime;

    let mut conn = Connection::connect_in(default_memory::Gpa::process())
        .expect("a live Wayland compositor is available for tests");
    let runtime = Runtime::new().unwrap();
    let registry = protocol::wl_display::WlDisplay(DISPLAY_ID).get_registry(&mut conn);
    conn.flush().unwrap();

    let mut seat: Option<protocol::wl_seat::WlSeat> = None;
    let mut output: Option<protocol::wl_output::WlOutput> = None;
    let mut keyboard: Option<protocol::wl_keyboard::WlKeyboard> = None;
    let mut caps = 0u32;
    let mut keymap_ok = false;
    let mut output_mode: Option<(i32, i32)> = None;

    let start = Instant::now();
    // One loop: bind seat/output as announced, then handle their follow-up events.
    while !(keymap_ok && output_mode.is_some()) {
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "input setup timed out (caps={caps:#x}, keymap={keymap_ok}, output={output_mode:?})"
        );
        if pump(&runtime, &mut conn) == 0 {
            continue;
        }
        while let Some(msg) = conn.poll_message().unwrap() {
            if msg.object == registry.id() {
                if let Some(protocol::wl_registry::Event::Global {
                    name,
                    interface,
                    version,
                }) =
                    protocol::wl_registry::decode(&mut conn, &msg, default_memory::Gpa::process())
                {
                    if interface == "wl_seat" && seat.is_none() {
                        let v = version.min(protocol::wl_seat::VERSION);
                        seat = Some(protocol::wl_seat::WlSeat(
                            registry.bind(&mut conn, name, &interface, v),
                        ));
                    } else if interface == "wl_output" && output.is_none() {
                        let v = version.min(protocol::wl_output::VERSION);
                        output = Some(protocol::wl_output::WlOutput(
                            registry.bind(&mut conn, name, &interface, v),
                        ));
                    }
                }
            } else if Some(msg.object) == seat.map(|s| s.id()) {
                if let Some(protocol::wl_seat::Event::Capabilities { capabilities }) =
                    protocol::wl_seat::decode(&mut conn, &msg, default_memory::Gpa::process())
                {
                    caps = capabilities;
                    if capabilities & 0x2 != 0 && keyboard.is_none() {
                        keyboard = Some(seat.unwrap().get_keyboard(&mut conn)); // keyboard cap
                    }
                    if capabilities & 0x1 != 0 {
                        let _pointer = seat.unwrap().get_pointer(&mut conn); // pointer cap
                    }
                }
            } else if Some(msg.object) == keyboard.map(|k| k.id()) {
                if let Some(protocol::wl_keyboard::Event::Keymap { format, fd, size }) =
                    protocol::wl_keyboard::decode(&mut conn, &msg, default_memory::Gpa::process())
                {
                    assert_eq!(format, 1, "keymap format is XKB_V1");
                    // The fd arrived via SCM_RIGHTS; read it and confirm it's an xkb keymap.
                    let mut file = std::fs::File::from(fd);
                    file.seek(SeekFrom::Start(0)).unwrap();
                    let mut buf = vec![0u8; size as usize];
                    let n = file.read(&mut buf).unwrap();
                    assert!(
                        buf[..n].starts_with(b"xkb_keymap"),
                        "the passed fd is an xkb keymap"
                    );
                    keymap_ok = true;
                }
            } else if Some(msg.object) == output.map(|o| o.id()) {
                if let Some(protocol::wl_output::Event::Mode { width, height, .. }) =
                    protocol::wl_output::decode(&mut conn, &msg, default_memory::Gpa::process())
                {
                    output_mode = Some((width, height));
                }
            } else if msg.object == DISPLAY_ID
                && let Some(protocol::wl_display::Event::Error { code, message, .. }) =
                    protocol::wl_display::decode(&mut conn, &msg, default_memory::Gpa::process())
            {
                panic!("wl_display.error code={code}: {message}");
            }
        }
        conn.flush().unwrap(); // flush binds / get_keyboard / get_pointer
    }

    assert_ne!(caps, 0, "the seat advertised capabilities");
    eprintln!("seat caps={caps:#x}, keymap received via SCM_RIGHTS, output mode {output_mode:?}");
}

/// Decodes a server-sent `wl_pointer.motion` over a socketpair — exercises the generated input
/// decoder and the `fixed` ↔ `f64` round-trip deterministically (no compositor).
#[test]
fn decodes_a_pointer_motion_event_with_fixed_coordinates() {
    let (a, b) = UnixStream::pair().unwrap();
    let mut server = Connection::from_socket_in(
        Socket::from_owned(OwnedFd::from(a)),
        default_memory::Gpa::process(),
    );
    let mut client = Connection::from_socket_in(
        Socket::from_owned(OwnedFd::from(b)),
        default_memory::Gpa::process(),
    );

    // wl_pointer.motion (opcode 2): time: uint, surface_x: fixed, surface_y: fixed.
    let pointer = 10;
    server
        .request(pointer, 2)
        .uint(123)
        .fixed(crate::to_fixed(12.5))
        .fixed(crate::to_fixed(-3.25))
        .finish();
    server.flush().unwrap();

    client.fill().unwrap();
    let msg = client.poll_message().unwrap().expect("a message");
    match protocol::wl_pointer::decode(&mut client, &msg, default_memory::Gpa::process()) {
        Some(protocol::wl_pointer::Event::Motion {
            time,
            surface_x,
            surface_y,
        }) => {
            assert_eq!(time, 123);
            assert_eq!(surface_x, 12.5);
            assert_eq!(surface_y, -3.25);
        }
        other => panic!("expected wl_pointer Motion, got {other:?}"),
    }
}

/// Binds `zwp_linux_dmabuf_v1` and collects the compositor's supported dmabuf modifiers via the
/// **v4+ feedback** object (read the format table, then resolve each tranche's u16 indices),
/// asserting XRGB8888 is offered — the format the Vulkan render target is exported with.
#[test]
fn negotiates_dmabuf_formats_with_the_compositor() {
    let mut conn = Connection::connect_in(default_memory::Gpa::process())
        .expect("a live Wayland compositor is available for tests");
    let runtime = Runtime::new().unwrap();
    let display = protocol::wl_display::WlDisplay(DISPLAY_ID);
    let registry = display.get_registry(&mut conn);
    conn.flush().unwrap();

    const XRGB8888: u32 = 0x3432_5258; // 'XR24' (DRM_FORMAT_XRGB8888)
    let mut dmabuf: Option<protocol::zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1> = None;
    let mut feedback: Option<protocol::zwp_linux_dmabuf_feedback_v1::ZwpLinuxDmabufFeedbackV1> =
        None;
    let mut format_table: Vec<(u32, u64)> = Vec::new();
    let mut xrgb_mods: Vec<u64> = Vec::new();
    let mut done = false;
    let start = Instant::now();
    while !done {
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "dmabuf feedback timed out"
        );
        if pump(&runtime, &mut conn) == 0 {
            continue;
        }
        while let Some(msg) = conn.poll_message().unwrap() {
            if msg.object == registry.id() {
                if let Some(protocol::wl_registry::Event::Global {
                    name,
                    interface,
                    version,
                }) =
                    protocol::wl_registry::decode(&mut conn, &msg, default_memory::Gpa::process())
                    && interface == "zwp_linux_dmabuf_v1"
                    && dmabuf.is_none()
                {
                    let v = version.min(protocol::zwp_linux_dmabuf_v1::VERSION);
                    let d = protocol::zwp_linux_dmabuf_v1::ZwpLinuxDmabufV1(
                        registry.bind(&mut conn, name, &interface, v),
                    );
                    feedback = Some(d.get_default_feedback(&mut conn));
                    dmabuf = Some(d);
                }
            } else if Some(msg.object) == feedback.map(|f| f.id()) {
                match protocol::zwp_linux_dmabuf_feedback_v1::decode(
                    &mut conn,
                    &msg,
                    default_memory::Gpa::process(),
                ) {
                    Some(protocol::zwp_linux_dmabuf_feedback_v1::Event::FormatTable {
                        fd,
                        size,
                    }) => {
                        let file = std::fs::File::from(fd);
                        let mut buf = vec![0u8; (size as usize).min(16 * 1024 * 1024)];
                        std::os::unix::fs::FileExt::read_exact_at(&file, &mut buf, 0).unwrap();
                        format_table = buf
                            .as_chunks::<16>()
                            .0
                            .iter()
                            .map(|e| {
                                (
                                    u32::from_ne_bytes(e[0..4].try_into().unwrap()),
                                    u64::from_ne_bytes(e[8..16].try_into().unwrap()),
                                )
                            })
                            .collect();
                    }
                    Some(protocol::zwp_linux_dmabuf_feedback_v1::Event::TrancheFormats {
                        indices,
                    }) => {
                        for &chunk in indices.as_chunks::<2>().0 {
                            let idx = u16::from_ne_bytes(chunk) as usize;
                            if let Some(&(format, modifier)) = format_table.get(idx)
                                && format == XRGB8888
                            {
                                xrgb_mods.push(modifier);
                            }
                        }
                    }
                    Some(protocol::zwp_linux_dmabuf_feedback_v1::Event::Done { .. }) => done = true,
                    _ => {}
                }
            } else if msg.object == DISPLAY_ID
                && let Some(protocol::wl_display::Event::Error { code, message, .. }) =
                    protocol::wl_display::decode(&mut conn, &msg, default_memory::Gpa::process())
            {
                panic!("wl_display.error code={code}: {message}");
            }
        }
        conn.flush().unwrap();
    }

    assert!(
        format_table.iter().any(|(f, _)| *f == XRGB8888),
        "compositor offers XRGB8888 dmabuf (format table has {} entries)",
        format_table.len()
    );
    xrgb_mods.sort_unstable();
    xrgb_mods.dedup();
    eprintln!(
        "dmabuf feedback: {} table entries, {} XRGB8888 modifiers (first 4): {:#x?}",
        format_table.len(),
        xrgb_mods.len(),
        &xrgb_mods[..xrgb_mods.len().min(4)]
    );
}

/// Binds the extra protocol globals the compositor advertises (viewporter,
/// fractional-scale, cursor-shape, xdg-decoration/activation, pointer-constraints,
/// relative-pointer) through the generated proxies, then roundtrips to surface any protocol
/// error — proving the new bindings marshal correctly against the live compositor.
#[test]
fn binds_phase5_globals_advertised_by_the_compositor() {
    let mut conn = Connection::connect_in(default_memory::Gpa::process())
        .expect("a live Wayland compositor is available for tests");
    let runtime = Runtime::new().unwrap();
    let display = protocol::wl_display::WlDisplay(DISPLAY_ID);
    let registry = display.get_registry(&mut conn);
    let sync = display.sync(&mut conn);
    conn.flush().unwrap();

    let mut globals: Vec<(u32, String, u32)> = Vec::new();
    let mut done = false;
    let start = Instant::now();
    while !done {
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "registry enumerate timed out"
        );
        if pump(&runtime, &mut conn) == 0 {
            continue;
        }
        while let Some(msg) = conn.poll_message().unwrap() {
            if msg.object == registry.id() {
                if let Some(protocol::wl_registry::Event::Global {
                    name,
                    interface,
                    version,
                }) =
                    protocol::wl_registry::decode(&mut conn, &msg, default_memory::Gpa::process())
                {
                    globals.push((name, interface.to_string(), version));
                }
            } else if msg.object == sync.id()
                && matches!(
                    protocol::wl_callback::decode(&mut conn, &msg, default_memory::Gpa::process()),
                    Some(protocol::wl_callback::Event::Done { .. })
                )
            {
                done = true;
            }
        }
    }

    let phase5 = [
        "wp_viewporter",
        "wp_fractional_scale_manager_v1",
        "wp_cursor_shape_manager_v1",
        "zxdg_decoration_manager_v1",
        "xdg_activation_v1",
        "zwp_pointer_constraints_v1",
        "zwp_relative_pointer_manager_v1",
    ];
    let mut bound: Vec<&str> = Vec::new();
    for iface in phase5 {
        let Some((name, _, version)) = globals.iter().find(|(_, i, _)| i == iface) else {
            continue;
        };
        // Bind through the generic path, then exercise a generated typed request where it is
        // trivially safe to (viewporter has an argument-less `destroy`).
        let id = registry.bind(&mut conn, *name, iface, *version);
        if iface == "wp_viewporter" {
            protocol::wp_viewporter::WpViewporter(id).destroy(&mut conn);
        }
        bound.push(iface);
    }

    // Roundtrip: if any bind/version was rejected the compositor sends wl_display.error here.
    let check = display.sync(&mut conn);
    conn.flush().unwrap();
    let mut acked = false;
    let start = Instant::now();
    while !acked {
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "phase-5 bind roundtrip timed out"
        );
        if pump(&runtime, &mut conn) == 0 {
            continue;
        }
        while let Some(msg) = conn.poll_message().unwrap() {
            if msg.object == check.id()
                && matches!(
                    protocol::wl_callback::decode(&mut conn, &msg, default_memory::Gpa::process()),
                    Some(protocol::wl_callback::Event::Done { .. })
                )
            {
                acked = true;
            } else if msg.object == DISPLAY_ID
                && let Some(protocol::wl_display::Event::Error { code, message, .. }) =
                    protocol::wl_display::decode(&mut conn, &msg, default_memory::Gpa::process())
            {
                panic!("wl_display.error code={code}: {message}");
            }
        }
    }

    assert!(
        !bound.is_empty(),
        "compositor advertised no phase-5 globals (of {phase5:?})"
    );
    eprintln!(
        "bound {}/{} phase-5 globals over our wire: {:?}",
        bound.len(),
        phase5.len(),
        bound
    );
}

/// Waits for the connection to be readable (≤500ms) and reads one batch; returns the bytes read
/// (`0` = timeout tick or EOF — the caller re-checks its deadline). Panics if the peer closed.
fn pump(
    runtime: &default_runner_linux::Runtime,
    conn: &mut Connection<default_memory::Gpa<'static>>,
) -> usize {
    if runtime
        .select_readable(&[conn.as_fd()], Some(Duration::from_millis(500)))
        .unwrap()
        .is_none()
    {
        return 0;
    }
    let n = conn.fill().unwrap();
    assert!(n > 0, "compositor closed the connection");
    n
}

/// A made-up protocol generated by the same `protocols!` macro the framework exposes — standing in
/// for any custom protocol a framework user would vendor in *their own* crate and plug in. Proves
/// the macro is the extension point: bindings on the wire core, generated from arbitrary XML.
mod custom_ext {
    crate::protocols!("example-ext.xml");
}

#[test]
fn protocols_macro_generates_usable_custom_bindings() {
    use custom_ext::example_thing::{self, Event, ExampleThing};

    assert_eq!(example_thing::INTERFACE, "example_thing");
    assert_eq!(example_thing::VERSION, 2);

    // The generated proxy marshals a request onto the real wire core and round-trips it.
    let (a, b) = UnixStream::pair().unwrap();
    let mut client = Connection::from_socket_in(
        Socket::from_owned(OwnedFd::from(a)),
        default_memory::Gpa::process(),
    );
    let mut peer = Connection::from_socket_in(
        Socket::from_owned(OwnedFd::from(b)),
        default_memory::Gpa::process(),
    );
    let thing = ExampleThing(client.allocate_id());
    thing.poke(&mut client, 42); // request opcode 0, one `uint`
    client.flush().unwrap();

    assert!(peer.fill().unwrap() > 0);
    let msg = peer.poll_message().unwrap().expect("a framed message");
    assert_eq!(msg.object, thing.id());
    assert_eq!(msg.opcode, 0);
    assert_eq!(
        ArgReader::new(&msg.body, default_memory::Gpa::process()).uint(),
        42
    );

    // And its generated `decode` reads the matching event.
    let gpa = default_memory::Gpa::process();
    let mut body = Vec::new_in(gpa.clone());
    body.extend_from_slice(&7u32.to_ne_bytes());
    let raw = crate::RawMessage {
        object: thing.id(),
        opcode: 0,
        body,
    };
    assert!(matches!(
        example_thing::decode(&mut client, &raw, gpa),
        Some(Event::Poked { by: 7 })
    ));
}
