//! Wayland binding generator as a proc-macro. `protocols!("a.xml", "b.xml", ...)` reads each
//! protocol XML (path relative to the *invoking* crate's `CARGO_MANIFEST_DIR`) and emits, per
//! interface, a module with `INTERFACE`/`VERSION`, a typed proxy newtype (`WlFoo(ObjectId)`) with a
//! marshalling method per request (a `new_id` arg is allocated + returned — typed when the interface
//! is in the same invocation), and an `Event` enum + `decode`. The generated code names the wire
//! core by crate path — `default_wayland_wire::{Connection, ArgReader, RawMessage, ObjectId,
//! to_fixed, from_fixed}` — so the consumer must depend on `default-wayland-wire` (which aliases
//! itself via `extern crate self as default_wayland_wire` so its own bindings resolve too).
//!
//! Cross-interface references resolve as `super::<iface>` — i.e. a sibling module under whatever
//! module hosts the macro invocation — so it works in any crate/module, not just ours. An arg whose
//! interface is *not* in this invocation falls back to an untyped `ObjectId`.
//!
//! XML is parsed with `roxmltree`; code is built with `quote!` and returned as the macro's tokens.
//! `<enum>`/`<copyright>` are ignored (enum args stay `u32`).

use std::collections::HashSet;

use proc_macro2::{Ident, Span, TokenStream};
use quote::{format_ident, quote};
use syn::{LitStr, Token, parse_macro_input, punctuated::Punctuated};

/// Generates Wayland bindings from one or more protocol XML files.
///
/// Invoke it inside a module as
/// `default_wayland_wire::protocols!("protocols/wayland.xml", "protocols/xdg-shell.xml")`.
///
/// Paths are relative to the invoking crate's `Cargo.toml`. Editing a listed XML re-triggers a
/// build. Interfaces referenced across files are typed when both are in the same invocation.
#[proc_macro]
pub fn protocols(input: proc_macro::TokenStream) -> proc_macro::TokenStream {
    let paths = parse_macro_input!(input with Punctuated::<LitStr, Token![,]>::parse_terminated);

    let manifest = match std::env::var("CARGO_MANIFEST_DIR") {
        Ok(dir) => dir,
        Err(_) => {
            return compile_error("protocols! needs CARGO_MANIFEST_DIR (run it under cargo)")
                .into();
        }
    };

    let mut interfaces = Vec::new();
    let mut tracking = TokenStream::new();
    for lit in &paths {
        let abs = std::path::Path::new(&manifest).join(lit.value());
        let xml = match std::fs::read_to_string(&abs) {
            Ok(xml) => xml,
            Err(error) => {
                return compile_error(&format!(
                    "protocols!: cannot read {}: {error}",
                    abs.display()
                ))
                .into();
            }
        };
        match parse(&xml) {
            Ok(parsed) => interfaces.extend(parsed),
            // A malformed XML is the most likely downstream mistake — surface it as a real
            // compile_error (with the file + the parser's message) rather than a bare proc-macro panic.
            Err(error) => {
                return compile_error(&format!(
                    "protocols!: invalid XML in {}: {error}",
                    abs.display()
                ))
                .into();
            }
        }
        // Make rustc track the XML so an edit forces a rebuild; the const is unused (the embedded
        // bytes are eliminated), but the file still lands in the depfile.
        let abs = abs.to_string_lossy().into_owned();
        tracking.extend(quote! { const _: &[u8] = include_bytes!(#abs); });
    }

    // Interfaces this invocation defines. A typed `object`/`new_id` arg pointing outside the set
    // (e.g. a custom protocol referencing `wl_surface` from a *separate* invocation) degrades to an
    // untyped `ObjectId` rather than a dangling path.
    let known: HashSet<String> = interfaces.iter().map(|i| i.name.clone()).collect();

    let mut tokens = tracking;
    for iface in &interfaces {
        tokens.extend(emit_interface(iface, &known));
    }
    tokens.into()
}

fn compile_error(message: &str) -> TokenStream {
    quote! { compile_error!(#message); }
}

// ── Model ───────────────────────────────────────────────────────────────────────────────

struct Interface {
    name: String,
    version: u32,
    doc: Option<String>,
    requests: Vec<Message>,
    events: Vec<Message>,
}

struct Message {
    name: String,
    doc: Option<String>,
    args: Vec<Arg>,
}

struct Arg {
    name: String,
    ty: String,
    /// Set for a `new_id`/`object` with a known interface; absent on a generic `new_id`.
    interface: Option<String>,
    allow_null: bool,
}

/// How an arg maps to Rust — classified once so the four uses (param, call, field, read)
/// can't drift, and the compiler forces each to handle every kind.
enum ArgKind {
    Int,
    Uint,
    Fixed,
    /// An `object` arg: a raw id (null-allowed or untyped).
    Object,
    /// An `object` with a known, non-null interface — passed/decoded as a typed proxy.
    ObjectTyped(String),
    /// A `new_id` with a known interface — a typed proxy is allocated/returned.
    NewIdTyped(String),
    /// A `new_id` with a fixed but *unknown* interface (bindings not generated) — an id is
    /// allocated and returned untyped as an `ObjectId`.
    NewIdOpaque,
    /// A generic `new_id` (only `wl_registry.bind`) — interface + version are passed.
    NewIdGeneric,
    Str,
    StrNull,
    Array,
    Fd,
}

fn classify(arg: &Arg, known: &HashSet<String>) -> ArgKind {
    match arg.ty.as_str() {
        "int" => ArgKind::Int,
        "uint" => ArgKind::Uint,
        "fixed" => ArgKind::Fixed,
        "object" => match &arg.interface {
            Some(iface) if !arg.allow_null && known.contains(iface) => {
                ArgKind::ObjectTyped(iface.clone())
            }
            _ => ArgKind::Object,
        },
        "new_id" => match &arg.interface {
            Some(iface) if known.contains(iface) => ArgKind::NewIdTyped(iface.clone()),
            Some(_) => ArgKind::NewIdOpaque,
            None => ArgKind::NewIdGeneric,
        },
        "string" if arg.allow_null => ArgKind::StrNull,
        "string" => ArgKind::Str,
        "array" => ArgKind::Array,
        "fd" => ArgKind::Fd,
        other => panic!("unknown arg type {other:?}"),
    }
}

// ── XML parsing (roxmltree) ─────────────────────────────────────────────────────────────

fn parse(xml: &str) -> Result<Vec<Interface>, String> {
    let doc = roxmltree::Document::parse(xml).map_err(|e| e.to_string())?;
    let mut interfaces = Vec::new();
    for node in doc.descendants().filter(|n| n.has_tag_name("interface")) {
        let mut interface = Interface {
            name: node.attribute("name").expect("interface name").to_string(),
            version: node
                .attribute("version")
                .and_then(|v| v.parse().ok())
                .unwrap_or(1),
            doc: description(node),
            requests: Vec::new(),
            events: Vec::new(),
        };
        for child in node.children().filter(|c| c.is_element()) {
            let kind = child.tag_name().name();
            if kind != "request" && kind != "event" {
                continue; // description / enum
            }
            let message = Message {
                name: child.attribute("name").expect("message name").to_string(),
                doc: description(child),
                args: child
                    .children()
                    .filter(|c| c.has_tag_name("arg"))
                    .map(|arg| Arg {
                        name: arg.attribute("name").expect("arg name").to_string(),
                        ty: arg.attribute("type").expect("arg type").to_string(),
                        interface: arg.attribute("interface").map(str::to_string),
                        allow_null: arg.attribute("allow-null") == Some("true"),
                    })
                    .collect(),
            };
            if kind == "request" {
                interface.requests.push(message);
            } else {
                interface.events.push(message);
            }
        }
        interfaces.push(interface);
    }
    Ok(interfaces)
}

/// The `<description>` of a node as doc text: its `summary` attribute, then the (dedented) body.
fn description(node: roxmltree::Node) -> Option<String> {
    let desc = node.children().find(|c| c.has_tag_name("description"))?;
    let summary = desc.attribute("summary").unwrap_or("").trim();
    let body: Vec<&str> = desc.text().unwrap_or("").lines().map(str::trim).collect();
    let body = body.join("\n");
    let body = body.trim();

    let mut out = String::new();
    if !summary.is_empty() {
        // Capitalize the summary for a sentence-style first doc line.
        let mut chars = summary.chars();
        if let Some(first) = chars.next() {
            out.extend(first.to_uppercase());
            out.push_str(chars.as_str());
        }
    }
    if !body.is_empty() {
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(body);
    }
    (!out.is_empty()).then_some(out)
}

// ── Emitter (quote!) ────────────────────────────────────────────────────────────────────

fn emit_interface(iface: &Interface, known: &HashSet<String>) -> TokenStream {
    let module = ident(&iface.name);
    let proxy = format_ident!("{}", to_camel(&iface.name));
    let interface = &iface.name;
    let version = iface.version;
    let mod_doc = doc_attrs(iface.doc.as_deref());
    let proxy_doc = format!(" A typed handle to a `{interface}` object (its protocol id).");
    let methods = iface
        .requests
        .iter()
        .enumerate()
        .map(|(opcode, request)| emit_request(request, opcode as u16, known));
    let events = emit_events(&iface.events, known);

    quote! {
        #mod_doc
        #[allow(
            dead_code,
            unused_mut,
            unused_variables,
            clippy::too_many_arguments,
            clippy::doc_lazy_continuation,
        )]
        pub mod #module {
            pub const INTERFACE: &str = #interface;
            pub const VERSION: u32 = #version;

            #[doc = #proxy_doc]
            #[derive(Clone, Copy, Debug, PartialEq, Eq)]
            pub struct #proxy(pub default_wayland_wire::ObjectId);

            impl #proxy {
                /// The object's protocol id.
                pub fn id(self) -> default_wayland_wire::ObjectId {
                    self.0
                }
                #(#methods)*
            }

            #events
        }
    }
}

fn emit_request(request: &Message, opcode: u16, known: &HashSet<String>) -> TokenStream {
    let name = ident(&request.name);
    let docs = doc_attrs(request.doc.as_deref());
    let params: Vec<TokenStream> = request
        .args
        .iter()
        .flat_map(|a| request_params(a, known))
        .collect();
    let calls: Vec<TokenStream> = request
        .args
        .iter()
        .map(|a| request_call(a, known))
        .collect();

    let new_id = request
        .args
        .iter()
        .find(|a| a.ty == "new_id")
        .map(|a| classify(a, known));
    let (ret_ty, alloc, ret) = match new_id {
        Some(ArgKind::NewIdTyped(iface)) => {
            let path = proxy_path(&iface);
            (
                quote! { -> #path },
                quote! { let new_id = conn.allocate_id(); },
                quote! { #path(new_id) },
            )
        }
        Some(ArgKind::NewIdGeneric | ArgKind::NewIdOpaque) => (
            quote! { -> default_wayland_wire::ObjectId },
            quote! { let new_id = conn.allocate_id(); },
            quote! { new_id },
        ),
        _ => (quote! {}, quote! {}, quote! {}),
    };

    quote! {
        #docs
        pub fn #name<A: std::alloc::Allocator + Clone>(self, conn: &mut default_wayland_wire::Connection<A> #(, #params)*) #ret_ty {
            #alloc
            conn.request(self.0, #opcode) #(#calls)* .finish();
            #ret
        }
    }
}

/// The parameter(s) a request arg contributes (none for a typed `new_id`, two for a generic one).
fn request_params(arg: &Arg, known: &HashSet<String>) -> Vec<TokenStream> {
    let name = ident(&arg.name);
    match classify(arg, known) {
        ArgKind::NewIdTyped(_) | ArgKind::NewIdOpaque => vec![],
        ArgKind::NewIdGeneric => vec![quote! { interface: &str }, quote! { version: u32 }],
        ArgKind::Int => vec![quote! { #name: i32 }],
        ArgKind::Uint => vec![quote! { #name: u32 }],
        ArgKind::Fixed => vec![quote! { #name: f64 }],
        ArgKind::Object => vec![quote! { #name: default_wayland_wire::ObjectId }],
        ArgKind::ObjectTyped(iface) => {
            let path = proxy_path(&iface);
            vec![quote! { #name: #path }]
        }
        ArgKind::Str => vec![quote! { #name: &str }],
        ArgKind::StrNull => vec![quote! { #name: Option<&str> }],
        ArgKind::Array => vec![quote! { #name: &[u8] }],
        ArgKind::Fd => vec![quote! { #name: std::os::fd::OwnedFd }],
    }
}

/// The `.method(arg)` builder-chain element for a request arg.
fn request_call(arg: &Arg, known: &HashSet<String>) -> TokenStream {
    let name = ident(&arg.name);
    match classify(arg, known) {
        ArgKind::NewIdTyped(_) | ArgKind::NewIdOpaque => quote! { .new_id(new_id) },
        ArgKind::NewIdGeneric => quote! { .new_id_generic(interface, version, new_id) },
        ArgKind::Int => quote! { .int(#name) },
        ArgKind::Uint => quote! { .uint(#name) },
        ArgKind::Fixed => quote! { .fixed(default_wayland_wire::to_fixed(#name)) },
        ArgKind::Object => quote! { .object(#name) },
        ArgKind::ObjectTyped(_) => quote! { .object(#name.id()) },
        ArgKind::Str => quote! { .string(#name) },
        ArgKind::StrNull => quote! { .string_opt(#name) },
        ArgKind::Array => quote! { .array(#name) },
        ArgKind::Fd => quote! { .fd(#name) },
    }
}

fn emit_events(events: &[Message], known: &HashSet<String>) -> TokenStream {
    let variants = events.iter().map(|event| {
        let docs = doc_attrs(event.doc.as_deref());
        let variant = format_ident!("{}", to_camel(&event.name));
        let fields = event.args.iter().map(|arg| {
            let name = ident(&arg.name);
            let ty = event_field_ty(arg, known);
            quote! { #name: #ty }
        });
        quote! { #docs #variant { #(#fields),* } }
    });

    let decode_body = if events.is_empty() {
        quote! { let _ = (conn, msg, alloc); None }
    } else {
        let arms = events.iter().enumerate().map(|(opcode, event)| {
            let opcode = opcode as u16;
            let variant = format_ident!("{}", to_camel(&event.name));
            let reads = event.args.iter().map(|arg| {
                let name = ident(&arg.name);
                let read = event_read(arg, known);
                quote! { #name: #read }
            });
            // Build the event, then drop it if any read ran past a truncated/malformed body.
            quote! { #opcode => { let event = Event::#variant { #(#reads),* }; args.ok().then_some(event) } }
        });
        quote! {
            let mut args = default_wayland_wire::ArgReader::new(&msg.body, alloc.clone());
            match msg.opcode {
                #(#arms,)*
                _ => None,
            }
        }
    };

    quote! {
        /// An event decoded from this interface.
        #[derive(Debug)]
        pub enum Event<A: std::alloc::Allocator + Clone> {
            #(#variants,)*
            #[doc(hidden)]
            __Ext(std::marker::PhantomData<A>)
        }

        /// Decodes an inbound message for this interface (`None` for an unknown opcode).
        pub fn decode<A: std::alloc::Allocator + Clone>(conn: &mut default_wayland_wire::Connection<A>, msg: &default_wayland_wire::RawMessage<A>, alloc: A) -> Option<Event<A>> {
            #decode_body
        }
    }
}

fn event_field_ty(arg: &Arg, known: &HashSet<String>) -> TokenStream {
    match classify(arg, known) {
        ArgKind::Int => quote! { i32 },
        ArgKind::Uint => quote! { u32 },
        ArgKind::Fixed => quote! { f64 },
        ArgKind::Object => quote! { default_wayland_wire::ObjectId },
        ArgKind::ObjectTyped(iface) => proxy_path(&iface),
        ArgKind::NewIdTyped(iface) => proxy_path(&iface),
        ArgKind::NewIdGeneric | ArgKind::NewIdOpaque => quote! { default_wayland_wire::ObjectId },
        ArgKind::Str => quote! { default_contract::String<A> },
        ArgKind::StrNull => quote! { Option<default_contract::String<A>> },
        ArgKind::Array => quote! { Vec<u8, A> },
        ArgKind::Fd => quote! { std::os::fd::OwnedFd },
    }
}

fn event_read(arg: &Arg, known: &HashSet<String>) -> TokenStream {
    match classify(arg, known) {
        ArgKind::Int => quote! { args.int() },
        ArgKind::Uint => quote! { args.uint() },
        ArgKind::Fixed => quote! { default_wayland_wire::from_fixed(args.fixed()) },
        ArgKind::Object => quote! { args.object() },
        ArgKind::ObjectTyped(iface) => {
            let path = proxy_path(&iface);
            quote! { #path(args.object()) }
        }
        ArgKind::NewIdTyped(iface) => {
            let path = proxy_path(&iface);
            quote! { #path(args.new_id()) }
        }
        ArgKind::NewIdGeneric | ArgKind::NewIdOpaque => quote! { args.new_id() },
        ArgKind::Str => {
            quote! { args.string().unwrap_or_else(|| default_contract::String::from_str_in("", alloc.clone())) }
        }
        ArgKind::StrNull => quote! { args.string() },
        ArgKind::Array => quote! { args.array() },
        ArgKind::Fd => quote! { conn.take_fd().expect("fd arg in event") },
    }
}

/// `super::<iface>::<Proxy>` — a path to a sibling interface's typed proxy (sibling = generated by
/// the same invocation, under whatever module hosts the macro), so it resolves regardless of where
/// the macro is invoked.
fn proxy_path(interface: &str) -> TokenStream {
    let module = ident(interface);
    let proxy = format_ident!("{}", to_camel(interface));
    quote! { super::#module::#proxy }
}

/// Doc `#[doc = " line"]` attributes (one per line) from optional doc text.
fn doc_attrs(doc: Option<&str>) -> TokenStream {
    let Some(doc) = doc else {
        return quote! {};
    };
    let attrs = doc.lines().map(|line| {
        let line = line.trim_end();
        let line = if line.is_empty() {
            String::new()
        } else {
            format!(" {line}")
        };
        quote! { #[doc = #line] }
    });
    quote! { #(#attrs)* }
}

/// `snake_case` → `CamelCase` for an `Event` variant or a proxy type name.
fn to_camel(name: &str) -> String {
    let mut out = String::new();
    let mut upper = true;
    for c in name.chars() {
        if c == '_' {
            upper = true;
        } else if upper {
            out.extend(c.to_uppercase());
            upper = false;
        } else {
            out.push(c);
        }
    }
    out
}

/// A Rust identifier from a protocol name, using a raw identifier for keywords.
fn ident(name: &str) -> Ident {
    const KEYWORDS: &[&str] = &[
        "as", "break", "const", "continue", "else", "enum", "extern", "false", "fn", "for", "if",
        "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub", "ref", "return",
        "static", "struct", "trait", "true", "type", "unsafe", "use", "where", "while", "async",
        "await", "dyn", "abstract", "become", "box", "do", "final", "macro", "override", "priv",
        "typeof", "unsized", "virtual", "yield", "try", "gen",
    ];
    if KEYWORDS.contains(&name) {
        Ident::new_raw(name, Span::call_site())
    } else {
        Ident::new(name, Span::call_site())
    }
}
