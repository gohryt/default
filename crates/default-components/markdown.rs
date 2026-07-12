//! Markdown — CommonMark parsing ([`parse`] into a UI-agnostic [`Block`]/[`Span`]
//! model) plus the [`markdown`] widget that renders it. Gated behind the `markdown`
//! cargo feature, which pulls in `pulldown-cmark`; the framework drops this module
//! (and the dependency) entirely when the feature is off. Parsing is kept apart from
//! rendering, so an app can share the parser and bring its own renderer.

use default_2d::{
    host::{Face, FontManager},
    reactive::{AnyView, Column, TextSpan, ViewExt, background, column, padding, rich_text, span},
    text::FontId,
};
use default_draw::Color;
use pulldown_cmark::{Event, HeadingLevel, Parser, Tag, TagEnd};

// ── Parser: CommonMark → a small, UI-agnostic block model ──

/// One inline run of a paragraph/heading/list item, tagged by its markdown
/// style. The renderer maps each to a face and colour.
#[derive(Debug, Clone)]
pub enum Span {
    Normal(String),
    Bold(String),
    Italic(String),
    BoldItalic(String),
    Code(String),
    /// A hyperlink run (its visible text, then its URL as a trailing run) — drawn
    /// in the style's link colour rather than as plain body text.
    Link(String),
}

impl Span {
    /// The run's text, regardless of style.
    pub fn text(&self) -> &str {
        match self {
            Span::Normal(text)
            | Span::Bold(text)
            | Span::Italic(text)
            | Span::BoldItalic(text)
            | Span::Code(text)
            | Span::Link(text) => text,
        }
    }
}

/// A list item's marker: a bullet for unordered lists, or the ordinal for
/// ordered lists (so `1. 2. 3.` keep their numbers).
#[derive(Debug, Clone, Copy)]
pub enum ListMarker {
    Bullet,
    Number(u64),
}

/// A top-level markdown block.
#[derive(Debug, Clone)]
pub enum Block {
    Paragraph(Vec<Span>),
    CodeSection {
        content: String,
    },
    Heading {
        level: usize,
        spans: Vec<Span>,
    },
    ListItem {
        indent: usize,
        marker: ListMarker,
        spans: Vec<Span>,
    },
}

/// Parses CommonMark `content` into a flat list of [`Block`]s: paragraphs, fenced
/// code, headings and (nested, ordered) list items. Inline **bold**/*italic*/`code`
/// become [`Span`] tags; links append their URL; images become `[image: url]`; soft
/// and hard breaks stay `\n` in body text (chat-style), collapsed in headings.
pub fn parse(content: &str) -> Vec<Block> {
    let mut blocks = Vec::new();
    let parser = Parser::new(content);

    let mut current_spans: Vec<Span> = Vec::new();
    let mut is_bold = false;
    let mut is_italic = false;
    // One entry per open list: `Some(next_number)` for ordered, `None` for
    // unordered. Depth is the stack length.
    let mut list_stack: Vec<Option<u64>> = Vec::new();
    // The URL of the link currently being parsed, appended on its end.
    let mut link_url: Option<String> = None;
    // Nesting depth of image tags — their alt text is suppressed (we show a
    // marker instead).
    let mut image_depth: usize = 0;

    enum ParsingBlock {
        None,
        Paragraph,
        Heading(usize),
        ListItem(usize, ListMarker),
        CodeBlock { content: String },
    }

    let mut current_block = ParsingBlock::None;

    for event in parser {
        match event {
            Event::Start(tag) => match tag {
                Tag::Paragraph => {
                    current_block = ParsingBlock::Paragraph;
                    current_spans.clear();
                }
                Tag::Heading { level, .. } => {
                    let level_number = match level {
                        HeadingLevel::H1 => 1,
                        HeadingLevel::H2 => 2,
                        HeadingLevel::H3 => 3,
                        HeadingLevel::H4 => 4,
                        HeadingLevel::H5 => 5,
                        HeadingLevel::H6 => 6,
                    };
                    current_block = ParsingBlock::Heading(level_number);
                    current_spans.clear();
                }
                Tag::Item => {
                    let indent = list_stack.len().saturating_sub(1);
                    let marker = match list_stack.last_mut() {
                        Some(Some(number)) => {
                            let marker = ListMarker::Number(*number);
                            *number += 1;
                            marker
                        }
                        _ => ListMarker::Bullet,
                    };
                    current_block = ParsingBlock::ListItem(indent, marker);
                    current_spans.clear();
                }
                Tag::List(start) => {
                    // `Some(n)` = ordered list starting at n; `None` = unordered.
                    list_stack.push(start);
                }
                Tag::CodeBlock(_) => {
                    current_block = ParsingBlock::CodeBlock {
                        content: String::new(),
                    };
                }
                Tag::Strong => is_bold = true,
                Tag::Emphasis => is_italic = true,
                Tag::Link { dest_url, .. } => link_url = Some(dest_url.to_string()),
                Tag::Image { dest_url, .. } => {
                    // Show a marker (the alt text that follows is suppressed).
                    current_spans.push(Span::Normal(format!("[image: {dest_url}]")));
                    image_depth += 1;
                }
                _ => {}
            },
            Event::End(tag) => match tag {
                TagEnd::Paragraph => {
                    blocks.push(Block::Paragraph(std::mem::take(&mut current_spans)));
                    current_block = ParsingBlock::None;
                }
                TagEnd::Heading(_) => {
                    if let ParsingBlock::Heading(level_number) =
                        std::mem::replace(&mut current_block, ParsingBlock::None)
                    {
                        blocks.push(Block::Heading {
                            level: level_number,
                            spans: std::mem::take(&mut current_spans),
                        });
                    }
                }
                TagEnd::Item => {
                    if let ParsingBlock::ListItem(indent, marker) =
                        std::mem::replace(&mut current_block, ParsingBlock::None)
                    {
                        blocks.push(Block::ListItem {
                            indent,
                            marker,
                            spans: std::mem::take(&mut current_spans),
                        });
                    }
                }
                TagEnd::List(_) => {
                    list_stack.pop();
                }
                TagEnd::Link => {
                    if let Some(url) = link_url.take()
                        && !url.is_empty()
                    {
                        // Show the destination (the UI isn't clickable) as part of
                        // the link, in the link colour — not as plain body text.
                        current_spans.push(Span::Link(format!(" ({url})")));
                    }
                }
                TagEnd::Image => image_depth = image_depth.saturating_sub(1),
                TagEnd::CodeBlock => {
                    if let ParsingBlock::CodeBlock { content } =
                        std::mem::replace(&mut current_block, ParsingBlock::None)
                    {
                        blocks.push(Block::CodeSection { content });
                    }
                }
                TagEnd::Strong => is_bold = false,
                TagEnd::Emphasis => is_italic = false,
                _ => {}
            },
            // While inside an image tag, the text events are its alt text — we
            // already emitted a marker, so suppress them.
            Event::Text(text) if image_depth > 0 => {
                let _ = text;
            }
            Event::Text(text) => {
                let text = text.to_string();
                match &mut current_block {
                    ParsingBlock::CodeBlock { content } => content.push_str(&text),
                    ParsingBlock::Paragraph
                    | ParsingBlock::Heading(_)
                    | ParsingBlock::ListItem(..) => {
                        current_spans.push(if link_url.is_some() {
                            // Inside a link: colour the text as a link (its weight
                            // is secondary to its being a link).
                            Span::Link(text)
                        } else if is_bold && is_italic {
                            Span::BoldItalic(text)
                        } else if is_bold {
                            Span::Bold(text)
                        } else if is_italic {
                            Span::Italic(text)
                        } else {
                            Span::Normal(text)
                        });
                    }
                    ParsingBlock::None => {
                        blocks.push(Block::Paragraph(vec![Span::Normal(text)]));
                    }
                }
            }
            Event::Code(_) if image_depth > 0 => {}
            Event::Code(code) => {
                let code = code.to_string();
                match &mut current_block {
                    ParsingBlock::Paragraph
                    | ParsingBlock::Heading(_)
                    | ParsingBlock::ListItem(..) => current_spans.push(Span::Code(code)),
                    ParsingBlock::None => {
                        blocks.push(Block::Paragraph(vec![Span::Code(code)]));
                    }
                    _ => {}
                }
            }
            Event::SoftBreak | Event::HardBreak => match &mut current_block {
                ParsingBlock::CodeBlock { content } => content.push('\n'),
                // Preserve line breaks in body text (chat-style: a single newline
                // is a line break, not a space); the layout engine breaks on '\n'.
                // Paragraph separation (`\n\n`) is handled at the block level.
                ParsingBlock::Paragraph | ParsingBlock::ListItem(..) => {
                    current_spans.push(Span::Normal("\n".to_string()));
                }
                // A heading is a single-line title — collapse its breaks.
                ParsingBlock::Heading(_) => {
                    current_spans.push(Span::Normal(" ".to_string()));
                }
                _ => {}
            },
            _ => {}
        }
    }

    blocks
}

// ── Widget: render parsed blocks as styled views ──

/// The faces and colours [`markdown`] draws with. Bold/italic/mono are registered
/// [`FontId`] faces the app sets up; headings are the body family at larger sizes.
/// A single-face app points them all at one [`FontId`] ([`MarkdownStyle::plain`]).
#[derive(Clone)]
pub struct MarkdownStyle {
    pub body: FontId,
    pub bold: FontId,
    pub italic: FontId,
    pub bold_italic: FontId,
    pub mono: FontId,
    /// Faces for `#`, `##`, `###`+ headings (larger sizes); deeper levels reuse
    /// the last.
    pub heading: [FontId; 3],
    pub text: Color,
    pub code: Color,
    pub link: Color,
    pub code_bg: Color,
}

/// A link colour and a code-block background that read on the same surface as
/// `text`: inferred from the text's luminance, so the same call works in a dark
/// or a light theme (light text ⇒ dark surface, and vice-versa) instead of baking
/// in dark-theme literals. Override the [`MarkdownStyle`] fields for finer control.
fn link_and_code_bg(text: Color) -> (Color, Color) {
    let luminance = 0.299 * text.r + 0.587 * text.g + 0.114 * text.b;
    if luminance > 0.5 {
        // Light text → dark surface: a light-blue link, a faint white code box.
        (
            Color::rgb(0.40, 0.62, 1.0),
            Color::rgba(1.0, 1.0, 1.0, 0.06),
        )
    } else {
        // Dark text → light surface: a deeper-blue link, a faint black code box.
        (
            Color::rgb(0.10, 0.40, 0.85),
            Color::rgba(0.0, 0.0, 0.0, 0.06),
        )
    }
}

impl MarkdownStyle {
    /// Renders all text in one `font` and `text` colour (no weight/size
    /// variation) — for a single-face app. Register bold/italic/mono/heading
    /// faces and set the fields for richer output.
    pub fn plain(font: FontId, text: Color) -> Self {
        let (_, code_bg) = link_and_code_bg(text);
        Self {
            body: font,
            bold: font,
            italic: font,
            bold_italic: font,
            mono: font,
            heading: [font; 3],
            text,
            code: text,
            // Single-face: links aren't a distinct colour, but the code box still
            // reads on the surface the text colour implies.
            link: text,
            code_bg,
        }
    }

    /// Registers the markdown faces in `fonts` and returns a style that draws
    /// real **bold**/*italic* (and larger headings) from the system font's
    /// family. `body_size` sets the body text size; headings scale from it. Call
    /// once (it adds several faces); reuse the returned style for every
    /// [`markdown`] view. A missing system bold/italic variant degrades to the
    /// regular face rather than failing.
    pub fn system(fonts: &dyn FontManager, body_size: f32, text: Color) -> MarkdownStyle {
        let body = fonts.add(Face::system().size(body_size));
        let (link, code_bg) = link_and_code_bg(text);
        MarkdownStyle {
            body,
            bold: fonts.add(Face::system().bold().size(body_size)),
            italic: fonts.add(Face::system().italic().size(body_size)),
            bold_italic: fonts.add(Face::system().bold().italic().size(body_size)),
            // No dedicated mono face here: code reuses the body face (a real
            // monospace face can be registered and set on `mono`), set off by its
            // background box. (The system UI font is proportional, not monospaced.)
            mono: body,
            heading: [
                fonts.add(Face::system().bold().size(body_size * 1.6)),
                fonts.add(Face::system().bold().size(body_size * 1.35)),
                fonts.add(Face::system().bold().size(body_size * 1.15)),
            ],
            text,
            code: text,
            link,
            code_bg,
        }
    }

    fn heading_face(&self, level: usize) -> FontId {
        self.heading[level.min(self.heading.len() - 1)]
    }
}

/// Maps parsed [`Span`]s to styled [`TextSpan`]s via `style`'s faces. `base` is the
/// face for unstyled text; in a heading every non-code run takes `base` (the
/// already-bold, larger heading face), while in body text bold/italic select their
/// own faces.
fn md_spans(spans: &[Span], style: &MarkdownStyle, base: FontId, heading: bool) -> Vec<TextSpan> {
    spans
        .iter()
        .map(|s| {
            let (font, color) = match s {
                Span::Code(_) => (style.mono, style.code),
                // A link keeps its colour even in a heading; everything else in a
                // heading takes the (already bold, larger) heading face.
                Span::Link(_) => (if heading { base } else { style.body }, style.link),
                _ if heading => (base, style.text),
                Span::Bold(_) => (style.bold, style.text),
                Span::Italic(_) => (style.italic, style.text),
                Span::BoldItalic(_) => (style.bold_italic, style.text),
                Span::Normal(_) => (base, style.text),
            };
            TextSpan {
                text: s.text().to_string(),
                font,
                color,
            }
        })
        .collect()
}

/// Renders one parsed [`Block`] as a boxed view.
fn render_md_block<State: 'static>(block: Block, style: &MarkdownStyle) -> Box<dyn AnyView<State>> {
    match block {
        Block::Paragraph(spans) => rich_text(md_spans(&spans, style, style.body, false)).boxed(),
        Block::Heading { level, spans } => {
            let face = style.heading_face(level.saturating_sub(1));
            rich_text(md_spans(&spans, style, face, true)).boxed()
        }
        Block::CodeSection { content } => {
            let code = content.strip_suffix('\n').unwrap_or(&content).to_string();
            background(
                style.code_bg,
                padding(8.0, rich_text(vec![span(code, style.mono, style.code)])),
            )
            .boxed()
        }
        Block::ListItem {
            indent,
            marker,
            spans,
        } => {
            let prefix = match marker {
                ListMarker::Bullet => "• ".to_string(),
                ListMarker::Number(n) => format!("{n}. "),
            };
            let mut runs = vec![TextSpan {
                text: prefix,
                font: style.body,
                color: style.text,
            }];
            runs.extend(md_spans(&spans, style, style.body, false));
            padding(16.0 * (indent as f32 + 1.0), rich_text(runs)).boxed()
        }
    }
}

/// Renders CommonMark `source` as a column of styled block views — headings,
/// paragraphs (with **bold**/*italic*/`code`, links, images), fenced code blocks
/// and (possibly ordered/nested) lists — using the faces/colours in `style`. The
/// display side of rich text (agents speak markdown); pair it with a `text_area` for
/// the input side. Wrap in [`default_2d::reactive::scroll`] for a long document.
/// Parsing is [`parse`]; this renders its [`Block`]s, so an app can share the parser
/// and bring its own renderer.
pub fn markdown<State: 'static>(
    source: &str,
    style: MarkdownStyle,
) -> Column<Vec<Box<dyn AnyView<State>>>> {
    markdown_blocks(&parse(source), &style)
}

/// Renders already-[`parse`]d [`Block`]s — so a caller can parse a document once
/// and re-render it every frame (cheap) instead of re-parsing each frame via
/// [`markdown`]. Identical output to `markdown(source, style)` for `parse(source)`.
pub fn markdown_blocks<State: 'static>(
    blocks: &[Block],
    style: &MarkdownStyle,
) -> Column<Vec<Box<dyn AnyView<State>>>> {
    let views = blocks
        .iter()
        .map(|block| render_md_block(block.clone(), style))
        .collect();
    column(views)
}

#[cfg(test)]
#[path = "markdown_test.rs"]
mod markdown_test;
