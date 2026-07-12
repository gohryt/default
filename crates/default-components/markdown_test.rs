//! Tests for `markdown`.

use crate::markdown::*;

#[test]
fn parses_headings_spans_and_ordered_lists() {
    let blocks = parse("# Title\n\nHello **bold** and `code`.\n\n1. one\n2. two\n");
    assert_eq!(
        blocks.len(),
        4,
        "one heading, paragraph, and two list items"
    );
    let Block::Heading { level, spans } = &blocks[0] else {
        panic!("expected a heading, got {:?}", blocks[0]);
    };
    assert_eq!(*level, 1);
    assert_eq!(spans.len(), 1);
    assert!(matches!(&spans[0], Span::Normal(text) if text == "Title"));
    // The paragraph carries a Bold and a Code span.
    let Block::Paragraph(spans) = &blocks[1] else {
        panic!("expected a paragraph, got {:?}", blocks[1]);
    };
    assert!(matches!(&spans[0], Span::Normal(text) if text == "Hello "));
    assert!(matches!(&spans[1], Span::Bold(text) if text == "bold"));
    assert!(matches!(&spans[2], Span::Normal(text) if text == " and "));
    assert!(matches!(&spans[3], Span::Code(text) if text == "code"));
    // Ordered list items keep their numbers.
    assert!(matches!(
        blocks[2],
        Block::ListItem {
            marker: ListMarker::Number(1),
            ..
        }
    ));
    assert!(matches!(
        blocks[3],
        Block::ListItem {
            marker: ListMarker::Number(2),
            ..
        }
    ));
}

#[test]
fn code_blocks_and_links() {
    let blocks = parse("```\nfn x() {}\n```\n\n[site](http://example.com)\n");
    assert_eq!(blocks.len(), 2);
    assert!(matches!(
        &blocks[0],
        Block::CodeSection { content } if content == "fn x() {}\n"
    ));
    // A link appends its URL as plain text.
    let Block::Paragraph(spans) = &blocks[1] else {
        panic!("expected a paragraph");
    };
    assert_eq!(spans.len(), 2);
    assert!(matches!(&spans[0], Span::Link(text) if text == "site"));
    assert!(matches!(&spans[1], Span::Link(text) if text == " (http://example.com)"));
}
