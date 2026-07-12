#![cfg(windows)]

use default_host::FileFilter;

use crate::{dialog::build_filters, wide};

fn filter(name: &str, extensions: &[&str]) -> FileFilter {
    FileFilter {
        name: name.to_string(),
        extensions: extensions
            .iter()
            .map(|extension| extension.to_string())
            .collect(),
    }
}

#[test]
fn builds_name_and_spec_pairs() {
    let built = build_filters(&[
        filter("Images", &["png", "jpg"]),
        filter("All files", &["*"]),
    ]);
    assert_eq!(built.len(), 2);
    assert_eq!(built[0], (wide("Images"), wide("*.png;*.jpg")));
    assert_eq!(built[1], (wide("All files"), wide("*.*")));
}

#[test]
fn no_filters_is_empty() {
    assert!(build_filters(&[]).is_empty());
}
