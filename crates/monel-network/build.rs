use std::{
    env, fs,
    io::{self, Write},
    path::{Path, PathBuf},
};

const LAYERS: usize = 5;
const BUCKETS_PER_LAYER: usize = 256;
const ABSENT: u32 = u32::MAX;

fn main() {
    let crate_directory = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("manifest path"));
    let source_directory = crate_directory.join("../../third_party/hstspreload/hstspreload");
    let source = source_directory.join("__init__.py");
    let database = source_directory.join("hstspreload.bin");
    let output_directory = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo output path"));

    let generated_source = fs::read_to_string(&source).expect("read pinned HSTS metadata");
    let database_length = fs::metadata(&database)
        .expect("read pinned HSTS database metadata")
        .len();
    let entries = parse_jump_table(&generated_source);
    validate_entries(&entries, database_length);
    write_jump_table(&output_directory.join("hsts-jump-table.bin"), &entries);
    write_gtlds(
        &output_directory.join("hsts-include-subdomains-gtlds.bin"),
        &parse_gtlds(&generated_source),
    );

    let mut stdout = io::stdout().lock();
    stdout
        .write_all(format!("cargo:rerun-if-changed={}\n", source.display()).as_bytes())
        .expect("write Cargo metadata");
    stdout
        .write_all(format!("cargo:rerun-if-changed={}\n", database.display()).as_bytes())
        .expect("write Cargo metadata");
}

fn parse_jump_table(source: &str) -> Vec<Option<(u32, u32)>> {
    let table = section(source, "_JUMPTABLE = [", "]  # noqa: E501");
    let bytes = table.as_bytes();
    let mut entries = Vec::with_capacity(LAYERS * BUCKETS_PER_LAYER);
    let mut cursor = 0;
    while cursor < bytes.len() {
        if bytes[cursor..].starts_with(b"None") {
            entries.push(None);
            cursor += 4;
        } else if bytes[cursor] == b'(' {
            let close = table[cursor..]
                .find(')')
                .map(|relative| cursor + relative)
                .expect("unterminated HSTS jump tuple");
            let (offset, length) = table[cursor + 1..close]
                .split_once(',')
                .expect("malformed HSTS jump tuple");
            entries.push(Some((
                offset.trim().parse().expect("invalid HSTS jump offset"),
                length.trim().parse().expect("invalid HSTS jump length"),
            )));
            cursor = close + 1;
        } else {
            cursor += 1;
        }
    }
    assert_eq!(
        entries.len(),
        LAYERS * BUCKETS_PER_LAYER,
        "pinned HSTS jump table must have five complete layers"
    );
    entries
}

fn parse_gtlds(source: &str) -> Vec<&str> {
    let set = section(source, "_GTLD_INCLUDE_SUBDOMAINS = {", "}  # noqa: E501");
    let mut values = Vec::new();
    let mut remainder = set;
    while let Some(start) = remainder.find("b'") {
        remainder = &remainder[start + 2..];
        let end = remainder.find('\'').expect("unterminated HSTS gTLD");
        let value = &remainder[..end];
        assert!(
            value
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-'),
            "HSTS gTLD must be an ASCII DNS label"
        );
        values.push(value);
        remainder = &remainder[end + 1..];
    }
    assert!(!values.is_empty(), "pinned HSTS gTLD set must not be empty");
    values
}

fn section<'a>(source: &'a str, start: &str, end: &str) -> &'a str {
    let remainder = source
        .split_once(start)
        .map(|(_, remainder)| remainder)
        .expect("missing pinned HSTS metadata section");
    remainder
        .split_once(end)
        .map(|(section, _)| section)
        .expect("unterminated pinned HSTS metadata section")
}

fn validate_entries(entries: &[Option<(u32, u32)>], database_length: u64) {
    for &(offset, length) in entries.iter().flatten() {
        assert!(length > 0, "HSTS jump entry must not be empty");
        assert!(
            u64::from(offset) + u64::from(length) <= database_length,
            "HSTS jump entry exceeds the pinned database"
        );
    }
}

fn write_jump_table(path: &Path, entries: &[Option<(u32, u32)>]) {
    let mut output = Vec::with_capacity(entries.len() * 8);
    for entry in entries {
        let (offset, length) = entry.unwrap_or((ABSENT, 0));
        output.extend_from_slice(&offset.to_le_bytes());
        output.extend_from_slice(&length.to_le_bytes());
    }
    fs::write(path, output).expect("write compiled HSTS jump table");
}

fn write_gtlds(path: &Path, values: &[&str]) {
    let mut output = Vec::new();
    for value in values {
        output.extend_from_slice(value.as_bytes());
        output.push(0);
    }
    fs::write(path, output).expect("write compiled HSTS gTLD set");
}
