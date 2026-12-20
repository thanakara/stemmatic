//! S11 input formats (Parquet / Arrow IPC tables, safetensors) and lineage end to end.

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow_array::builder::{FixedSizeListBuilder, Float32Builder, ListBuilder};
use arrow_array::{ArrayRef, Float64Array, LargeStringArray, RecordBatch, StringArray};
use arrow_ipc::CompressionType;
use arrow_ipc::writer::{FileWriter, IpcWriteOptions};
use arrow_schema::{DataType, Field, Schema};
use stemmatic_core::ingest::MatrixFile;
use stemmatic_core::table::Table;
use stemmatic_core::{
    AddOptions, CommitOptions, Error, Lineage, add, add_with_lineage, commit, resolve,
};

mod common;

fn bad_file<T: std::fmt::Debug>(r: stemmatic_core::Result<T>) -> String {
    match r {
        Err(Error::BadFile { message, .. }) => message,
        other => panic!("expected BadFile, got {other:?}"),
    }
}

fn message() -> CommitOptions {
    CommitOptions {
        message: "m".into(),
        ..CommitOptions::default()
    }
}

/// 3 rows x 4 dims: row r = [4r, 4r+1, 4r+2, 4r+3] / 2.
fn rows() -> Vec<[f32; 4]> {
    (0..3)
        .map(|r| std::array::from_fn(|j| (4 * r + j) as f32 / 2.0))
        .collect()
}

fn fixed_list() -> ArrayRef {
    let mut b = FixedSizeListBuilder::new(Float32Builder::new(), 4)
        .with_field(Arc::new(Field::new("item", DataType::Float32, false)));
    for row in rows() {
        b.values().append_slice(&row);
        b.append(true);
    }
    Arc::new(b.finish())
}

fn var_list(lens: [usize; 3]) -> ArrayRef {
    let mut b = ListBuilder::new(Float32Builder::new());
    for (row, len) in rows().into_iter().zip(lens) {
        b.values().append_slice(&row[..len]);
        b.append(true);
    }
    Arc::new(b.finish())
}

fn batch(columns: Vec<(&str, ArrayRef)>) -> RecordBatch {
    let fields: Vec<Field> = columns
        .iter()
        .map(|(n, a)| Field::new(*n, a.data_type().clone(), true))
        .collect();
    RecordBatch::try_new(
        Arc::new(Schema::new(fields)),
        columns.into_iter().map(|(_, a)| a).collect(),
    )
    .unwrap()
}

fn ids() -> ArrayRef {
    Arc::new(StringArray::from(vec!["c", "a", "b"]))
}

fn hex(byte: u8) -> String {
    format!("{byte:02x}").repeat(32)
}

fn write_parquet(dir: &Path, name: &str, b: &RecordBatch) -> PathBuf {
    let path = dir.join(name);
    let mut w =
        parquet::arrow::ArrowWriter::try_new(File::create(&path).unwrap(), b.schema(), None)
            .unwrap();
    w.write(b).unwrap();
    w.close().unwrap();
    path
}

fn write_ipc(dir: &Path, name: &str, b: &RecordBatch) -> PathBuf {
    write_ipc_compressed(dir, name, b, None)
}

fn write_ipc_compressed(
    dir: &Path,
    name: &str,
    b: &RecordBatch,
    compression: Option<CompressionType>,
) -> PathBuf {
    let path = dir.join(name);
    let options = IpcWriteOptions::default()
        .try_with_compression(compression)
        .unwrap();
    let file = File::create(&path).unwrap();
    let mut w = FileWriter::try_new_with_options(file, &b.schema(), options).unwrap();
    w.write(b).unwrap();
    w.finish().unwrap();
    path
}

#[test]
fn parquet_and_arrow_tables_with_lineage() {
    let dir = tempfile::tempdir().unwrap();
    let text: ArrayRef = Arc::new(StringArray::from(vec![Some("hello"), None, Some("world")]));
    let source: ArrayRef = Arc::new(StringArray::from(vec![Some(hex(1)), Some(hex(2)), None]));
    let b = batch(vec![
        ("id", ids()),
        ("vector", fixed_list()),
        ("text", text),
        ("source_hash", source),
    ]);

    for path in [
        write_parquet(dir.path(), "t.parquet", &b),
        write_ipc(dir.path(), "t.arrow", &b),
    ] {
        let t = Table::read(&path).unwrap();
        assert_eq!(t.ids, ["c", "a", "b"]);
        assert_eq!(t.dims, 4);
        assert_eq!(&t.vectors[..], rows().concat().as_slice());
        assert_eq!(t.lineage.len(), 3);
        assert_eq!(t.lineage[0].text.as_deref(), Some("hello"));
        assert_eq!(t.lineage[1].text, None);
        assert_eq!(t.lineage[0].source_hash, Some([1; 32]));
        assert_eq!(t.lineage[2].source_hash, None);
    }
}

#[test]
fn variable_lists_large_strings_and_no_lineage() {
    let dir = tempfile::tempdir().unwrap();
    let large_ids: ArrayRef = Arc::new(LargeStringArray::from(vec!["x", "y", "z"]));
    let b = batch(vec![
        ("chunk_id", large_ids),
        ("embedding", var_list([4, 4, 4])),
    ]);
    let t = Table::read(&write_parquet(dir.path(), "v.parquet", &b)).unwrap();
    assert_eq!(t.ids, ["x", "y", "z"]);
    assert_eq!(&t.vectors[..], rows().concat().as_slice());
    assert!(t.lineage.is_empty());
}

#[test]
fn bad_tables_are_rejected_clearly() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let ragged = batch(vec![("id", ids()), ("vector", var_list([4, 3, 4]))]);
    assert!(bad_file(Table::read(&write_parquet(d, "r.parquet", &ragged))).contains("row 1 has 3"));

    let mut b = ListBuilder::new(arrow_array::builder::Float64Builder::new());
    for _ in 0..3 {
        b.values().append_slice(&[0.0; 4]);
        b.append(true);
    }
    let f64s = batch(vec![("id", ids()), ("vector", Arc::new(b.finish()))]);
    assert!(
        bad_file(Table::read(&write_parquet(d, "f.parquet", &f64s))).contains("cast to float32")
    );

    let no_id = batch(vec![("name", ids()), ("vector", fixed_list())]);
    assert!(bad_file(Table::read(&write_parquet(d, "n.parquet", &no_id))).contains("`id`"));

    let not_vec = batch(vec![
        ("id", ids()),
        ("vector", Arc::new(Float64Array::from(vec![1.0; 3]))),
    ]);
    assert!(
        bad_file(Table::read(&write_parquet(d, "s.parquet", &not_vec))).contains("list of float32")
    );

    let short_hash: ArrayRef = Arc::new(StringArray::from(vec!["abcd"; 3]));
    let h = batch(vec![
        ("id", ids()),
        ("vector", fixed_list()),
        ("text_hash", short_hash),
    ]);
    assert!(bad_file(Table::read(&write_parquet(d, "h.parquet", &h))).contains("64 hex"));

    fs::write(d.join("junk.parquet"), b"not parquet").unwrap();
    assert!(bad_file(Table::read(&d.join("junk.parquet"))).contains("parquet"));
}

/// pyarrow writes `.feather` LZ4-compressed by default; zstd is the other IPC codec.
#[test]
fn compressed_arrow_tables() {
    let dir = tempfile::tempdir().unwrap();
    let b = batch(vec![("id", ids()), ("vector", fixed_list())]);
    for (name, codec) in [
        ("t.feather", CompressionType::LZ4_FRAME),
        ("t.arrow", CompressionType::ZSTD),
    ] {
        let t = Table::read(&write_ipc_compressed(dir.path(), name, &b, Some(codec))).unwrap();
        assert_eq!(t.ids, ["c", "a", "b"]);
        assert_eq!(&t.vectors[..], rows().concat().as_slice());
    }
}

/// An error in a batch (here a damaged LZ4 frame) names the file, like the other table errors.
#[test]
fn a_bad_batch_names_the_file() {
    let dir = tempfile::tempdir().unwrap();
    let n = 1000;
    let ids: ArrayRef = Arc::new(StringArray::from_iter_values(
        (0..n).map(|i| format!("{i:04}")),
    ));
    let mut v = FixedSizeListBuilder::new(Float32Builder::new(), 4);
    for _ in 0..n {
        v.values().append_slice(&[0.5; 4]);
        v.append(true);
    }
    let b = batch(vec![("id", ids), ("vector", Arc::new(v.finish()))]);
    let path = write_ipc_compressed(
        dir.path(),
        "t.feather",
        &b,
        Some(CompressionType::LZ4_FRAME),
    );

    // Break the magic of every LZ4 frame: the schema still opens, decoding a batch fails.
    let mut bytes = fs::read(&path).unwrap();
    let magic = [0x04, 0x22, 0x4d, 0x18];
    let at: Vec<usize> = (0..bytes.len() - 3)
        .filter(|&i| bytes[i..i + 4] == magic)
        .collect();
    assert!(!at.is_empty(), "no LZ4 frame found");
    for i in at {
        bytes[i] = 0;
    }
    fs::write(&path, bytes).unwrap();
    match Table::read(&path) {
        Err(Error::BadFile { path: p, .. }) => assert_eq!(p, path),
        other => panic!("expected BadFile, got {other:?}"),
    }
}

/// A safetensors file with the given tensors (name, dtype, shape, raw bytes).
fn safetensors(path: &Path, tensors: &[(&str, &str, [usize; 2], Vec<u8>)]) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let begin = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            (*name).into(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [begin, data.len()]}),
        );
    }
    let mut json = serde_json::to_vec(&header).unwrap();
    json.resize(json.len().div_ceil(8) * 8, b' '); // keep data 8-byte aligned, like the spec
    let mut file = (json.len() as u64).to_le_bytes().to_vec();
    file.extend(json);
    file.extend(data);
    fs::write(path, file).unwrap();
}

fn f32_bytes() -> Vec<u8> {
    rows()
        .concat()
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect()
}

#[test]
fn safetensors_embeddings_tensor() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("e.safetensors");
    safetensors(
        &path,
        &[
            ("other", "F32", [1, 4], vec![0; 16]),
            ("embeddings", "F32", [3, 4], f32_bytes()),
        ],
    );
    let m = MatrixFile::open(&path).unwrap();
    assert_eq!((m.rows(), m.dims()), (3, 4));
    assert_eq!(
        &m.read_rows(0, m.rows()).unwrap()[..],
        rows().concat().as_slice()
    );

    let only = dir.path().join("only.safetensors");
    safetensors(&only, &[("vecs", "F32", [3, 4], f32_bytes())]);
    assert_eq!(MatrixFile::open(&only).unwrap().rows(), 3);
}

#[test]
fn safetensors_rejections() {
    let dir = tempfile::tempdir().unwrap();
    let p = |n: &str| dir.path().join(n);
    safetensors(
        &p("two.safetensors"),
        &[
            ("a", "F32", [3, 4], f32_bytes()),
            ("b", "F32", [3, 4], f32_bytes()),
        ],
    );
    assert!(bad_file(MatrixFile::open(&p("two.safetensors"))).contains("embeddings"));
    safetensors(
        &p("f16.safetensors"),
        &[("embeddings", "F16", [3, 4], vec![0; 24])],
    );
    assert!(bad_file(MatrixFile::open(&p("f16.safetensors"))).contains("F16"));
    safetensors(
        &p("short.safetensors"),
        &[("embeddings", "F32", [3, 4], vec![0; 40])],
    );
    assert!(bad_file(MatrixFile::open(&p("short.safetensors"))).contains("does not match"));
    fs::write(p("tiny.safetensors"), b"abc").unwrap();
    assert!(bad_file(MatrixFile::open(&p("tiny.safetensors"))).contains("too short"));
}

/// A safetensors file with one `embeddings` entry written as given, then `data`.
fn raw_safetensors(path: &Path, shape: &str, offsets: impl Fn(u64) -> String, data: &[u8]) {
    // The entry's length can't depend on the offsets it holds: pad to a fixed width.
    let entry = |offsets: &str| {
        format!(r#"{{"embeddings":{{"dtype":"F32","shape":{shape},"data_offsets":{offsets}}}}}"#)
    };
    let width = entry(&offsets(0)).len() + 64;
    let mut json = entry(&offsets(width as u64));
    json.extend(std::iter::repeat_n(' ', width - json.len()));
    let mut file = (width as u64).to_le_bytes().to_vec();
    file.extend(json.as_bytes());
    file.extend(data);
    fs::write(path, file).unwrap();
}

/// Offsets and shapes are checked, not wrapped, truncated or filtered (A13).
#[test]
fn safetensors_offsets_and_shape_are_checked() {
    let dir = tempfile::tempdir().unwrap();
    let p = |n: &str| dir.path().join(n);
    let data = f32_bytes(); // 3 x 4
    let ok = |_| "[0,48]".to_owned();
    raw_safetensors(&p("ok.safetensors"), "[3,4]", ok, &data);
    assert_eq!(MatrixFile::open(&p("ok.safetensors")).unwrap().rows(), 3);

    // data_offsets that wrap around to the start of the file (its header).
    let wrap = |header_len: u64| {
        let begin = u64::MAX - (8 + header_len) + 1;
        format!("[{begin},{}]", begin.saturating_add(48)) // saturates only in the width probe
    };
    raw_safetensors(&p("wrap.safetensors"), "[3,4]", wrap, &data);
    assert_eq!(
        bad_file(MatrixFile::open(&p("wrap.safetensors"))),
        r#"tensor "embeddings" has bad data_offsets"#
    );

    // rows * dims * 4 = 2^67: wraps to 0 bytes.
    let big = format!("[{},8]", 1u64 << 62);
    raw_safetensors(&p("big.safetensors"), &big, |_| "[0,0]".into(), &data);
    assert_eq!(
        bad_file(MatrixFile::open(&p("big.safetensors"))),
        format!(r#"tensor "embeddings" shape {big} overflows"#)
    );

    for shape in [r#"[3,"x",4]"#, "[3.0,4]", "[-3,4]", "[3,0]", "[12]", "3"] {
        raw_safetensors(&p("shape.safetensors"), shape, ok, &data);
        assert_eq!(
            bad_file(MatrixFile::open(&p("shape.safetensors"))),
            format!(r#"tensor "embeddings" must be 2-D and non-empty, shape {shape}"#)
        );
    }
    for offsets in ["[0]", "[0,48.0]", "[-1,47]", r#"[0,"48"]"#] {
        raw_safetensors(&p("off.safetensors"), "[3,4]", |_| offsets.into(), &data);
        assert_eq!(
            bad_file(MatrixFile::open(&p("off.safetensors"))),
            r#"tensor "embeddings" has bad data_offsets"#
        );
    }
}

#[test]
fn lineage_flows_through_add_and_commit() {
    let dir = tempfile::tempdir().unwrap();
    let store = common::init(dir.path());
    let lineage = vec![
        Lineage {
            text: Some("alpha".into()),
            source_hash: Some([9; 32]),
            ..Lineage::default()
        },
        Lineage::default(),
    ];
    let opts = AddOptions::default();
    add_with_lineage(
        &store,
        &["a", "b"],
        vec![0.0f32; 4].into(),
        2,
        lineage.clone(),
        &opts,
    )
    .unwrap();
    commit(&store, &message()).unwrap();
    let c = stemmatic_core::Commit::read(&store, resolve(&store, "HEAD").unwrap()).unwrap();
    let recs = c.records(&store).unwrap();
    assert_eq!(recs[0].text_hash, Some(*blake3::hash(b"alpha").as_bytes()));
    assert_eq!(recs[0].source_hash, Some([9; 32]));
    assert_eq!(recs[0].text, None, "text is not kept without store_text");
    assert_eq!((recs[1].text_hash, recs[1].source_hash), (None, None));

    let keep = AddOptions {
        store_text: true,
        ..AddOptions::default()
    };
    add_with_lineage(
        &store,
        &["a"],
        vec![1.0f32; 2].into(),
        2,
        lineage[..1].to_vec(),
        &keep,
    )
    .unwrap();
    add(&store, &["b"], vec![2.0f32; 2].into(), 2, &opts).unwrap();
    commit(&store, &message()).unwrap();
    let c = stemmatic_core::Commit::read(&store, resolve(&store, "HEAD").unwrap()).unwrap();
    let recs = c.records(&store).unwrap();
    assert_eq!(
        recs[0].text.as_deref(),
        Some("alpha"),
        "kept with store_text"
    );

    let wrong = add_with_lineage(&store, &["z"], vec![0.0f32; 2].into(), 2, lineage, &opts);
    assert!(matches!(wrong, Err(Error::InvalidInput(m)) if m.contains("lineage")));
}

/// Tables stream into shards a batch at a time: batch and shard boundaries don't line up
/// (7 batches of 5 rows, 4-row shards, 3 writers), yet every row lands intact.
#[test]
fn multi_batch_tables_stream_into_shards() {
    let dir = tempfile::tempdir().unwrap();
    let row = |i: usize| [i as f32, i as f32 + 0.5, -(i as f32)];
    let batches: Vec<RecordBatch> = (0..7)
        .map(|b| {
            let mut v = FixedSizeListBuilder::new(Float32Builder::new(), 3)
                .with_field(Arc::new(Field::new("item", DataType::Float32, false)));
            for i in b * 5..b * 5 + 5 {
                v.values().append_slice(&row(i));
                v.append(true);
            }
            let ids: ArrayRef = Arc::new(StringArray::from_iter_values(
                (b * 5..b * 5 + 5).map(|i| format!("id{i:02}")),
            ));
            batch(vec![("id", ids), ("vector", Arc::new(v.finish()))])
        })
        .collect();
    let schema = batches[0].schema();
    let ipc = dir.path().join("t.arrow");
    let mut w =
        arrow_ipc::writer::FileWriter::try_new(File::create(&ipc).unwrap(), &schema).unwrap();
    let parquet = dir.path().join("t.parquet");
    let props = parquet::file::properties::WriterProperties::builder()
        .set_max_row_group_row_count(Some(6))
        .build();
    let mut p =
        parquet::arrow::ArrowWriter::try_new(File::create(&parquet).unwrap(), schema, Some(props))
            .unwrap();
    for b in &batches {
        w.write(b).unwrap();
        p.write(b).unwrap();
    }
    w.finish().unwrap();
    p.close().unwrap();

    let opts = AddOptions {
        rows_per_shard: Some(4),
        threads: 3,
        ..AddOptions::default()
    };
    for path in [ipc, parquet] {
        let store = common::init(&dir.path().join(path.extension().unwrap()));
        let report = stemmatic_core::add_file(&store, &path, None, &opts).unwrap();
        assert_eq!((report.rows, report.shards.len()), (35, 9));
        commit(&store, &message()).unwrap();
        let v = stemmatic_core::vectors(&store, resolve(&store, "HEAD").unwrap()).unwrap();
        let want: Vec<f32> = (0..35).flat_map(row).collect();
        assert_eq!(v.values, want, "{}", path.display());
    }
}
