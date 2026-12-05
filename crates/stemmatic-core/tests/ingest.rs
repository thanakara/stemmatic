use std::fs;
use std::path::{Path, PathBuf};

use stemmatic_core::Error;
use stemmatic_core::ingest::{Ids, MatrixFile};

/// Real files written by numpy (see tests/data); values are `arange(12) * 0.5` as (3, 4).
fn data(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name)
}

fn expected() -> Vec<f32> {
    (0..12).map(|i| i as f32 * 0.5).collect()
}

fn bad_file(r: stemmatic_core::Result<impl std::fmt::Debug>) -> String {
    match r {
        Err(Error::BadFile { message, .. }) => message,
        other => panic!("expected BadFile, got {other:?}"),
    }
}

#[test]
fn reads_numpy_files_v1_v2_v3() {
    for v in 1..=3 {
        let npy = MatrixFile::open(&data(&format!("f32_3x4_v{v}.npy"))).unwrap();
        assert_eq!((npy.rows(), npy.dims()), (3, 4), "v{v}");
        assert_eq!(
            &npy.read_rows(0, 3).unwrap()[..],
            expected().as_slice(),
            "v{v}"
        );
        assert_eq!(
            &npy.read_rows(1, 2).unwrap()[..],
            &expected()[4..12],
            "v{v}"
        );
    }
}

#[test]
fn rejects_unsupported_arrays() {
    let m = bad_file(MatrixFile::open(&data("f64_3x4.npy")));
    assert!(m.contains("float32") && m.contains("<f8"), "{m}");
    let m = bad_file(MatrixFile::open(&data("f32_3x4_fortran.npy")));
    assert!(m.contains("Fortran"), "{m}");
    let m = bad_file(MatrixFile::open(&data("f32_12_1d.npy")));
    assert!(m.contains("2-D"), "{m}");
}

#[test]
fn rejects_damaged_files() {
    let dir = tempfile::tempdir().unwrap();
    let good = fs::read(data("f32_3x4_v1.npy")).unwrap();
    let write = |name: &str, bytes: &[u8]| {
        let p = dir.path().join(name);
        fs::write(&p, bytes).unwrap();
        p
    };

    let m = bad_file(MatrixFile::open(&write(
        "magic.npy",
        b"PK\x03\x04 not numpy",
    )));
    assert!(m.contains("magic"), "{m}");
    let m = bad_file(MatrixFile::open(&write(
        "short.npy",
        &good[..good.len() - 4],
    )));
    assert!(m.contains("data bytes"), "{m}");
    let m = bad_file(MatrixFile::open(&write(
        "long.npy",
        &[good.as_slice(), &[0; 4]].concat(),
    )));
    assert!(m.contains("data bytes"), "{m}");
    let m = bad_file(MatrixFile::open(&write("header.npy", &good[..40])));
    assert!(m.contains("truncated"), "{m}");

    let mut v9 = good.clone();
    v9[6] = 9;
    let m = bad_file(MatrixFile::open(&write("v9.npy", &v9)));
    assert!(m.contains("version"), "{m}");

    // Edit the shape in place at the byte level (the magic byte \x93 isn't valid UTF-8).
    let at = good.windows(6).position(|w| w == b"(3, 4)").unwrap();
    let mut empty = good[..128].to_vec();
    empty[at..at + 6].copy_from_slice(b"(0, 4)");
    let m = bad_file(MatrixFile::open(&write("empty.npy", &empty)));
    assert!(m.contains("empty"), "{m}");
}

fn ids_file(contents: &[u8]) -> (tempfile::TempDir, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("ids.txt");
    fs::write(&path, contents).unwrap();
    (dir, path)
}

#[test]
fn ids_accept_lf_crlf_bom_and_no_final_newline() {
    for text in [
        "a\nb\nc\n".as_bytes(),
        b"a\r\nb\r\nc\r\n",
        b"\xef\xbb\xbfa\nb\nc",
        b"a\nb\nc",
    ] {
        let (_d, p) = ids_file(text);
        let ids = Ids::read(&p, 3).unwrap();
        assert_eq!(ids.slice(0, 3), ["a", "b", "c"], "{text:?}");
    }
    let (_d, p) = ids_file("doc/1#0\ndoc/1#1 with spaces\nüñï\n".as_bytes());
    assert_eq!(Ids::read(&p, 3).unwrap().get(2), "üñï");
}

#[test]
fn ids_validation() {
    let (_d, p) = ids_file(b"a\nb\n");
    assert!(bad_file(Ids::read(&p, 3)).contains("2 ids for 3 vectors"));
    let (_d, p) = ids_file(b"a\nb\na\n");
    let m = bad_file(Ids::read(&p, 3));
    assert!(m.contains("line 3") && m.contains("first on line 1"), "{m}");
    let (_d, p) = ids_file(b"a\n\nc\n");
    assert!(bad_file(Ids::read(&p, 3)).contains("line 2: empty id"));
    let (_d, p) = ids_file(b"");
    assert!(bad_file(Ids::read(&p, 2)).contains("0 ids for 2 vectors"));
    let (_d, p) = ids_file(b"ok\n\xff\xfe\n");
    assert!(bad_file(Ids::read(&p, 2)).contains("UTF-8"));
}
