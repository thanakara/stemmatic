//! Eval sets for `diff --eval`: named query sets stored as `.qvr/evals/<name>.json`.
//!
//! An eval set holds query ids (with optional text), a default `k`, and one query matrix per
//! embedding space, keyed by the space fingerprint (`Commit::space.fingerprint`), so the same
//! queries can be compared across models. `evals/` is optional and outside the object store:
//! gc and remotes ignore it, and the format stays v1.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::commit::CommitSpace;
use crate::error::{Error, IoContext, Result};
use crate::store::Store;

const DIR: &str = "evals";
const MAX_NAME: usize = 100;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalQuery {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalSet {
    /// Taken from the file name when the JSON leaves it out.
    #[serde(default)]
    pub name: String,
    /// Results compared per query.
    #[serde(default = "default_k")]
    pub k: usize,
    pub queries: Vec<EvalQuery>,
    /// Space fingerprint → one vector per query, in `queries` order.
    pub vectors: BTreeMap<String, Vec<Vec<f32>>>,
}

fn default_k() -> usize {
    10
}

impl EvalSet {
    /// Check the name, `k`, unique query ids, and that every matrix has one finite row per
    /// query, all of one width.
    pub fn validate(&self) -> Result<()> {
        validate_name(&self.name)?;
        let bad = |message: String| {
            Err(Error::InvalidInput(format!(
                "eval set {:?}: {message}",
                self.name
            )))
        };
        if self.k == 0 {
            return bad("k must be at least 1".into());
        }
        if self.queries.is_empty() {
            return bad("no queries".into());
        }
        let mut seen = HashSet::with_capacity(self.queries.len());
        for q in &self.queries {
            if q.id.is_empty() {
                return bad("empty query id".into());
            }
            if !seen.insert(q.id.as_str()) {
                return bad(format!("duplicate query id {:?}", q.id));
            }
        }
        if self.vectors.is_empty() {
            return bad("no query vectors".into());
        }
        for (fp, rows) in &self.vectors {
            if !is_fingerprint(fp) {
                return bad(format!(
                    "{fp:?} is not a space fingerprint (64 lowercase hex characters)"
                ));
            }
            if rows.len() != self.queries.len() {
                return bad(format!(
                    "space {fp:.12} has {} vectors for {} queries",
                    rows.len(),
                    self.queries.len()
                ));
            }
            let dims = rows[0].len();
            for (q, row) in self.queries.iter().zip(rows) {
                if dims == 0 || row.len() != dims {
                    return bad(format!(
                        "space {fp:.12}: query {:?} has {} dims, the first has {dims}",
                        q.id,
                        row.len()
                    ));
                }
                if !row.iter().all(|x| x.is_finite()) {
                    return bad(format!(
                        "space {fp:.12}: query {:?} has a non-finite value",
                        q.id
                    ));
                }
            }
        }
        Ok(())
    }

    /// The query matrix for `space`, row-major in `queries` order, ready for `top_k`.
    pub fn vectors_for(&self, space: &CommitSpace) -> Result<Vec<f32>> {
        let rows = self
            .vectors
            .get(&space.fingerprint)
            .ok_or_else(|| Error::EvalSpaceMissing {
                eval: self.name.clone(),
                fingerprint: space.fingerprint.clone(),
                space: describe(space),
            })?;
        if let Some(row) = rows.iter().find(|r| r.len() != space.space.dims) {
            return Err(Error::InvalidInput(format!(
                "eval set {:?}: space {:.12} has {} dims, the commit has {}",
                self.name,
                space.fingerprint,
                row.len(),
                space.space.dims
            )));
        }
        Ok(rows.concat())
    }
}

/// A space fingerprint: 64 lowercase hex characters (blake3).
pub fn is_fingerprint(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn describe(space: &CommitSpace) -> String {
    let s = &space.space;
    let model = match &s.model {
        Some(m) => match &m.revision {
            Some(rev) => format!("{}@{rev}", m.name),
            None => m.name.clone(),
        },
        None => "no model".into(),
    };
    format!("{model}, {} dims", s.dims)
}

/// A name usable as a file name everywhere: ASCII letters, digits, `.`, `_`, `-`, starting
/// with a letter or digit.
fn validate_name(name: &str) -> Result<()> {
    let ok = name.len() <= MAX_NAME
        && name
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_alphanumeric())
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
    if ok {
        Ok(())
    } else {
        Err(Error::InvalidInput(format!(
            "invalid eval set name {name:?} (letters, digits, '.', '_', '-'; up to {MAX_NAME})"
        )))
    }
}

fn stored_path(store: &Store, name: &str) -> PathBuf {
    store.root().join(DIR).join(format!("{name}.json"))
}

/// Parse an eval set file without validating it (`save` and `load` validate). A missing
/// `name` defaults to the file stem.
pub fn read(path: &Path) -> Result<EvalSet> {
    let bytes = fs::read(path).at(path)?;
    let mut set: EvalSet = serde_json::from_slice(&bytes).map_err(|e| Error::BadFile {
        path: path.to_path_buf(),
        message: format!("not an eval set: {e}"),
    })?;
    if set.name.is_empty() {
        set.name = path
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
    }
    Ok(set)
}

/// The eval set named `name_or_path` in `.qvr/evals/`, or else the file at that path.
pub fn load(store: &Store, name_or_path: &str) -> Result<EvalSet> {
    let stored = validate_name(name_or_path)
        .ok()
        .map(|()| stored_path(store, name_or_path))
        .filter(|p| p.is_file());
    let path = match stored {
        Some(p) => p,
        None if Path::new(name_or_path).is_file() => PathBuf::from(name_or_path),
        None => return Err(Error::UnknownEval(name_or_path.to_owned())),
    };
    let set = read(&path)?;
    set.validate()?;
    Ok(set)
}

/// Validate `set` and write it to `.qvr/evals/<name>.json` atomically. An existing set of
/// that name is replaced only with `force`.
pub fn save(store: &Store, set: &EvalSet, force: bool) -> Result<PathBuf> {
    set.validate()?;
    let path = stored_path(store, &set.name);
    if !force && path.exists() {
        return Err(Error::EvalExists(set.name.clone()));
    }
    let mut json = serde_json::to_vec(set).expect("eval set serializes");
    json.push(b'\n');
    store.write_atomic(&path, &json)?;
    Ok(path)
}

/// Names of the stored eval sets, sorted.
pub fn list(store: &Store) -> Result<Vec<String>> {
    let dir = store.root().join(DIR);
    let entries = match fs::read_dir(&dir) {
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        r => r.at(&dir)?,
    };
    let mut names = Vec::new();
    for entry in entries {
        let path = entry.at(&dir)?.path();
        if path.extension().is_some_and(|e| e == "json")
            && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
            && validate_name(stem).is_ok()
        {
            names.push(stem.to_owned());
        }
    }
    names.sort();
    Ok(names)
}
