//! Shared by the integration tests (`mod common;`): stores ready for `add`, which needs the
//! branch's model configured.
#![allow(dead_code)]

use stemmatic_core::{Model, ModelResolver, Result, Store, set_model};

/// The local model test stores are configured with.
pub const MODEL: &str = "test/model@r1";

/// Tests never touch the network: only local models are configured.
struct NoHub;

impl ModelResolver for NoHub {
    fn resolve(&self, name: &str, _: Option<&str>) -> Result<String> {
        panic!("tests never look up {name} on the Hub");
    }
}

/// Configure the current branch's model as the local `spec` (`NAME@REV`).
pub fn configure(store: &Store, spec: &str) {
    try_configure(store, spec).unwrap();
}

pub fn try_configure(store: &Store, spec: &str) -> Result<Model> {
    set_model(store, Model::parse(spec), true, &NoHub)
}

/// A new store in `dir` with `main` configured as [`MODEL`].
pub fn init(dir: &std::path::Path) -> Store {
    let store = Store::init(dir).unwrap();
    configure(&store, MODEL);
    store
}

/// A new store in a temporary directory, `main` configured as [`MODEL`].
pub fn tmp_store() -> (tempfile::TempDir, Store) {
    let dir = tempfile::tempdir().unwrap();
    let store = init(dir.path());
    (dir, store)
}
