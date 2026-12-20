//! A branch's model, set once in `.stem/config.toml` (`[branch."<name>"] model = "NAME@SHA"`)
//! and pinned on the Hub, so `add` and `commit` need nothing remembered.
//!
//! stemmatic keeps the section in step as branches move: a new branch takes its start commit's
//! model (`checkout -b` on an unborn branch copies the section), promote, rollback, fast-forward
//! merges and pulls set it to the new tip's, and deleting a branch removes it. An orphan
//! starts without a model, and an unborn branch HEAD leaves loses its model. Other keys in a
//! section are the user's: only deleting the branch removes them.

use crate::commit::Commit;
use crate::error::{Error, Result};
use crate::id::ObjectId;
use crate::index::{Index, Model, describe_model};
use crate::refs::Head;
use crate::store::Store;

/// Turns a model name and optional revision into the full commit sha it names. The Hub
/// implementation lives in `stemmatic-hf`; tests use a fake (they never touch the network).
pub trait ModelResolver {
    /// The full sha of `name` at `revision` (a branch, tag or sha; `None`: the default branch).
    fn resolve(&self, name: &str, revision: Option<&str>) -> Result<String>;
}

/// The model configured for the current branch.
pub fn model(store: &Store) -> Result<Option<Model>> {
    let Head::Branch(branch) = store.head()? else {
        return Err(Error::DetachedHead);
    };
    store.branch_model(&branch)
}

/// Configure the current branch's model and return it as written. A Hub model is pinned to
/// the full sha of `model.revision` (default: its default branch); with `local`, the model
/// is kept as given and needs a revision. Refused when the branch already has commits, or
/// staged vectors, with another model: switching models is `promote`'s job.
pub fn set_model(
    store: &Store,
    model: Model,
    local: bool,
    resolver: &dyn ModelResolver,
) -> Result<Model> {
    let Head::Branch(branch) = store.head()? else {
        return Err(Error::DetachedHead);
    };
    if model.name.trim().is_empty() {
        return Err(Error::InvalidInput("model name is empty".into()));
    }
    let pinned = if local {
        if model.revision.is_none() {
            return Err(Error::Model {
                model: model.name,
                message: "a local model needs a revision".into(),
            });
        }
        model
    } else {
        let sha = resolver.resolve(&model.name, model.revision.as_deref())?;
        Model {
            name: model.name,
            revision: Some(sha),
        }
    };
    let _lock = store.lock()?;
    let check = |holder: &str, have: Option<Model>| {
        if have.as_ref() == Some(&pinned) {
            Ok(())
        } else {
            Err(Error::SpaceMismatch(format!(
                "{holder} {}",
                describe_model(have.as_ref())
            )))
        }
    };
    if let Some(tip) = store.read_ref(&branch)? {
        check(
            &format!("branch {branch} is"),
            Commit::read(store, tip)?.space.space.model,
        )?;
    }
    // Staged vectors carry the model they were added with; commit records it.
    if let Some(staged) = Index::load(store)?.space {
        check("staged vectors are", staged.model)?;
    }
    store.set_branch_model(&branch, Some(&pinned))?;
    Ok(pinned)
}

/// Set `branch`'s model to `tip`'s, as recorded (none: no section).
pub(crate) fn follow_tip(store: &Store, branch: &str, tip: ObjectId) -> Result<()> {
    let model = Commit::read(store, tip)?.space.space.model;
    store.set_branch_model(branch, model.as_ref())
}
