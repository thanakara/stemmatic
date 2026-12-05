//! Commit-graph walks that read each commit once: ancestor sets and how a branch compares with
//! its remote-tracking refs (used by `status` and `branch_list`).

use std::collections::{HashMap, HashSet, VecDeque};

use crate::commit::Commit;
use crate::error::Result;
use crate::id::ObjectId;
use crate::object::ObjectKind;
use crate::plan::Upstream;
use crate::store::Store;

pub(crate) struct History<'a> {
    store: &'a Store,
    parents: HashMap<ObjectId, Vec<ObjectId>>,
}

impl<'a> History<'a> {
    pub(crate) fn new(store: &'a Store) -> Self {
        Self {
            store,
            parents: HashMap::new(),
        }
    }

    /// `id`'s parents; none for a commit we don't have locally.
    pub(crate) fn parents(&mut self, id: ObjectId) -> Result<&[ObjectId]> {
        if !self.parents.contains_key(&id) {
            let parents = if self.store.has(id, ObjectKind::Json) {
                Commit::read(self.store, id)?.parents
            } else {
                Vec::new()
            };
            self.parents.insert(id, parents);
        }
        Ok(&self.parents[&id])
    }

    /// `tip` and every ancestor we have locally.
    pub(crate) fn ancestors(&mut self, tip: ObjectId) -> Result<HashSet<ObjectId>> {
        let mut seen = HashSet::new();
        let mut queue = VecDeque::from([tip]);
        while let Some(id) = queue.pop_front() {
            if seen.insert(id) {
                queue.extend(self.parents(id)?);
            }
        }
        Ok(seen)
    }

    /// `branch` at `local` compared with `<remote>/<branch>`, for each of `remotes` that has
    /// that tracking ref.
    pub(crate) fn upstreams(
        &mut self,
        remotes: &[String],
        branch: &str,
        local: ObjectId,
    ) -> Result<Vec<Upstream>> {
        let mut out = Vec::new();
        for remote in remotes {
            if let Some(theirs) = self.store.read_remote_ref(remote, branch)? {
                let (mine, other) = (self.ancestors(local)?, self.ancestors(theirs)?);
                out.push(Upstream {
                    remote: remote.clone(),
                    commit: theirs,
                    ahead: mine.difference(&other).count(),
                    behind: other.difference(&mine).count(),
                });
            }
        }
        Ok(out)
    }
}
