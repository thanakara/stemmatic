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
    /// A digest of each read commit's vectors (space and manifest): equal digests, same vectors.
    contents: HashMap<ObjectId, ObjectId>,
}

impl<'a> History<'a> {
    pub(crate) fn new(store: &'a Store) -> Self {
        Self {
            store,
            parents: HashMap::new(),
            contents: HashMap::new(),
        }
    }

    /// `id`'s parents; none for a commit we don't have locally.
    pub(crate) fn parents(&mut self, id: ObjectId) -> Result<&[ObjectId]> {
        if !self.parents.contains_key(&id) {
            let parents = if self.store.has(id, ObjectKind::Json) {
                let commit = Commit::read(self.store, id)?;
                let content = serde_json::to_vec(&(&commit.space, &commit.manifest))
                    .expect("commit serializes");
                self.contents.insert(id, ObjectId::of(&content));
                commit.parents
            } else {
                Vec::new()
            };
            self.parents.insert(id, parents);
        }
        Ok(&self.parents[&id])
    }

    /// The commit whose vectors the latest switch (promote or rollback) on `tip`'s first-parent
    /// chain took, if that switch was a promote: a commit with a second parent, or a one-parent
    /// commit with the same vectors as an earlier second parent (a promote of an ancestor).
    /// A switch back to the branch's own vectors (rollback) promotes nothing. `ancestors` is
    /// `self.ancestors(tip)`.
    pub(crate) fn promoted(
        &mut self,
        tip: ObjectId,
        ancestors: &HashSet<ObjectId>,
    ) -> Result<Option<ObjectId>> {
        let mut second = HashSet::new();
        let mut by_content: HashMap<ObjectId, Vec<ObjectId>> = HashMap::new();
        for &id in ancestors {
            second.extend(self.parents(id)?.iter().skip(1).copied());
            if let Some(&content) = self.contents.get(&id) {
                by_content.entry(content).or_default().push(id);
            }
        }
        let mut next = Some(tip);
        // At most one step per ancestor, even if a damaged commit is its own parent.
        for _ in 0..ancestors.len() {
            let Some(id) = next else { break };
            let parents = self.parents(id)?;
            if let Some(&theirs) = parents.get(1) {
                return Ok(Some(theirs));
            }
            next = parents.first().copied();
            let same = self.contents.get(&id).and_then(|c| by_content.get(c));
            let copies: Vec<ObjectId> = same.into_iter().flatten().copied().collect();
            if copies.iter().any(|&c| c != id) {
                return Ok(copies.into_iter().find(|c| second.contains(c)));
            }
        }
        Ok(None)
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
