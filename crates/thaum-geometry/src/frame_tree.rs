//! Runtime hierarchy of named 3D coordinate frames with cycle-safe reparenting
//! and lowest-common-ancestor (`LCA`) rigid transform resolution.
//!
//! # Transform Direction Convention
//!
//! Every child edge stores `child_to_parent`, the active rigid transform mapping
//! coordinates expressed in the child frame into its parent frame:
//! `p_parent = T_{child -> parent} * p_child`.
//!
//! Consequently:
//! - `tree.lookup(child, parent)` returns `child_to_parent` directly.
//! - `tree.lookup(parent, child)` returns `child_to_parent.inverse()`.
//! - `tree.lookup(from, to)` composes `child_to_parent` edges upward from `from`
//!   to the lowest common ancestor (`LCA`), then composes inverse edges downward
//!   from `LCA` to `to`, yielding `T_{from -> to}` with `p_to = T_{from -> to} * p_from`.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;

use thaum::{Number, RotationError, Unframed, Vector, family};

use crate::{FrameRotation, RigidTransform3};

/// Opaque identifier for a coordinate frame registered in a [`FrameTree`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FrameId(u32);

impl FrameId {
    /// Raw numeric index of this frame within its owning [`FrameTree`].
    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

/// Errors returned by [`FrameTree`] construction, mutation, and transform lookup.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FrameTreeError {
    /// Frame name was empty.
    EmptyName,
    /// A frame with the same name is already registered in this tree.
    DuplicateName,
    /// The referenced frame identifier does not exist in this tree.
    UnknownFrame(FrameId),
    /// The referenced frame name does not exist in this tree.
    UnknownName,
    /// Reparenting would introduce a cycle in the frame hierarchy.
    CycleDetected,
    /// The target frame already has a parent edge attached.
    AlreadyHasParent,
    /// The root frame has no parent edge to update.
    RootHasNoParent,
    /// A rigid transform contained non-finite rotation or translation components.
    NonFiniteTransform,
    /// A rigid transform failed rotational validation or composition.
    InvalidTransform(RotationError),
}

impl From<RotationError> for FrameTreeError {
    #[inline]
    fn from(error: RotationError) -> Self {
        Self::InvalidTransform(error)
    }
}

impl fmt::Display for FrameTreeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyName => f.write_str("frame name must not be empty"),
            Self::DuplicateName => f.write_str("frame name already exists in tree"),
            Self::UnknownFrame(id) => write!(f, "unknown frame id {}", id.0),
            Self::UnknownName => f.write_str("unknown frame name"),
            Self::CycleDetected => f.write_str("reparenting would introduce a cycle"),
            Self::AlreadyHasParent => f.write_str("frame already has a parent"),
            Self::RootHasNoParent => f.write_str("root frame has no parent transform"),
            Self::NonFiniteTransform => f.write_str("rigid transform contains non-finite values"),
            Self::InvalidTransform(err) => err.fmt(f),
        }
    }
}

impl core::error::Error for FrameTreeError {}

#[derive(Clone, Debug)]
struct FrameNode {
    name: String,
    parent: Option<FrameId>,
    child_to_parent: RigidTransform3<Unframed, Unframed>,
}

fn erase_frames<A, B>(
    transform: RigidTransform3<A, B, family::f64::Values>,
) -> Result<RigidTransform3<Unframed, Unframed>, FrameTreeError> {
    let q = transform.rotation().quaternion().map(Number::into_inner);

    if q.iter().any(|v| !v.is_finite()) || !transform.translation().is_finite() {
        return Err(FrameTreeError::NonFiniteTransform);
    }

    let rotation = FrameRotation::<Unframed, Unframed>::from_quaternion(q)?;
    let translation = Vector::from_array(transform.translation().into_array());

    Ok(RigidTransform3::try_from_parts(rotation, translation)?)
}

fn assert_frames<From, To>(
    transform: RigidTransform3<Unframed, Unframed>,
) -> RigidTransform3<From, To> {
    let rotation = FrameRotation::<From, To>::new(transform.rotation().into_unframed());
    let translation = transform.translation().assert_frame::<To>();

    RigidTransform3::from_parts(rotation, translation)
}

/// Tree of named 3D coordinate frames storing `child_to_parent` rigid transforms.
///
/// Lookups compute the minimal path through the lowest common ancestor (`LCA`)
/// in `O(depth)` time with zero heap allocations.
#[derive(Clone, Debug)]
pub struct FrameTree {
    nodes: Vec<FrameNode>,
}

impl FrameTree {
    /// Create a new frame tree containing a single root frame named `root_name`.
    ///
    /// # Errors
    ///
    /// Returns [`FrameTreeError::EmptyName`] if `root_name` is empty.
    pub fn new(root_name: impl Into<String>) -> Result<(Self, FrameId), FrameTreeError> {
        let name = root_name.into();

        if name.is_empty() {
            return Err(FrameTreeError::EmptyName);
        }

        let root_id = FrameId(0);
        let nodes = vec![FrameNode {
            name,
            parent: None,
            child_to_parent: RigidTransform3::identity(),
        }];

        Ok((Self { nodes }, root_id))
    }

    /// Identifier of the tree's root frame.
    #[inline]
    pub const fn root(&self) -> FrameId {
        FrameId(0)
    }

    /// Total number of registered frames, including the root.
    #[inline]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// True if the tree contains no frames (always `false` for a constructed tree).
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Look up the name of frame `id`, or `None` if `id` is not in this tree.
    #[inline]
    pub fn frame_name(&self, id: FrameId) -> Option<&str> {
        self.nodes.get(id.0 as usize).map(|node| node.name.as_str())
    }

    /// Look up the identifier of the frame named `name`, if registered.
    #[inline]
    pub fn frame_id(&self, name: &str) -> Option<FrameId> {
        self.nodes
            .iter()
            .position(|node| node.name == name)
            .and_then(|idx| u32::try_from(idx).ok())
            .map(FrameId)
    }

    /// Return the parent identifier of `id`, or `None` for the root or an unknown frame.
    #[inline]
    pub fn parent(&self, id: FrameId) -> Option<FrameId> {
        self.nodes.get(id.0 as usize).and_then(|node| node.parent)
    }

    fn check_exists(&self, id: FrameId) -> Result<usize, FrameTreeError> {
        let idx = id.0 as usize;

        if idx < self.nodes.len() {
            Ok(idx)
        } else {
            Err(FrameTreeError::UnknownFrame(id))
        }
    }

    fn depth(&self, mut id: FrameId) -> usize {
        let mut depth = 0usize;

        while let Some(parent) = self.nodes[id.0 as usize].parent {
            id = parent;
            depth += 1;
        }

        depth
    }

    fn is_ancestor_or_self(&self, candidate: FrameId, mut node: FrameId) -> bool {
        loop {
            if node == candidate {
                return true;
            }

            match self.nodes[node.0 as usize].parent {
                Some(parent) => node = parent,
                None => return false,
            }
        }
    }

    /// Attach a new child frame beneath `parent` with edge transform
    /// `child_to_parent` (`p_parent = child_to_parent * p_child`).
    ///
    /// After insertion, `lookup(child, parent)` yields `child_to_parent` and
    /// `lookup(parent, child)` yields `child_to_parent.inverse()`.
    ///
    /// # Errors
    ///
    /// Returns [`FrameTreeError::UnknownFrame`] if `parent` is not in this tree,
    /// [`FrameTreeError::EmptyName`] if `child_name` is empty,
    /// [`FrameTreeError::DuplicateName`] if `child_name` is already registered,
    /// [`FrameTreeError::NonFiniteTransform`] if `child_to_parent` has non-finite
    /// components, or [`FrameTreeError::InvalidTransform`] if its rotation is invalid.
    pub fn add_child<A, B>(
        &mut self,
        parent: FrameId,
        child_name: impl Into<String>,
        child_to_parent: RigidTransform3<A, B, family::f64::Values>,
    ) -> Result<FrameId, FrameTreeError> {
        self.check_exists(parent)?;

        let name = child_name.into();

        if name.is_empty() {
            return Err(FrameTreeError::EmptyName);
        }

        if self.frame_id(&name).is_some() {
            return Err(FrameTreeError::DuplicateName);
        }

        let erased = erase_frames(child_to_parent)?;
        let raw_id = u32::try_from(self.nodes.len()).map_err(|_| FrameTreeError::DuplicateName)?;
        let id = FrameId(raw_id);

        self.nodes.push(FrameNode {
            name,
            parent: Some(parent),
            child_to_parent: erased,
        });

        Ok(id)
    }

    /// Re-attach an existing `child` frame under `new_parent` with edge transform
    /// `child_to_parent` (`p_new_parent = child_to_parent * p_child`).
    ///
    /// Rejects any reparenting that would create a cycle (including reparenting
    /// a frame to itself, reparenting to one of its descendants, or reparenting
    /// the root frame).
    ///
    /// # Errors
    ///
    /// Returns [`FrameTreeError::UnknownFrame`] if `child` or `new_parent` is not
    /// in this tree, [`FrameTreeError::CycleDetected`] if `child` is `new_parent`
    /// or an ancestor of `new_parent`, [`FrameTreeError::NonFiniteTransform`] if
    /// `child_to_parent` is non-finite, or [`FrameTreeError::InvalidTransform`]
    /// if its rotation is invalid.
    pub fn reparent<A, B>(
        &mut self,
        child: FrameId,
        new_parent: FrameId,
        child_to_parent: RigidTransform3<A, B, family::f64::Values>,
    ) -> Result<(), FrameTreeError> {
        let child_idx = self.check_exists(child)?;
        self.check_exists(new_parent)?;

        if self.is_ancestor_or_self(child, new_parent) {
            return Err(FrameTreeError::CycleDetected);
        }

        let erased = erase_frames(child_to_parent)?;
        self.nodes[child_idx].parent = Some(new_parent);
        self.nodes[child_idx].child_to_parent = erased;

        Ok(())
    }

    /// Replace the `child_to_parent` rigid transform of an existing non-root frame.
    ///
    /// # Errors
    ///
    /// Returns [`FrameTreeError::UnknownFrame`] if `child` is not in this tree,
    /// [`FrameTreeError::RootHasNoParent`] if `child` is the root frame,
    /// [`FrameTreeError::NonFiniteTransform`] if `child_to_parent` is non-finite,
    /// or [`FrameTreeError::InvalidTransform`] if its rotation is invalid.
    pub fn update_transform<A, B>(
        &mut self,
        child: FrameId,
        child_to_parent: RigidTransform3<A, B, family::f64::Values>,
    ) -> Result<(), FrameTreeError> {
        let child_idx = self.check_exists(child)?;

        if self.nodes[child_idx].parent.is_none() {
            return Err(FrameTreeError::RootHasNoParent);
        }

        let erased = erase_frames(child_to_parent)?;
        self.nodes[child_idx].child_to_parent = erased;

        Ok(())
    }

    /// Resolve the rigid transform `T_{from -> to}` mapping coordinates in frame
    /// `from` into frame `to` (`p_to = T_{from -> to} * p_from`), returning an
    /// unframed [`RigidTransform3`].
    ///
    /// # Errors
    ///
    /// Returns [`FrameTreeError::UnknownFrame`] if `from` or `to` is not in this
    /// tree, or [`FrameTreeError::InvalidTransform`] if transform inversion or
    /// composition fails.
    pub fn lookup(
        &self,
        from: FrameId,
        to: FrameId,
    ) -> Result<RigidTransform3<Unframed, Unframed>, FrameTreeError> {
        self.check_exists(from)?;
        self.check_exists(to)?;

        if from == to {
            return Ok(RigidTransform3::identity());
        }

        let mut a = from;
        let mut b = to;
        let mut depth_a = self.depth(a);
        let mut depth_b = self.depth(b);

        let mut from_to_lca = RigidTransform3::<Unframed, Unframed>::identity();
        let mut to_to_lca = RigidTransform3::<Unframed, Unframed>::identity();

        while depth_a > depth_b {
            let node = &self.nodes[a.0 as usize];
            from_to_lca = node.child_to_parent.try_compose(from_to_lca)?;
            a = node.parent.expect("positive depth guarantees parent");
            depth_a -= 1;
        }

        while depth_b > depth_a {
            let node = &self.nodes[b.0 as usize];
            to_to_lca = node.child_to_parent.try_compose(to_to_lca)?;
            b = node.parent.expect("positive depth guarantees parent");
            depth_b -= 1;
        }

        while a != b {
            let node_a = &self.nodes[a.0 as usize];
            from_to_lca = node_a.child_to_parent.try_compose(from_to_lca)?;
            a = node_a.parent.expect("distinct nodes share root ancestor");

            let node_b = &self.nodes[b.0 as usize];
            to_to_lca = node_b.child_to_parent.try_compose(to_to_lca)?;
            b = node_b.parent.expect("distinct nodes share root ancestor");
        }

        let lca_to_to = to_to_lca.try_inverse()?;

        Ok(lca_to_to.try_compose(from_to_lca)?)
    }

    /// Resolve the rigid transform `T_{from -> to}` and assert static frame tags
    /// `From` and `To` at the lookup boundary.
    ///
    /// # Errors
    ///
    /// Returns [`FrameTreeError::UnknownFrame`] if `from` or `to` is not in this
    /// tree, or [`FrameTreeError::InvalidTransform`] if transform inversion or
    /// composition fails.
    pub fn lookup_typed<From, To>(
        &self,
        from: FrameId,
        to: FrameId,
    ) -> Result<RigidTransform3<From, To>, FrameTreeError> {
        self.lookup(from, to).map(assert_frames::<From, To>)
    }

    /// Resolve the rigid transform `T_{from -> to}` by frame names and assert
    /// static frame tags `From` and `To` at the lookup boundary.
    ///
    /// # Errors
    ///
    /// Returns [`FrameTreeError::UnknownName`] if either `from` or `to` is not
    /// registered in this tree, or [`FrameTreeError::InvalidTransform`] if
    /// transform inversion or composition fails.
    pub fn lookup_by_name<From, To>(
        &self,
        from: &str,
        to: &str,
    ) -> Result<RigidTransform3<From, To>, FrameTreeError> {
        let from_id = self.frame_id(from).ok_or(FrameTreeError::UnknownName)?;
        let to_id = self.frame_id(to).ok_or(FrameTreeError::UnknownName)?;

        self.lookup_typed(from_id, to_id)
    }
}
