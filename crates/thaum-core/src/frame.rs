//! Static coordinate frames. Input constructors assert labels; they do not infer
//! them from measurements. `Unframed` is a distinct label, never a wildcard.

/// Default coordinate label for existing unframed APIs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unframed;

/// An application-owned static coordinate label. No marker derives are required.
pub trait Frame: Sized {
    /// Assert the coordinate frame of an incoming array or unframed vector.
    fn vector<Q, const N: usize>(
        vector: impl Into<crate::Vector<Q, N>>,
    ) -> crate::Vector<Q, N, Self> {
        vector.into().assert_frame()
    }
}
impl Frame for Unframed {}
