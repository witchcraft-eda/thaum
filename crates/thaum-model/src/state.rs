//! State update conventions and errors shared by geometry and integration.
/// A rotation could not be constructed or applied during a state update.
/// Downstream geometry crates can also re-export this error for direct rotation operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotationError {
    /// A rotation axis vector had zero length.
    ZeroAxis,
    /// A quaternion had zero norm and could not be normalized.
    ZeroQuaternion,
    /// A rotation input or intermediate value was NaN, infinite, or unrepresentable.
    NonFinite,
    /// An interpolation fraction was non-finite or outside `[0, 1]`.
    InvalidFraction,
}

impl core::fmt::Display for RotationError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::ZeroAxis => "rotation axis must be nonzero",
            Self::ZeroQuaternion => "rotation quaternion must be nonzero",
            Self::NonFinite => "rotation inputs must be finite and representable",
            Self::InvalidFraction => "interpolation fraction must be finite and in [0, 1]",
        })
    }
}

impl core::error::Error for RotationError {}

/// Additive coordinates, including length displacements of spatial points.
#[derive(Debug)]
pub struct Linear;
/// Right rotational perturbations, expressed in the source frame.
#[derive(Debug)]
pub struct BodyUpdate;
/// Left rotational perturbations, expressed in the destination frame.
#[derive(Debug)]
pub struct WorldUpdate;

/// Error produced while retracting or differencing manifold state values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateError {
    /// The endpoints do not determine the signed path between them.
    AmbiguousHistory,
    /// The resulting state lies outside its valid physical domain.
    OutsideDomain,
    /// A state coordinate or increment was non-finite.
    NonFinite,
    /// A rotational component failed validation or update.
    Rotation(RotationError),
}
impl From<RotationError> for StateError {
    fn from(e: RotationError) -> Self {
        Self::Rotation(e)
    }
}
impl core::fmt::Display for StateError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::AmbiguousHistory => f.write_str("ambiguous state history"),
            Self::NonFinite => f.write_str("non-finite state or increment"),
            Self::OutsideDomain => f.write_str("increment outside physical domain"),
            Self::Rotation(e) => e.fmt(f),
        }
    }
}
impl core::error::Error for StateError {}
