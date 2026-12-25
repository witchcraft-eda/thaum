use thaum::family::RepresentationValue;

pub(super) fn check_vector<V: RepresentationValue, const N: usize, F>(
    vector: thaum::Vector<V, N, F>,
) -> Result<thaum::Vector<V, N, F>, thaum::RotationError> {
    if vector.as_array().iter().all(|v| v.finite()) {
        Ok(vector)
    } else {
        Err(thaum::RotationError::NonFinite)
    }
}
