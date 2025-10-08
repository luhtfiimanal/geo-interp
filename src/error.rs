//! Error types for interpolation operations.

/// Errors that can occur while performing georeferenced bilinear interpolation.
#[derive(Debug, thiserror::Error, PartialEq)]
pub enum InterpolationError {
    #[error("grid must have at least 2 points along each axis (got {rows}x{cols})")]
    GridTooSmall { rows: usize, cols: usize },
    #[error("lon/lat grid mismatch: expected shape {expected:?}, got lon {lon:?} lat {lat:?}")]
    ShapeMismatch {
        expected: (usize, usize),
        lon: (usize, usize),
        lat: (usize, usize),
    },
    #[error("grid must be rectilinear (lon constant along rows and lat constant along columns)")]
    NonRectilinear,
}

/// Strategy for handling NaN values during interpolation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NanHandling {
    /// Return NaN if any corner is NaN (strict, fastest)
    Strict,
    /// Use only valid corners and renormalize weights (smooth coastlines)
    PartialBilinear,
}

impl Default for NanHandling {
    fn default() -> Self {
        NanHandling::PartialBilinear
    }
}
