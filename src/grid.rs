//! Grid validation and rectilinear grid handling.

use ndarray::{Array1, Array2, Axis};

use crate::error::InterpolationError;

/// Rectilinear grid coordinates (lon varies along X, lat along Y).
#[derive(Debug, Clone, PartialEq)]
pub struct RectilinearGrid {
    pub lon: Array1<f64>,
    pub lat: Array1<f64>,
    pub is_uniform: bool,
}

impl RectilinearGrid {
    pub fn width(&self) -> usize {
        self.lon.len()
    }

    pub fn height(&self) -> usize {
        self.lat.len()
    }

    /// Check if the grid spacing is uniform within the given relative tolerance.
    pub fn check_uniformity(&self, rel_tolerance: f64) -> bool {
        check_uniform_spacing(&self.lon, rel_tolerance)
            && check_uniform_spacing(&self.lat, rel_tolerance)
    }
}

/// Check if 1D coordinates are uniformly spaced within relative tolerance.
pub(crate) fn check_uniform_spacing(coords: &Array1<f64>, rel_tolerance: f64) -> bool {
    if coords.len() < 2 {
        return true;
    }

    let n = coords.len();
    let expected_step = (coords[n - 1] - coords[0]) / (n as f64 - 1.0);

    if expected_step.abs() < f64::EPSILON {
        return false;
    }

    for i in 0..n - 1 {
        let actual_step = coords[i + 1] - coords[i];
        let rel_error = ((actual_step - expected_step) / expected_step).abs();
        if rel_error > rel_tolerance {
            return false;
        }
    }

    true
}

/// Try to derive rectilinear 1D lon/lat coordinates from 2D lon/lat grids.
pub fn infer_rectilinear_grid(
    lon_grid: &Array2<f64>,
    lat_grid: &Array2<f64>,
) -> Result<RectilinearGrid, InterpolationError> {
    let rows = lon_grid.nrows();
    let cols = lon_grid.ncols();
    if rows < 2 || cols < 2 {
        return Err(InterpolationError::GridTooSmall { rows, cols });
    }
    if lat_grid.dim() != (rows, cols) {
        return Err(InterpolationError::ShapeMismatch {
            expected: (rows, cols),
            lon: lon_grid.dim(),
            lat: lat_grid.dim(),
        });
    }

    let first_row = lon_grid.index_axis(Axis(0), 0);
    for row in lon_grid.axis_iter(Axis(0)) {
        if !row
            .iter()
            .zip(first_row.iter())
            .all(|(a, b)| (a - b).abs() < 1e-9)
        {
            return Err(InterpolationError::NonRectilinear);
        }
    }

    let first_col = lat_grid.index_axis(Axis(1), 0);
    for col in lat_grid.axis_iter(Axis(1)) {
        if !col
            .iter()
            .zip(first_col.iter())
            .all(|(a, b)| (a - b).abs() < 1e-9)
        {
            return Err(InterpolationError::NonRectilinear);
        }
    }

    let lon = first_row.to_owned();
    let lat = first_col.to_owned();

    // Check uniformity with 0.1% relative tolerance
    let is_uniform = check_uniform_spacing(&lon, 1e-3) && check_uniform_spacing(&lat, 1e-3);

    Ok(RectilinearGrid {
        lon,
        lat,
        is_uniform,
    })
}
