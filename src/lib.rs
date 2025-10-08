use ndarray::{Array1, Array2, ArrayBase, Axis, Data, Ix2, Zip};

/// Generate a deterministic scalar field for testing.
pub fn generate_field(nx: usize, ny: usize) -> Array2<f64> {
    Array2::from_shape_fn((ny, nx), |(j, i)| {
        (i as f64 * 0.5).sin() + (j as f64 * 0.25).cos()
    })
}

/// Construct a rectilinear lon/lat grid covering the globe.
pub fn generate_lon_lat_grid(nx: usize, ny: usize) -> (Array2<f64>, Array2<f64>) {
    assert!(nx >= 2 && ny >= 2, "grid must be at least 2x2");
    let mut lon = Array2::zeros((ny, nx));
    let mut lat = Array2::zeros((ny, nx));
    for j in 0..ny {
        let lat_val = -90.0 + (180.0 * j as f64) / (ny as f64 - 1.0);
        for i in 0..nx {
            lon[[j, i]] = -180.0 + (360.0 * i as f64) / (nx as f64 - 1.0);
            lat[[j, i]] = lat_val;
        }
    }
    (lon, lat)
}

/// Build a query meshgrid spanning the provided lon/lat bounds.
pub fn generate_query_meshgrid(
    lon_min: f64,
    lon_max: f64,
    lat_min: f64,
    lat_max: f64,
    width: usize,
    height: usize,
) -> (Array2<f64>, Array2<f64>) {
    assert!(width >= 1 && height >= 1);
    let mut qlon = Array2::zeros((height, width));
    let mut qlat = Array2::zeros((height, width));
    let step_lon = if width > 1 {
        (lon_max - lon_min) / (width as f64 - 1.0)
    } else {
        0.0
    };
    let step_lat = if height > 1 {
        (lat_max - lat_min) / (height as f64 - 1.0)
    } else {
        0.0
    };
    for j in 0..height {
        let y = lat_min + j as f64 * step_lat;
        for i in 0..width {
            qlon[[j, i]] = lon_min + i as f64 * step_lon;
            qlat[[j, i]] = y;
        }
    }
    (qlon, qlat)
}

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
fn check_uniform_spacing(coords: &Array1<f64>, rel_tolerance: f64) -> bool {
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

#[derive(Debug, Clone, Copy)]
struct Weights {
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    w00: f64,
    w10: f64,
    w01: f64,
    w11: f64,
}

// Binary search for index bracketing
fn bracket_binary(coords: &Array1<f64>, value: f64) -> Option<(usize, usize, f64)> {
    if coords.len() < 2 || value < coords[0] || value > coords[coords.len() - 1] {
        return None;
    }
    let mut lo = 0usize;
    let mut hi = coords.len() - 1;
    while hi - lo > 1 {
        let mid = (hi + lo) / 2;
        if coords[mid] <= value {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let span = coords[hi] - coords[lo];
    if span.abs() < f64::EPSILON {
        return None;
    }
    let t = (value - coords[lo]) / span;
    Some((lo, hi, t))
}

// Direct calculation for uniform grids
fn bracket_uniform(coords: &Array1<f64>, value: f64) -> Option<(usize, usize, f64)> {
    if coords.len() < 2 || value < coords[0] || value > coords[coords.len() - 1] {
        return None;
    }
    let n = coords.len();
    let span_total = coords[n - 1] - coords[0];
    let step = span_total / (n as f64 - 1.0);

    let idx_f = (value - coords[0]) / step;
    let lo = idx_f.floor() as usize;
    let hi = (lo + 1).min(n - 1);

    let actual_span = coords[hi] - coords[lo];
    if actual_span.abs() < f64::EPSILON {
        return None;
    }
    let t = (value - coords[lo]) / actual_span;
    Some((lo, hi, t))
}

fn compute_weights(grid: &RectilinearGrid, lon: f64, lat: f64) -> Option<Weights> {
    let (x0, x1, tx) = if grid.is_uniform {
        bracket_uniform(&grid.lon, lon)?
    } else {
        bracket_binary(&grid.lon, lon)?
    };

    let (y0, y1, ty) = if grid.is_uniform {
        bracket_uniform(&grid.lat, lat)?
    } else {
        bracket_binary(&grid.lat, lat)?
    };

    let wx0 = 1.0 - tx;
    let wy0 = 1.0 - ty;
    Some(Weights {
        x0,
        x1,
        y0,
        y1,
        w00: wx0 * wy0,
        w10: tx * wy0,
        w01: wx0 * ty,
        w11: tx * ty,
    })
}

/// Perform bilinear interpolation given a rectilinear lat/lon grid and a scalar field.
pub fn bilinear_interpolate_georef<S>(
    field: &ArrayBase<S, Ix2>,
    lon_grid: &Array2<f64>,
    lat_grid: &Array2<f64>,
    query_lon: &Array2<f64>,
    query_lat: &Array2<f64>,
) -> Result<Array2<f64>, InterpolationError>
where
    S: Data<Elem = f64>,
{
    let rect = infer_rectilinear_grid(lon_grid, lat_grid)?;
    if field.dim() != lon_grid.dim() {
        return Err(InterpolationError::ShapeMismatch {
            expected: lon_grid.dim(),
            lon: field.dim(),
            lat: lon_grid.dim(),
        });
    }
    if query_lon.dim() != query_lat.dim() {
        return Err(InterpolationError::ShapeMismatch {
            expected: query_lon.dim(),
            lon: query_lon.dim(),
            lat: query_lat.dim(),
        });
    }

    let mut output = Array2::from_elem(query_lon.dim(), f64::NAN);
    Zip::indexed(&mut output).for_each(|(j, i), out| {
        if let Some(w) = compute_weights(&rect, query_lon[[j, i]], query_lat[[j, i]]) {
            let f00 = field[[w.y0, w.x0]];
            let f10 = field[[w.y0, w.x1]];
            let f01 = field[[w.y1, w.x0]];
            let f11 = field[[w.y1, w.x1]];
            *out = f00 * w.w00 + f10 * w.w10 + f01 * w.w01 + f11 * w.w11;
        }
    });
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_infer_rectilinear_grid_ok() {
        let (lon, lat) = generate_lon_lat_grid(4, 3);
        let rect = infer_rectilinear_grid(&lon, &lat).unwrap();
        assert_eq!(rect.lon.len(), 4);
        assert_eq!(rect.lat.len(), 3);
    }

    #[test]
    fn test_bilinear_interpolate_georef() {
        let nx = 100;
        let ny = 100;
        let field = generate_field(nx, ny);
        let (lon, lat) = generate_lon_lat_grid(nx, ny);

        // Query within grid bounds
        let (qlon, qlat) = generate_query_meshgrid(-170.0, 170.0, -80.0, 80.0, 50, 50);
        let result = bilinear_interpolate_georef(&field, &lon, &lat, &qlon, &qlat).unwrap();

        // Check that most values are not NaN (edges might be)
        let valid_count = result.iter().filter(|v| v.is_finite()).count();
        assert!(
            valid_count > result.len() * 9 / 10,
            "Most values should be valid"
        );

        let center = result[[25, 25]];
        assert!(center.is_finite());

        let rect = infer_rectilinear_grid(&lon, &lat).unwrap();
        let center_lon = qlon[[25, 25]];
        let center_lat = qlat[[25, 25]];
        let w = compute_weights(&rect, center_lon, center_lat).unwrap();
        let expected = {
            let f00 = field[[w.y0, w.x0]];
            let f10 = field[[w.y0, w.x1]];
            let f01 = field[[w.y1, w.x0]];
            let f11 = field[[w.y1, w.x1]];
            f00 * w.w00 + f10 * w.w10 + f01 * w.w01 + f11 * w.w11
        };
        assert_relative_eq!(center, expected, epsilon = 1e-9);
    }

    #[test]
    fn test_out_of_bounds_yields_nan() {
        let (lon, lat) = generate_lon_lat_grid(4, 4);
        let field = generate_field(4, 4);
        let mut qlon = Array2::from_elem((2, 2), 1000.0);
        let mut qlat = Array2::from_elem((2, 2), 1000.0);
        qlon[[0, 0]] = lon[[0, 0]];
        qlat[[0, 0]] = lat[[0, 0]];
        let result = bilinear_interpolate_georef(&field, &lon, &lat, &qlon, &qlat).unwrap();
        assert!(result[[1, 1]].is_nan());
        assert!(!result[[0, 0]].is_nan());
    }

    #[test]
    fn test_non_rectilinear_error() {
        let mut lon = Array2::zeros((3, 3));
        let mut lat = Array2::zeros((3, 3));
        lon[[0, 1]] = 1.0;
        lon[[1, 1]] = 2.0;
        lat[[1, 0]] = 1.0;
        lat[[1, 1]] = 2.0;
        let err = infer_rectilinear_grid(&lon, &lat).unwrap_err();
        assert_eq!(err, InterpolationError::NonRectilinear);
    }
}
