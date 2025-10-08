//! Fast georeferenced bilinear interpolation with automatic uniform grid optimization.
//!
//! This library provides high-performance bilinear interpolation for georeferenced data,
//! with intelligent optimization for uniform grids commonly found in satellite and climate data.
//!
//! # Features
//!
//! - **Automatic optimization**: Detects uniform grids and uses O(1) lookup instead of O(log n)
//! - **Rectilinear grid support**: Handles lon/lat grids where coordinates vary along one axis
//! - **NaN handling**: Out-of-bounds queries return NaN without panicking
//! - **Type safety**: Compile-time guarantees via Rust's type system
//!
//! # Example
//!
//! ```rust
//! use geo_interp::{bilinear_interpolate_georef, generate_field, generate_lon_lat_grid, generate_query_meshgrid};
//!
//! let field = generate_field(100, 100);
//! let (lon_grid, lat_grid) = generate_lon_lat_grid(100, 100);
//! let (query_lon, query_lat) = generate_query_meshgrid(-170.0, 170.0, -80.0, 80.0, 50, 50);
//!
//! let result = bilinear_interpolate_georef(&field, &lon_grid, &lat_grid, &query_lon, &query_lat).unwrap();
//! ```

mod bracket;
mod error;
mod grid;
mod helpers;
mod interpolate;

// Re-export public API
pub use error::{InterpolationError, NanHandling};
pub use grid::{infer_rectilinear_grid, RectilinearGrid};
pub use helpers::{generate_field, generate_lon_lat_grid, generate_query_meshgrid};
pub use interpolate::{bilinear_interpolate_georef, bilinear_interpolate_georef_with_nan_handling};

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use interpolate::compute_weights;

    #[test]
    fn test_infer_rectilinear_grid_ok() {
        let (lon, lat) = generate_lon_lat_grid(4, 3);
        let rect = infer_rectilinear_grid(&lon, &lat).unwrap();
        assert_eq!(rect.lon.len(), 4);
        assert_eq!(rect.lat.len(), 3);
        assert!(rect.is_uniform);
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
        let mut qlon = ndarray::Array2::from_elem((2, 2), 1000.0);
        let mut qlat = ndarray::Array2::from_elem((2, 2), 1000.0);
        qlon[[0, 0]] = lon[[0, 0]];
        qlat[[0, 0]] = lat[[0, 0]];
        let result = bilinear_interpolate_georef(&field, &lon, &lat, &qlon, &qlat).unwrap();
        assert!(result[[1, 1]].is_nan());
        assert!(!result[[0, 0]].is_nan());
    }

    #[test]
    fn test_non_rectilinear_error() {
        let mut lon = ndarray::Array2::zeros((3, 3));
        let mut lat = ndarray::Array2::zeros((3, 3));
        lon[[0, 1]] = 1.0;
        lon[[1, 1]] = 2.0;
        lat[[1, 0]] = 1.0;
        lat[[1, 1]] = 2.0;
        let err = infer_rectilinear_grid(&lon, &lat).unwrap_err();
        assert_eq!(err, InterpolationError::NonRectilinear);
    }
}
