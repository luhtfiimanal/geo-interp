//! Helper functions for testing and examples.

use ndarray::Array2;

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
