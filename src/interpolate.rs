//! Core interpolation logic.

use ndarray::{Array2, ArrayBase, Data, Ix2, Zip};

use crate::bracket::{bracket_binary, bracket_uniform};
use crate::error::{InterpolationError, NanHandling};
use crate::grid::{infer_rectilinear_grid, RectilinearGrid};

#[derive(Debug, Clone, Copy)]
pub(crate) struct Weights {
    pub x0: usize,
    pub x1: usize,
    pub y0: usize,
    pub y1: usize,
    pub w00: f64,
    pub w10: f64,
    pub w01: f64,
    pub w11: f64,
}

pub(crate) fn compute_weights(grid: &RectilinearGrid, lon: f64, lat: f64) -> Option<Weights> {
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

/// Interpolate with strict NaN handling (any NaN corner → NaN result).
fn interpolate_strict<S>(
    field: &ArrayBase<S, Ix2>,
    w: &Weights,
) -> f64
where
    S: Data<Elem = f64>,
{
    let f00 = field[[w.y0, w.x0]];
    let f10 = field[[w.y0, w.x1]];
    let f01 = field[[w.y1, w.x0]];
    let f11 = field[[w.y1, w.x1]];
    f00 * w.w00 + f10 * w.w10 + f01 * w.w01 + f11 * w.w11
}

/// Interpolate with partial bilinear (renormalize weights for valid corners only).
fn interpolate_partial<S>(
    field: &ArrayBase<S, Ix2>,
    w: &Weights,
) -> f64
where
    S: Data<Elem = f64>,
{
    let f00 = field[[w.y0, w.x0]];
    let f10 = field[[w.y0, w.x1]];
    let f01 = field[[w.y1, w.x0]];
    let f11 = field[[w.y1, w.x1]];

    let mut valid_sum = 0.0;
    let mut weight_sum = 0.0;

    if f00.is_finite() {
        valid_sum += f00 * w.w00;
        weight_sum += w.w00;
    }
    if f10.is_finite() {
        valid_sum += f10 * w.w10;
        weight_sum += w.w10;
    }
    if f01.is_finite() {
        valid_sum += f01 * w.w01;
        weight_sum += w.w01;
    }
    if f11.is_finite() {
        valid_sum += f11 * w.w11;
        weight_sum += w.w11;
    }

    if weight_sum > 0.0 {
        valid_sum / weight_sum
    } else {
        f64::NAN
    }
}

/// Perform bilinear interpolation given a rectilinear lat/lon grid and a scalar field.
///
/// Uses default NaN handling (PartialBilinear) for smooth coastlines.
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
    bilinear_interpolate_georef_with_nan_handling(
        field,
        lon_grid,
        lat_grid,
        query_lon,
        query_lat,
        NanHandling::default(),
    )
}

/// Perform bilinear interpolation with explicit NaN handling strategy.
pub fn bilinear_interpolate_georef_with_nan_handling<S>(
    field: &ArrayBase<S, Ix2>,
    lon_grid: &Array2<f64>,
    lat_grid: &Array2<f64>,
    query_lon: &Array2<f64>,
    query_lat: &Array2<f64>,
    nan_handling: NanHandling,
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
    
    match nan_handling {
        NanHandling::Strict => {
            Zip::indexed(&mut output).for_each(|(_j, _i), out| {
                if let Some(w) = compute_weights(&rect, query_lon[[_j, _i]], query_lat[[_j, _i]]) {
                    *out = interpolate_strict(field, &w);
                }
            });
        }
        NanHandling::PartialBilinear => {
            Zip::indexed(&mut output).for_each(|(_j, _i), out| {
                if let Some(w) = compute_weights(&rect, query_lon[[_j, _i]], query_lat[[_j, _i]]) {
                    *out = interpolate_partial(field, &w);
                }
            });
        }
    }
    
    Ok(output)
}
