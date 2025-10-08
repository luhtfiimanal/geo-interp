//! Index bracketing strategies for coordinate lookup.

use ndarray::Array1;

/// Binary search for index bracketing (O(log n)).
pub(crate) fn bracket_binary(coords: &Array1<f64>, value: f64) -> Option<(usize, usize, f64)> {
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

/// Direct calculation for uniform grids (O(1)).
pub(crate) fn bracket_uniform(coords: &Array1<f64>, value: f64) -> Option<(usize, usize, f64)> {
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
