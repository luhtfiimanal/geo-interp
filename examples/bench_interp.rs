use std::time::Instant;

use ndarray::{Array1, Array2, Zip};
use geo_interp::{
    RectilinearGrid, generate_field, generate_lon_lat_grid, generate_query_meshgrid,
    infer_rectilinear_grid, bilinear_interpolate_georef_with_nan_handling, NanHandling,
};

#[derive(Clone, Copy)]
struct Weight {
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    w00: f64,
    w10: f64,
    w01: f64,
    w11: f64,
}

// Binary search lookup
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

// Uniform grid direct calculation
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

// Strategy 1: Compute weights using Zip, then blend values with another Zip
fn interp_zip_binary_2pass(
    field: &Array2<f64>,
    grid: &RectilinearGrid,
    query_lon: &Array2<f64>,
    query_lat: &Array2<f64>,
) -> Array2<f64> {
    let mut weights = Array2::from_elem(query_lon.dim(), None);

    // Pass 1: Compute weights
    Zip::indexed(&mut weights)
        .and(query_lon)
        .and(query_lat)
        .for_each(|(_j, _i), w_cell, &lon, &lat| {
            if let (Some((x0, x1, tx)), Some((y0, y1, ty))) = (
                bracket_binary(&grid.lon, lon),
                bracket_binary(&grid.lat, lat),
            ) {
                let wx0 = 1.0 - tx;
                let wy0 = 1.0 - ty;
                *w_cell = Some(Weight {
                    x0,
                    x1,
                    y0,
                    y1,
                    w00: wx0 * wy0,
                    w10: tx * wy0,
                    w01: wx0 * ty,
                    w11: tx * ty,
                });
            }
        });

    // Pass 2: Blend values
    let mut output = Array2::from_elem(query_lon.dim(), f64::NAN);
    Zip::from(&mut output).and(&weights).for_each(|out, w_opt| {
        if let Some(w) = w_opt {
            let f00 = field[[w.y0, w.x0]];
            let f10 = field[[w.y0, w.x1]];
            let f01 = field[[w.y1, w.x0]];
            let f11 = field[[w.y1, w.x1]];
            *out = f00 * w.w00 + f10 * w.w10 + f01 * w.w01 + f11 * w.w11;
        }
    });

    output
}

fn interp_zip_uniform_2pass(
    field: &Array2<f64>,
    grid: &RectilinearGrid,
    query_lon: &Array2<f64>,
    query_lat: &Array2<f64>,
) -> Array2<f64> {
    let mut weights = Array2::from_elem(query_lon.dim(), None);

    // Pass 1: Compute weights
    Zip::indexed(&mut weights)
        .and(query_lon)
        .and(query_lat)
        .for_each(|(_j, _i), w_cell, &lon, &lat| {
            if let (Some((x0, x1, tx)), Some((y0, y1, ty))) = (
                bracket_uniform(&grid.lon, lon),
                bracket_uniform(&grid.lat, lat),
            ) {
                let wx0 = 1.0 - tx;
                let wy0 = 1.0 - ty;
                *w_cell = Some(Weight {
                    x0,
                    x1,
                    y0,
                    y1,
                    w00: wx0 * wy0,
                    w10: tx * wy0,
                    w01: wx0 * ty,
                    w11: tx * ty,
                });
            }
        });

    // Pass 2: Blend values
    let mut output = Array2::from_elem(query_lon.dim(), f64::NAN);
    Zip::from(&mut output).and(&weights).for_each(|out, w_opt| {
        if let Some(w) = w_opt {
            let f00 = field[[w.y0, w.x0]];
            let f10 = field[[w.y0, w.x1]];
            let f01 = field[[w.y1, w.x0]];
            let f11 = field[[w.y1, w.x1]];
            *out = f00 * w.w00 + f10 * w.w10 + f01 * w.w01 + f11 * w.w11;
        }
    });

    output
}

// Strategy 2: Single-pass Zip (current approach)
fn interp_zip_binary_1pass(
    field: &Array2<f64>,
    grid: &RectilinearGrid,
    query_lon: &Array2<f64>,
    query_lat: &Array2<f64>,
) -> Array2<f64> {
    let mut output = Array2::from_elem(query_lon.dim(), f64::NAN);
    Zip::indexed(&mut output)
        .and(query_lon)
        .and(query_lat)
        .for_each(|(_j, _i), out, &lon, &lat| {
            if let (Some((x0, x1, tx)), Some((y0, y1, ty))) = (
                bracket_binary(&grid.lon, lon),
                bracket_binary(&grid.lat, lat),
            ) {
                let wx0 = 1.0 - tx;
                let wy0 = 1.0 - ty;
                let f00 = field[[y0, x0]];
                let f10 = field[[y0, x1]];
                let f01 = field[[y1, x0]];
                let f11 = field[[y1, x1]];
                *out = f00 * wx0 * wy0 + f10 * tx * wy0 + f01 * wx0 * ty + f11 * tx * ty;
            }
        });
    output
}

fn interp_zip_uniform_1pass(
    field: &Array2<f64>,
    grid: &RectilinearGrid,
    query_lon: &Array2<f64>,
    query_lat: &Array2<f64>,
) -> Array2<f64> {
    let mut output = Array2::from_elem(query_lon.dim(), f64::NAN);
    Zip::indexed(&mut output)
        .and(query_lon)
        .and(query_lat)
        .for_each(|(_j, _i), out, &lon, &lat| {
            if let (Some((x0, x1, tx)), Some((y0, y1, ty))) = (
                bracket_uniform(&grid.lon, lon),
                bracket_uniform(&grid.lat, lat),
            ) {
                let wx0 = 1.0 - tx;
                let wy0 = 1.0 - ty;
                let f00 = field[[y0, x0]];
                let f10 = field[[y0, x1]];
                let f01 = field[[y1, x0]];
                let f11 = field[[y1, x1]];
                *out = f00 * wx0 * wy0 + f10 * tx * wy0 + f01 * wx0 * ty + f11 * tx * ty;
            }
        });
    output
}

fn max_abs_diff(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    let mut max = 0.0;
    Zip::from(a).and(b).for_each(|&av, &bv| {
        if av.is_finite() && bv.is_finite() {
            let diff = (av - bv).abs();
            if diff > max {
                max = diff;
            }
        }
    });
    max
}

fn benchmark_once<F>(mut f: F) -> (Array2<f64>, std::time::Duration)
where
    F: FnMut() -> Array2<f64>,
{
    let start = Instant::now();
    let result = f();
    let duration = start.elapsed();
    (result, duration)
}

fn main() {
    println!("=== BILINEAR INTERPOLATION BENCHMARK ===\n");

    let src_width = 1000;
    let src_height = 1000;
    let dst_width = 256;
    let dst_height = 256;

    println!(
        "Preparing data ({}x{} -> {}x{})...",
        src_width, src_height, dst_width, dst_height
    );
    let field = generate_field(src_width, src_height);
    let (lon_grid, lat_grid) = generate_lon_lat_grid(src_width, src_height);
    let (query_lon, query_lat) =
        generate_query_meshgrid(-180.0, 180.0, -90.0, 90.0, dst_width, dst_height);
    let rect = infer_rectilinear_grid(&lon_grid, &lat_grid).expect("rectilinear grid");

    println!("\n--- Binary Search ---");

    println!("Running 1-pass Zip (binary)...");
    let (result_bin_1pass, time_bin_1pass) =
        benchmark_once(|| interp_zip_binary_1pass(&field, &rect, &query_lon, &query_lat));
    println!("  1-pass: {:?}", time_bin_1pass);

    println!("Running 2-pass Zip (binary)...");
    let (result_bin_2pass, time_bin_2pass) =
        benchmark_once(|| interp_zip_binary_2pass(&field, &rect, &query_lon, &query_lat));
    println!("  2-pass: {:?}", time_bin_2pass);

    println!("\n--- Uniform Grid ---");

    println!("Running 1-pass Zip (uniform)...");
    let (result_uni_1pass, time_uni_1pass) =
        benchmark_once(|| interp_zip_uniform_1pass(&field, &rect, &query_lon, &query_lat));
    println!("  1-pass: {:?}", time_uni_1pass);

    println!("Running 2-pass Zip (uniform)...");
    let (result_uni_2pass, time_uni_2pass) =
        benchmark_once(|| interp_zip_uniform_2pass(&field, &rect, &query_lon, &query_lat));
    println!("  2-pass: {:?}", time_uni_2pass);

    println!("\n--- NaN Handling (Production API) ---");
    
    println!("Running Strict NaN handling...");
    let (result_strict, time_strict) = benchmark_once(|| {
        bilinear_interpolate_georef_with_nan_handling(
            &field,
            &lon_grid,
            &lat_grid,
            &query_lon,
            &query_lat,
            NanHandling::Strict,
        )
        .unwrap()
    });
    println!("  Strict: {:?}", time_strict);

    println!("Running Partial Bilinear (default)...");
    let (result_partial, time_partial) = benchmark_once(|| {
        bilinear_interpolate_georef_with_nan_handling(
            &field,
            &lon_grid,
            &lat_grid,
            &query_lon,
            &query_lat,
            NanHandling::PartialBilinear,
        )
        .unwrap()
    });
    println!("  Partial: {:?}", time_partial);

    println!("\n--- Accuracy Check ---");
    let diff_1 = max_abs_diff(&result_bin_1pass, &result_bin_2pass);
    let diff_2 = max_abs_diff(&result_uni_1pass, &result_uni_2pass);
    let diff_3 = max_abs_diff(&result_bin_1pass, &result_uni_1pass);
    let diff_4 = max_abs_diff(&result_strict, &result_partial);
    println!("  Binary 1-pass vs 2-pass: {:.3e}", diff_1);
    println!("  Uniform 1-pass vs 2-pass: {:.3e}", diff_2);
    println!("  Binary vs Uniform: {:.3e}", diff_3);
    println!("  Strict vs Partial: {:.3e}", diff_4);

    println!("\n=== SUMMARY ===");
    println!("Binary search:");
    println!("  1-pass: {:?}", time_bin_1pass);
    println!("  2-pass: {:?}", time_bin_2pass);
    println!("Uniform grid:");
    println!("  1-pass: {:?}", time_uni_1pass);
    println!("  2-pass: {:?}", time_uni_2pass);
    println!("NaN handling (production):");
    println!("  Strict:  {:?}", time_strict);
    println!("  Partial: {:?} (default)", time_partial);
    
    let overhead = if time_partial > time_strict {
        let pct = ((time_partial.as_nanos() as f64 / time_strict.as_nanos() as f64) - 1.0) * 100.0;
        format!("+{:.1}% overhead", pct)
    } else {
        "No overhead".to_string()
    };
    println!("  Partial overhead: {}", overhead);
}
