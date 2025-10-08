use geo_interp::{
    bilinear_interpolate_georef_with_nan_handling, generate_lon_lat_grid,
    generate_query_meshgrid, infer_rectilinear_grid, NanHandling,
};
use image::{ImageBuffer, Rgb};
use ndarray::Array2;

/// Create a synthetic field with a "coastline" (NaN values forming land).
/// Values vary with distance from coastline for better visualization.
fn create_coastline_field(width: usize, height: usize) -> Array2<f64> {
    let mut field = Array2::zeros((height, width));

    for j in 0..height {
        for i in 0..width {
            // Calculate distance from diagonal coastline
            let dist_to_diagonal = (i + j) as f64 - width as f64;
            
            // Calculate distance from island center
            let dx = i as f64 - width as f64 * 0.3;
            let dy = j as f64 - height as f64 * 0.3;
            let dist_to_island = (dx * dx + dy * dy).sqrt() - 15.0;
            
            // Minimum distance to any land
            let dist_to_land = dist_to_diagonal.min(dist_to_island);
            
            if dist_to_land > 0.0 {
                // Ocean: temperature varies with distance from coast
                // Warmer water further from land
                field[[j, i]] = 20.0 + (dist_to_land / 10.0).min(10.0);
            } else {
                // Land: NaN
                field[[j, i]] = f64::NAN;
            }
        }
    }

    field
}

/// Convert interpolated field to RGB image with smooth blending.
fn field_to_image(field: &Array2<f64>, show_gradient: bool) -> ImageBuffer<Rgb<u8>, Vec<u8>> {
    let (height, width) = field.dim();
    let mut img = ImageBuffer::new(width as u32, height as u32);

    // Find min/max for normalization
    let mut min_val = f64::INFINITY;
    let mut max_val = f64::NEG_INFINITY;
    for &val in field.iter() {
        if val.is_finite() {
            min_val = min_val.min(val);
            max_val = max_val.max(val);
        }
    }

    for j in 0..height {
        for i in 0..width {
            let value = field[[j, i]];
            let color = if value.is_finite() {
                if show_gradient && max_val > min_val {
                    // Smooth gradient from min to max
                    let normalized = ((value - min_val) / (max_val - min_val)).clamp(0.0, 1.0);
                    let intensity = (normalized * 255.0) as u8;
                    Rgb([intensity, 200, 50])
                } else {
                    // Solid ocean color
                    Rgb([100, 200, 50])
                }
            } else {
                // Land: gray
                Rgb([180, 180, 180])
            };
            img.put_pixel(i as u32, j as u32, color);
        }
    }

    img
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("🌊 Coastline Interpolation Demo\n");

    // Create source grid (100x100) with coastline
    let src_size = 100;
    let field = create_coastline_field(src_size, src_size);
    let (lon_grid, lat_grid) = generate_lon_lat_grid(src_size, src_size);

    println!("Source grid: {}×{}", src_size, src_size);
    println!("Creating coastline with NaN values...\n");

    // Save source field
    let src_img = field_to_image(&field, false);
    src_img.save("coastline_source.png")?;
    println!("✅ Saved: coastline_source.png (source grid)");

    // Interpolate to higher resolution (400x400)
    let dst_size = 400;
    let (query_lon, query_lat) =
        generate_query_meshgrid(-180.0, 180.0, -90.0, 90.0, dst_size, dst_size);

    println!("\nInterpolating to {}×{} grid...", dst_size, dst_size);

    // Method 1: Strict (blocky coastline)
    println!("\n1️⃣  Strict NaN handling (blocky)...");
    let result_strict = bilinear_interpolate_georef_with_nan_handling(
        &field,
        &lon_grid,
        &lat_grid,
        &query_lon,
        &query_lat,
        NanHandling::Strict,
    )?;

    let strict_img = field_to_image(&result_strict, true);
    strict_img.save("coastline_strict.png")?;
    println!("✅ Saved: coastline_strict.png");

    // Method 2: Partial bilinear (smooth coastline)
    println!("\n2️⃣  Partial bilinear (smooth)...");
    let result_partial = bilinear_interpolate_georef_with_nan_handling(
        &field,
        &lon_grid,
        &lat_grid,
        &query_lon,
        &query_lat,
        NanHandling::PartialBilinear,
    )?;

    let partial_img = field_to_image(&result_partial, true);
    partial_img.save("coastline_partial.png")?;
    println!("✅ Saved: coastline_partial.png");

    // Statistics
    let rect = infer_rectilinear_grid(&lon_grid, &lat_grid)?;
    let strict_valid = result_strict.iter().filter(|v| v.is_finite()).count();
    let partial_valid = result_partial.iter().filter(|v| v.is_finite()).count();

    println!("\n📊 Results:");
    println!("  Grid type: {}", if rect.is_uniform { "Uniform" } else { "Non-uniform" });
    println!("  Strict valid pixels:  {}/{} ({:.1}%)", 
        strict_valid, result_strict.len(), 
        strict_valid as f64 / result_strict.len() as f64 * 100.0);
    println!("  Partial valid pixels: {}/{} ({:.1}%)", 
        partial_valid, result_partial.len(),
        partial_valid as f64 / result_partial.len() as f64 * 100.0);
    println!("  Improvement: +{} pixels ({:.1}%)",
        partial_valid - strict_valid,
        (partial_valid - strict_valid) as f64 / result_partial.len() as f64 * 100.0);

    println!("\n🎨 Visual comparison:");
    println!("  • coastline_source.png  - Original 100×100 grid");
    println!("  • coastline_strict.png  - Strict mode (blocky edges)");
    println!("  • coastline_partial.png - Partial bilinear (smooth edges)");
    println!("\n✨ Notice how partial bilinear creates smooth coastline transitions!");

    Ok(())
}
