# 🌍 geo-interp

Fast Georeferenced Bilinear Interpolation for Scientific Computing  
High-performance interpolation with automatic uniform grid optimization

## ✨ Why geo-interp?

Scientific computing often requires interpolating georeferenced data (satellite imagery, climate models, etc.) onto custom meshgrids. `geo-interp` provides blazing-fast bilinear interpolation with intelligent optimization for uniform grids, achieving **sub-2ms performance** for typical workloads.

### 🎯 Perfect For:
- 🛰️ Satellite data processing
- 🌡️ Climate model regridding
- 🗺️ Web map tile generation
- 📊 Scientific data visualization
- 🔬 Geospatial analysis pipelines

## 🧠 Intelligent Features

### ⚡ Automatic Grid Optimization
- **Uniform Grid Detection**: Automatically detects evenly-spaced grids (0.1% tolerance)
- **O(1) Lookup**: Direct index calculation for uniform grids (2× faster than binary search)
- **Smart Fallback**: Seamlessly falls back to binary search for non-uniform grids
- **Zero Configuration**: Works optimally out of the box

### 🌊 Smooth Coastline Handling (NEW in v0.2.0)
- **Partial Bilinear Interpolation**: Handles NaN values gracefully at coastlines
- **No Blocky Artifacts**: Smooth transitions between ocean and land
- **Minimal Overhead**: Only 6.4% slower than strict mode
- **Default Behavior**: Automatically enabled for better visualization

### ✨ Core Features
- **Rectilinear Grid Support**: Handles lon/lat grids where coordinates vary along one axis
- **Flexible NaN Handling**: Choose between strict (fast) or partial (smooth) modes
- **Type Safety**: Compile-time guarantees via Rust's type system
- **ndarray Integration**: Works seamlessly with the ndarray ecosystem

## Performance

`geo-interp` delivers exceptional performance for georeferenced interpolation:

### 📊 Benchmark Results

**Test Setup**: 1000×1000 source grid → 256×256 query meshgrid (65,536 interpolations)

| Method | Time | Throughput | Notes |
|--------|------|------------|-------|
| **Uniform Grid (internal)** | **1.52 ms** | **~660 tiles/sec/core** | Fastest |
| Binary Search (internal) | 3.10 ms | ~320 tiles/sec/core | Non-uniform grids |
| **Partial Bilinear (default)** | **4.87 ms** | **~205 tiles/sec/core** | ✅ Recommended |
| Strict NaN handling | 4.58 ms | ~218 tiles/sec/core | Blocky edges |

### 🧪 Real-World Impact
- **2× faster** than binary search for uniform grids
- **Sub-5ms latency** with smooth coastlines
- **6.4% overhead** for partial bilinear (worth it!)
- **LLVM auto-vectorization** optimizes the interpolation loop
- **Cache-friendly**: Single-pass design maximizes data locality

### 🌊 Coastline Comparison

![Coastline Comparison](docs/images/coastline_partial.png)

**Left**: Strict mode (blocky) | **Right**: Partial bilinear (smooth)

See `examples/coastline_demo.rs` for full visualization.

## 🚀 Quick Start

### Basic Usage

```rust
use geo_interp::{
    bilinear_interpolate_georef,
    generate_field, 
    generate_lon_lat_grid,
    generate_query_meshgrid
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a 100×100 georeferenced field
    let field = generate_field(100, 100);
    let (lon_grid, lat_grid) = generate_lon_lat_grid(100, 100);
    
    // Define query meshgrid (50×50 points)
    let (query_lon, query_lat) = generate_query_meshgrid(
        -170.0, 170.0,  // lon bounds
        -80.0, 80.0,    // lat bounds
        50, 50          // dimensions
    );
    
    // Perform interpolation (automatically optimized!)
    let result = bilinear_interpolate_georef(
        &field,
        &lon_grid,
        &lat_grid,
        &query_lon,
        &query_lat
    )?;
    
    println!("Interpolated {} points", result.len());
    Ok(())
}
```

### Production-Ready Example

```rust
use geo_interp::{
    bilinear_interpolate_georef, 
    bilinear_interpolate_georef_with_nan_handling,
    infer_rectilinear_grid,
    NanHandling
};
use ndarray::Array2;

// Load your real data
let field: Array2<f64> = load_satellite_data()?;
let lon_grid: Array2<f64> = load_longitude_grid()?;
let lat_grid: Array2<f64> = load_latitude_grid()?;

// Validate and inspect grid properties
let rect = infer_rectilinear_grid(&lon_grid, &lat_grid)?;
println!("Grid dimensions: {}×{}", rect.width(), rect.height());
println!("Uniform grid: {}", rect.is_uniform);

// Define your tile bounds
let (tile_lon, tile_lat) = generate_query_meshgrid(
    140.0, 141.0,  // 1° tile
    35.0, 36.0,
    256, 256       // standard tile size
);

// Default: Smooth coastlines (PartialBilinear)
let tile_data = bilinear_interpolate_georef(
    &field,
    &lon_grid,
    &lat_grid,
    &tile_lon,
    &tile_lat,
)?;

// Or explicit control for maximum speed
let tile_data_fast = bilinear_interpolate_georef_with_nan_handling(
    &field,
    &lon_grid,
    &lat_grid,
    &tile_lon,
    &tile_lat,
    NanHandling::Strict,  // 6% faster, blocky edges
)?;
```

## 🏗️ Architecture

### Grid Validation

`geo-interp` validates input grids and automatically detects optimization opportunities:

```rust
pub struct RectilinearGrid {
    pub lon: Array1<f64>,      // 1D longitude coordinates
    pub lat: Array1<f64>,      // 1D latitude coordinates
    pub is_uniform: bool,      // Automatic uniform detection
}
```

### Interpolation Strategy

```
┌─────────────────────────────────────┐
│  infer_rectilinear_grid()           │
│  ├─ Validate rectilinearity         │
│  ├─ Extract 1D coordinates          │
│  └─ Check uniformity (0.1% tol)     │
└─────────────────────────────────────┘
              ↓
┌─────────────────────────────────────┐
│  compute_weights()                  │
│  ├─ if is_uniform:                  │
│  │   └─ bracket_uniform() [O(1)]    │
│  └─ else:                           │
│      └─ bracket_binary() [O(log n)] │
└─────────────────────────────────────┘
              ↓
┌─────────────────────────────────────┐
│  Single-pass Zip interpolation      │
│  └─ LLVM auto-vectorization         │
└─────────────────────────────────────┘
```

## API Reference

### Core Functions

#### `bilinear_interpolate_georef`
```rust
pub fn bilinear_interpolate_georef<S>(
    field: &ArrayBase<S, Ix2>,
    lon_grid: &Array2<f64>,
    lat_grid: &Array2<f64>,
    query_lon: &Array2<f64>,
    query_lat: &Array2<f64>,
) -> Result<Array2<f64>, InterpolationError>
```
Performs bilinear interpolation with automatic optimization.

#### `infer_rectilinear_grid`
```rust
pub fn infer_rectilinear_grid(
    lon_grid: &Array2<f64>,
    lat_grid: &Array2<f64>,
) -> Result<RectilinearGrid, InterpolationError>
```
Validates and extracts 1D coordinates from 2D grids.

### Error Handling

```rust
pub enum InterpolationError {
    GridTooSmall { rows: usize, cols: usize },
    ShapeMismatch { expected, lon, lat },
    NonRectilinear,
}
```

## Testing

Run the test suite:
```bash
cargo test
```

Run benchmarks:
```bash
cargo run --release --bin bench_interp
```

## Configuration

### Uniform Grid Tolerance

The default relative tolerance for uniform grid detection is `0.1%` (1e-3). This works well for most scientific datasets. The check is performed automatically during `infer_rectilinear_grid()`.

### Optimization Tips

1. **Use uniform grids when possible**: 2× performance gain
2. **Pre-validate grids**: Call `infer_rectilinear_grid()` once and reuse
3. **Batch queries**: Process multiple tiles with the same source grid
4. **Profile your workload**: Use `bench_interp` as a template

## Future Enhancements

- 🔄 Parallel interpolation with `rayon`
- 🎯 Bicubic interpolation support
- 🌐 Spherical coordinate handling
- 📦 SIMD-optimized blending (if LLVM isn't enough)

## 📄 License

Licensed under the MIT License (LICENSE or [http://opensource.org/licenses/MIT](http://opensource.org/licenses/MIT)).

This permissive license allows you to use `geo-interp` in both open source and proprietary software projects.

## 🙏 Acknowledgments

Built with:
- [ndarray](https://github.com/rust-ndarray/ndarray) - N-dimensional arrays for Rust
- [thiserror](https://github.com/dtolnay/thiserror) - Ergonomic error handling

---

**Made with ❤️ for the scientific computing community**
