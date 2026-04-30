/**
 * GPU Compute Shader for Dynamic Band Generation
 *
 * Regenerates band data on GPU when variable font axis values change.
 * This enables the full Slug algorithm with band acceleration for variable fonts,
 * achieving O(sqrt(n)) curve tests per pixel instead of O(n).
 *
 * Algorithm (based on Slug paper and bands.rs):
 * 1. For each glyph, compute band count = clamp(sqrt(curve_count), 1, 16)
 * 2. Divide glyph bbox into equal-width horizontal bands
 * 3. For each band, find intersecting curves
 * 4. Sort curves by max Y (descending) for forward list
 * 5. Sort curves by min Y (ascending) for reverse list
 * 6. Compute split location as median of curve centers
 */

// Maximum bands per direction (from Slug spec)
const MAX_BANDS = 16;

// Maximum curves per glyph we support for band generation
const MAX_CURVES_PER_GLYPH = 512;

/**
 * Pass 1: Count curves per band and compute band metadata
 *
 * This shader runs one workgroup per glyph. Each thread handles
 * a subset of the glyph's curves, and we use atomics to count
 * curves per band.
 */
export const BAND_COUNT_SHADER_CODE = /* wgsl */ `
struct BandParams {
  glyph_count: u32,
  max_bands: u32,
  total_curves: u32,
  _pad: u32,
}

struct GlyphInfo {
  curve_offset: u32,
  curve_count: u32,
  band_offset: u32,      // Where this glyph's bands start in output
  band_count: u32,       // Number of bands for this glyph
  bbox_min_x: f32,
  bbox_min_y: f32,
  bbox_max_x: f32,
  bbox_max_y: f32,
}

struct Curve {
  p1_x: f32,
  p1_y: f32,
  p2_x: f32,
  p2_y: f32,
  p3_x: f32,
  p3_y: f32,
}

struct BandHeader {
  curve_count: u32,
  split_location: f32,
  data_offset: u32,
  _pad: u32,
}

@group(0) @binding(0) var<uniform> params: BandParams;
@group(0) @binding(1) var<storage, read> glyph_info: array<GlyphInfo>;
@group(0) @binding(2) var<storage, read> curves: array<Curve>;
@group(0) @binding(3) var<storage, read_write> band_headers: array<BandHeader>;
@group(0) @binding(4) var<storage, read_write> band_curve_counts: array<atomic<u32>>;

// Shared memory for counting curves per band within workgroup
var<workgroup> band_counts: array<atomic<u32>, ${MAX_BANDS}>;
var<workgroup> band_min_y: array<f32, ${MAX_BANDS}>;
var<workgroup> band_max_y: array<f32, ${MAX_BANDS}>;
var<workgroup> glyph_band_count: u32;
var<workgroup> glyph_band_offset: u32;
var<workgroup> glyph_band_width: f32;
var<workgroup> glyph_bbox_min_y: f32;

@compute @workgroup_size(64)
fn main(
  @builtin(global_invocation_id) global_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
) {
  let glyph_idx = workgroup_id.x;
  if (glyph_idx >= params.glyph_count) {
    return;
  }

  let info = glyph_info[glyph_idx];
  let local_idx = local_id.x;

  // Initialize shared memory (first 16 threads)
  if (local_idx < ${MAX_BANDS}u) {
    atomicStore(&band_counts[local_idx], 0u);
    band_min_y[local_idx] = 1e10;
    band_max_y[local_idx] = -1e10;
  }

  // First thread sets up glyph-level data
  if (local_idx == 0u) {
    // Compute band count: sqrt(curve_count), clamped 1-16
    let curve_count_f = f32(info.curve_count);
    glyph_band_count = clamp(u32(ceil(sqrt(curve_count_f))), 1u, params.max_bands);
    glyph_band_offset = info.band_offset;
    glyph_bbox_min_y = info.bbox_min_y;

    let range = info.bbox_max_y - info.bbox_min_y;
    glyph_band_width = select(range / f32(glyph_band_count), 1.0, range <= 0.0);
  }

  workgroupBarrier();

  // Each thread processes a subset of curves
  let curves_per_thread = (info.curve_count + 63u) / 64u;
  let start_curve = local_idx * curves_per_thread;
  let end_curve = min(start_curve + curves_per_thread, info.curve_count);

  for (var i = start_curve; i < end_curve; i++) {
    let curve_idx = info.curve_offset + i;
    let curve = curves[curve_idx];

    // Compute curve bounding box
    let min_y = min(min(curve.p1_y, curve.p2_y), curve.p3_y);
    let max_y = max(max(curve.p1_y, curve.p2_y), curve.p3_y);

    // Find which bands this curve intersects
    let band_start = u32(floor((min_y - glyph_bbox_min_y) / glyph_band_width));
    let band_end = u32(floor((max_y - glyph_bbox_min_y) / glyph_band_width));

    for (var b = band_start; b <= min(band_end, glyph_band_count - 1u); b++) {
      atomicAdd(&band_counts[b], 1u);
    }
  }

  workgroupBarrier();

  // First thread writes band headers
  if (local_idx == 0u) {
    var data_offset = 0u;
    for (var b = 0u; b < glyph_band_count; b++) {
      let count = atomicLoad(&band_counts[b]);
      let band_idx = glyph_band_offset + b;

      band_headers[band_idx].curve_count = count;
      band_headers[band_idx].data_offset = data_offset;
      // split_location will be computed in pass 2
      band_headers[band_idx].split_location = 0.0;
      band_headers[band_idx]._pad = 0u;

      // Store count for allocation in pass 2
      atomicStore(&band_curve_counts[band_idx], count);

      data_offset += count * 2u; // 2 indices per curve (forward + reverse)
    }
  }
}
`;

/**
 * Pass 2: Assign curves to bands and sort
 *
 * This shader populates the band indices arrays with sorted curve indices.
 * Uses a simple insertion sort within each band (adequate for small band sizes).
 */
export const BAND_POPULATE_SHADER_CODE = /* wgsl */ `
struct BandParams {
  glyph_count: u32,
  max_bands: u32,
  total_curves: u32,
  _pad: u32,
}

struct GlyphInfo {
  curve_offset: u32,
  curve_count: u32,
  band_offset: u32,
  band_count: u32,
  bbox_min_x: f32,
  bbox_min_y: f32,
  bbox_max_x: f32,
  bbox_max_y: f32,
}

struct Curve {
  p1_x: f32,
  p1_y: f32,
  p2_x: f32,
  p2_y: f32,
  p3_x: f32,
  p3_y: f32,
}

struct BandHeader {
  curve_count: u32,
  split_location: f32,
  data_offset: u32,
  _pad: u32,
}

struct CurveExtent {
  index: u32,
  min_x: f32,
  max_x: f32,
  center_x: f32,
}

@group(0) @binding(0) var<uniform> params: BandParams;
@group(0) @binding(1) var<storage, read> glyph_info: array<GlyphInfo>;
@group(0) @binding(2) var<storage, read> curves: array<Curve>;
@group(0) @binding(3) var<storage, read_write> band_headers: array<BandHeader>;
@group(0) @binding(4) var<storage, read_write> band_indices: array<u32>;

// Shared memory for curve extents in this band
var<workgroup> extents: array<CurveExtent, ${MAX_CURVES_PER_GLYPH}>;
var<workgroup> extent_count: atomic<u32>;
var<workgroup> glyph_band_count: u32;
var<workgroup> glyph_band_offset: u32;
var<workgroup> glyph_band_width: f32;
var<workgroup> glyph_bbox_min_y: f32;
var<workgroup> glyph_indices_offset: u32;

// Sort extents by max_x descending (for forward list)
fn sort_by_max_x_desc(count: u32) {
  // Simple bubble sort - adequate for small counts (typically < 50)
  for (var i = 0u; i < count; i++) {
    for (var j = i + 1u; j < count; j++) {
      if (extents[j].max_x > extents[i].max_x) {
        let temp = extents[i];
        extents[i] = extents[j];
        extents[j] = temp;
      }
    }
  }
}

// Sort extents by min_x ascending (for reverse list)
fn sort_by_min_x_asc(count: u32) {
  for (var i = 0u; i < count; i++) {
    for (var j = i + 1u; j < count; j++) {
      if (extents[j].min_x < extents[i].min_x) {
        let temp = extents[i];
        extents[i] = extents[j];
        extents[j] = temp;
      }
    }
  }
}

@compute @workgroup_size(64)
fn main(
  @builtin(global_invocation_id) global_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
) {
  let glyph_idx = workgroup_id.x;
  if (glyph_idx >= params.glyph_count) {
    return;
  }

  let info = glyph_info[glyph_idx];
  let local_idx = local_id.x;

  // First thread sets up glyph-level data
  if (local_idx == 0u) {
    let curve_count_f = f32(info.curve_count);
    glyph_band_count = clamp(u32(ceil(sqrt(curve_count_f))), 1u, params.max_bands);
    glyph_band_offset = info.band_offset;
    glyph_bbox_min_y = info.bbox_min_y;

    let range = info.bbox_max_y - info.bbox_min_y;
    glyph_band_width = select(range / f32(glyph_band_count), 1.0, range <= 0.0);

    // Calculate where this glyph's band indices start
    // Sum up all previous glyphs' band data sizes
    var offset = 0u;
    for (var g = 0u; g < glyph_idx; g++) {
      let prev_info = glyph_info[g];
      let prev_band_count = clamp(u32(ceil(sqrt(f32(prev_info.curve_count)))), 1u, params.max_bands);
      for (var b = 0u; b < prev_band_count; b++) {
        let prev_band_idx = prev_info.band_offset + b;
        offset += band_headers[prev_band_idx].curve_count * 2u;
      }
    }
    glyph_indices_offset = offset;
  }

  workgroupBarrier();

  // Process each band for this glyph
  for (var band_local = 0u; band_local < glyph_band_count; band_local++) {
    let band_idx = glyph_band_offset + band_local;
    let band_min = glyph_bbox_min_y + f32(band_local) * glyph_band_width;
    let band_max = band_min + glyph_band_width;

    // Reset extent count
    if (local_idx == 0u) {
      atomicStore(&extent_count, 0u);
    }
    workgroupBarrier();

    // Collect curves that intersect this band
    let curves_per_thread = (info.curve_count + 63u) / 64u;
    let start_curve = local_idx * curves_per_thread;
    let end_curve = min(start_curve + curves_per_thread, info.curve_count);

    for (var i = start_curve; i < end_curve; i++) {
      let curve_idx = info.curve_offset + i;
      let curve = curves[curve_idx];

      let curve_min_y = min(min(curve.p1_y, curve.p2_y), curve.p3_y);
      let curve_max_y = max(max(curve.p1_y, curve.p2_y), curve.p3_y);

      // Check if curve intersects this band
      if (curve_max_y >= band_min && curve_min_y <= band_max) {
        let slot = atomicAdd(&extent_count, 1u);
        if (slot < ${MAX_CURVES_PER_GLYPH}u) {
          let min_x = min(min(curve.p1_x, curve.p2_x), curve.p3_x);
          let max_x = max(max(curve.p1_x, curve.p2_x), curve.p3_x);
          extents[slot] = CurveExtent(i, min_x, max_x, (min_x + max_x) * 0.5);
        }
      }
    }

    workgroupBarrier();

    // First thread sorts and writes indices
    if (local_idx == 0u) {
      let count = min(atomicLoad(&extent_count), ${MAX_CURVES_PER_GLYPH}u);
      let header = band_headers[band_idx];

      // Compute split location (median of centers)
      var split_loc = 0.0;
      if (count > 0u) {
        // Simple median approximation: average of centers
        var sum = 0.0;
        for (var i = 0u; i < count; i++) {
          sum += extents[i].center_x;
        }
        split_loc = sum / f32(count);
      }
      band_headers[band_idx].split_location = split_loc;

      // Calculate base offset for this band's indices
      var band_base_offset = glyph_indices_offset;
      for (var b = 0u; b < band_local; b++) {
        band_base_offset += band_headers[glyph_band_offset + b].curve_count * 2u;
      }

      // Sort by max_x descending and write forward indices
      sort_by_max_x_desc(count);
      for (var i = 0u; i < count; i++) {
        band_indices[band_base_offset + i] = extents[i].index;
      }

      // Sort by min_x ascending and write reverse indices
      sort_by_min_x_asc(count);
      for (var i = 0u; i < count; i++) {
        band_indices[band_base_offset + count + i] = extents[i].index;
      }
    }

    workgroupBarrier();
  }
}
`;

/**
 * Combined single-pass band generation shader
 *
 * For simpler integration, this shader does everything in one pass.
 * Less efficient but easier to integrate initially.
 */
export const BAND_GENERATE_SHADER_CODE = /* wgsl */ `
struct BandParams {
  glyph_count: u32,
  max_bands: u32,
  total_curves: u32,
  max_indices_per_glyph: u32,  // Pre-allocated space per glyph
}

struct GlyphInputInfo {
  curve_offset: u32,
  curve_count: u32,
  _pad0: u32,
  _pad1: u32,
  bbox_min_x: f32,
  bbox_min_y: f32,
  bbox_max_x: f32,
  bbox_max_y: f32,
}

struct GlyphOutputInfo {
  h_band_offset: u32,
  v_band_offset: u32,
  h_band_count: u32,
  v_band_count: u32,
}

struct Curve {
  p1_x: f32,
  p1_y: f32,
  p2_x: f32,
  p2_y: f32,
  p3_x: f32,
  p3_y: f32,
}

struct BandHeader {
  curve_count: u32,
  split_location: f32,
  data_offset: u32,
  _pad: u32,
}

@group(0) @binding(0) var<uniform> params: BandParams;
@group(0) @binding(1) var<storage, read> glyph_input: array<GlyphInputInfo>;
@group(0) @binding(2) var<storage, read> curves: array<Curve>;
@group(0) @binding(3) var<storage, read_write> glyph_output: array<GlyphOutputInfo>;
@group(0) @binding(4) var<storage, read_write> band_headers: array<BandHeader>;
@group(0) @binding(5) var<storage, read_write> band_indices: array<u32>;

// Shared memory for this workgroup (one glyph)
var<workgroup> curve_min_y: array<f32, ${MAX_CURVES_PER_GLYPH}>;
var<workgroup> curve_max_y: array<f32, ${MAX_CURVES_PER_GLYPH}>;
var<workgroup> curve_min_x: array<f32, ${MAX_CURVES_PER_GLYPH}>;
var<workgroup> curve_max_x: array<f32, ${MAX_CURVES_PER_GLYPH}>;
var<workgroup> w_band_count: u32;
var<workgroup> w_band_width: f32;
var<workgroup> w_bbox_min_y: f32;
var<workgroup> w_curve_count: u32;

@compute @workgroup_size(64)
fn main(
  @builtin(local_invocation_id) local_id: vec3<u32>,
  @builtin(workgroup_id) workgroup_id: vec3<u32>,
) {
  let glyph_idx = workgroup_id.x;
  if (glyph_idx >= params.glyph_count) {
    return;
  }

  let info = glyph_input[glyph_idx];
  let local_idx = local_id.x;
  let curve_count = min(info.curve_count, ${MAX_CURVES_PER_GLYPH}u);

  // First thread computes band parameters
  if (local_idx == 0u) {
    w_curve_count = curve_count;
    w_band_count = select(
      clamp(u32(ceil(sqrt(f32(curve_count)))), 1u, params.max_bands),
      0u,
      curve_count < 2u
    );
    w_bbox_min_y = info.bbox_min_y;
    let range = info.bbox_max_y - info.bbox_min_y;
    w_band_width = select(range / f32(max(w_band_count, 1u)), 1.0, range <= 0.0 || w_band_count == 0u);
  }

  workgroupBarrier();

  // Each thread computes bboxes for a subset of curves
  let curves_per_thread = (curve_count + 63u) / 64u;
  let start = local_idx * curves_per_thread;
  let end = min(start + curves_per_thread, curve_count);

  for (var i = start; i < end; i++) {
    let c = curves[info.curve_offset + i];
    curve_min_y[i] = min(min(c.p1_y, c.p2_y), c.p3_y);
    curve_max_y[i] = max(max(c.p1_y, c.p2_y), c.p3_y);
    curve_min_x[i] = min(min(c.p1_x, c.p2_x), c.p3_x);
    curve_max_x[i] = max(max(c.p1_x, c.p2_x), c.p3_x);
  }

  workgroupBarrier();

  // Only first thread processes bands (simple but correct)
  if (local_idx == 0u && w_band_count > 0u) {
    // Output glyph band info
    let band_base = glyph_idx * params.max_bands;
    let indices_base = glyph_idx * params.max_indices_per_glyph;

    glyph_output[glyph_idx] = GlyphOutputInfo(
      band_base,      // h_band_offset
      0u,             // v_band_offset (unused for now)
      w_band_count,   // h_band_count
      0u              // v_band_count (unused for now)
    );

    var indices_offset = 0u;

    for (var b = 0u; b < w_band_count; b++) {
      let band_min = w_bbox_min_y + f32(b) * w_band_width;
      let band_max = band_min + w_band_width;

      // Collect curves in this band
      var band_curves: array<u32, 128>;
      var band_curve_count = 0u;
      var center_sum = 0.0;

      for (var i = 0u; i < w_curve_count; i++) {
        if (curve_max_y[i] >= band_min && curve_min_y[i] <= band_max) {
          if (band_curve_count < 128u) {
            band_curves[band_curve_count] = i;
            center_sum += (curve_min_x[i] + curve_max_x[i]) * 0.5;
            band_curve_count += 1u;
          }
        }
      }

      // Write band header
      let split_loc = select(center_sum / f32(band_curve_count), 0.0, band_curve_count == 0u);
      band_headers[band_base + b] = BandHeader(
        band_curve_count,
        split_loc,
        indices_base + indices_offset,
        0u
      );

      // Sort by max_x descending (bubble sort - simple and correct for small counts)
      for (var i = 0u; i < band_curve_count; i++) {
        for (var j = i + 1u; j < band_curve_count; j++) {
          if (curve_max_x[band_curves[j]] > curve_max_x[band_curves[i]]) {
            let temp = band_curves[i];
            band_curves[i] = band_curves[j];
            band_curves[j] = temp;
          }
        }
      }

      // Write forward indices
      for (var i = 0u; i < band_curve_count; i++) {
        band_indices[indices_base + indices_offset + i] = band_curves[i];
      }

      // Sort by min_x ascending
      for (var i = 0u; i < band_curve_count; i++) {
        for (var j = i + 1u; j < band_curve_count; j++) {
          if (curve_min_x[band_curves[j]] < curve_min_x[band_curves[i]]) {
            let temp = band_curves[i];
            band_curves[i] = band_curves[j];
            band_curves[j] = temp;
          }
        }
      }

      // Write reverse indices
      for (var i = 0u; i < band_curve_count; i++) {
        band_indices[indices_base + indices_offset + band_curve_count + i] = band_curves[i];
      }

      indices_offset += band_curve_count * 2u;
    }
  }
}
`;

export { MAX_BANDS, MAX_CURVES_PER_GLYPH };
