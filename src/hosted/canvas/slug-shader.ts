/**
 * WGSL Shader for GPU font rendering using the Slug algorithm
 *
 * Based on Lengyel 2017 "GPU-Centered Font Rendering"
 *
 * The Slug algorithm uses ray casting to determine if a pixel is inside
 * or outside a glyph. Bands are used to limit which curves need to be tested.
 */

export const SLUG_SHADER_CODE = /* wgsl */ `
// ============================================================================
// Structures
// ============================================================================

struct Uniforms {
  // Transform matrix for view (includes zoom and pan)
  view_transform: mat4x4<f32>,
  // Canvas dimensions
  canvas_width: f32,
  canvas_height: f32,
  // Font size in pixels
  font_size: f32,
  // Units per em from font
  units_per_em: f32,
  // Text color (fallback, overridden by per-instance color)
  color: vec4<f32>,
  // Background color (for blending)
  bg_color: vec4<f32>,
  // Node flip scale (-1 = flipped, 1 = normal)
  node_scale_x: f32,
  node_scale_y: f32,
  // Node center for transformations (world coordinates)
  node_center_x: f32,
  node_center_y: f32,
  // Node rotation in radians (clockwise) - Z axis rotation
  node_rotation: f32,
  // 3D rotation angles (pitch/yaw for perspective effect)
  node_rotation_x: f32,  // X axis rotation (pitch)
  node_rotation_y: f32,  // Y axis rotation (yaw)
  // Perspective distance for foreshortening (larger = weaker effect)
  perspective_distance: f32,
}

struct GlyphInstance {
  // Glyph ID to look up in glyph data
  glyph_id: u32,
  // Position in screen space
  x: f32,
  y: f32,
  // Padding for alignment
  _pad: f32,
  // Per-instance color (RGBA, 0-1)
  color: vec4<f32>,
  // World-space clip rect (minX, minY, maxX, maxY)
  clip_rect: vec4<f32>,
}

struct GlyphData {
  // Curve offset and count
  curve_offset: u32,
  curve_count: u32,
  // Band offsets
  h_band_offset: u32,
  v_band_offset: u32,
  // Band counts (packed as u16)
  h_band_count: u32,
  v_band_count: u32,
  // Bounding box
  bbox_min_x: f32,
  bbox_min_y: f32,
  bbox_max_x: f32,
  bbox_max_y: f32,
  // Metrics
  advance_width: f32,
  left_side_bearing: f32,
}

struct QuadraticCurve {
  // P1: start point
  p1_x: f32,
  p1_y: f32,
  // P2: control point
  p2_x: f32,
  p2_y: f32,
  // P3: end point
  p3_x: f32,
  p3_y: f32,
}

struct Band {
  // Number of curves in this band
  curve_count: u32,
  // Split location (median of curve centers)
  split_location: f32,
  // Offset into band indices array
  data_offset: u32,
  // Padding
  _pad: u32,
}

struct VertexOutput {
  @builtin(position) position: vec4<f32>,
  // UV coordinates within glyph bbox (0-1)
  @location(0) uv: vec2<f32>,
  // Glyph index in instances array
  @location(1) @interpolate(flat) glyph_index: u32,
  // Per-instance color passed through from vertex
  @location(2) @interpolate(flat) instance_color: vec4<f32>,
  // World-space clip rect (minX, minY, maxX, maxY)
  @location(3) @interpolate(flat) clip_rect: vec4<f32>,
  // World-space position for clip testing
  @location(4) world_pos: vec2<f32>,
}

// ============================================================================
// Bindings
// ============================================================================

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> glyph_instances: array<GlyphInstance>;
@group(0) @binding(2) var<storage, read> glyph_data: array<GlyphData>;
@group(0) @binding(3) var<storage, read> curves: array<QuadraticCurve>;
@group(0) @binding(4) var<storage, read> bands: array<Band>;
@group(0) @binding(5) var<storage, read> band_indices: array<u32>;

// ============================================================================
// Vertex Shader
// ============================================================================

@vertex
fn vs_main(
  @builtin(vertex_index) vertex_index: u32,
  @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
  let instance = glyph_instances[instance_index];
  let glyph = glyph_data[instance.glyph_id];

  // Calculate scale from font units to pixels
  let scale = uniforms.font_size / uniforms.units_per_em;

  // Get bbox in font units (Y points up in font coordinates)
  let bbox_min = vec2<f32>(glyph.bbox_min_x, glyph.bbox_min_y);
  let bbox_max = vec2<f32>(glyph.bbox_max_x, glyph.bbox_max_y);

  // Calculate quad corners (2 triangles = 6 vertices per glyph)
  // Vertex order: 0-1-2, 2-1-3 (counter-clockwise)
  // Figma geometry is Y-down (screen space), so no Y-flip needed.
  // UV maps directly: (0,0) = bbox_min (top-left), (1,1) = bbox_max (bottom-right)
  var local_pos: vec2<f32>;
  var uv: vec2<f32>;

  let quad_index = vertex_index % 6u;
  switch quad_index {
    case 0u: { // Top-left
      local_pos = vec2<f32>(bbox_min.x, bbox_min.y);
      uv = vec2<f32>(0.0, 0.0);
    }
    case 1u: { // Top-right
      local_pos = vec2<f32>(bbox_max.x, bbox_min.y);
      uv = vec2<f32>(1.0, 0.0);
    }
    case 2u: { // Bottom-left
      local_pos = vec2<f32>(bbox_min.x, bbox_max.y);
      uv = vec2<f32>(0.0, 1.0);
    }
    case 3u: { // Bottom-left (second triangle)
      local_pos = vec2<f32>(bbox_min.x, bbox_max.y);
      uv = vec2<f32>(0.0, 1.0);
    }
    case 4u: { // Top-right (second triangle)
      local_pos = vec2<f32>(bbox_max.x, bbox_min.y);
      uv = vec2<f32>(1.0, 0.0);
    }
    case 5u: { // Bottom-right
      local_pos = vec2<f32>(bbox_max.x, bbox_max.y);
      uv = vec2<f32>(1.0, 1.0);
    }
    default: {
      local_pos = vec2<f32>(0.0, 0.0);
      uv = vec2<f32>(0.0, 0.0);
    }
  }

  // Transform: font units -> pixels -> clip space
  let world_pos = vec2<f32>(instance.x, instance.y) + local_pos * scale;

  // Apply node flip transformation around node center
  // flip(x) = center + (x - center) * scale = x * scale + center * (1 - scale)
  let flipped_pos = vec2<f32>(
    world_pos.x * uniforms.node_scale_x + uniforms.node_center_x * (1.0 - uniforms.node_scale_x),
    world_pos.y * uniforms.node_scale_y + uniforms.node_center_y * (1.0 - uniforms.node_scale_y)
  );

  // Get center for rotation
  let center = vec2<f32>(uniforms.node_center_x, uniforms.node_center_y);
  let relative = flipped_pos - center;

  // Apply 3D rotation (X, Y, Z Euler angles)
  // Start with point in 3D space (z=0)
  var pos3d = vec3<f32>(relative.x, relative.y, 0.0);

  // Rotation around Z axis (existing 2D rotation)
  let cos_z = cos(uniforms.node_rotation);
  let sin_z = sin(uniforms.node_rotation);
  pos3d = vec3<f32>(
    pos3d.x * cos_z - pos3d.y * sin_z,
    pos3d.x * sin_z + pos3d.y * cos_z,
    pos3d.z
  );

  // Rotation around X axis (pitch)
  let cos_x = cos(uniforms.node_rotation_x);
  let sin_x = sin(uniforms.node_rotation_x);
  pos3d = vec3<f32>(
    pos3d.x,
    pos3d.y * cos_x - pos3d.z * sin_x,
    pos3d.y * sin_x + pos3d.z * cos_x
  );

  // Rotation around Y axis (yaw)
  let cos_y = cos(uniforms.node_rotation_y);
  let sin_y = sin(uniforms.node_rotation_y);
  pos3d = vec3<f32>(
    pos3d.x * cos_y + pos3d.z * sin_y,
    pos3d.y,
    -pos3d.x * sin_y + pos3d.z * cos_y
  );

  // Apply perspective projection
  // perspective_distance controls the camera distance (larger = weaker effect)
  let d = uniforms.perspective_distance;
  // Clamp z to prevent objects from going behind the camera
  // Keep z > -d * 0.9 to avoid extreme distortion and division issues
  let clamped_z = max(pos3d.z, -d * 0.9);
  let perspective_scale = d / (d + clamped_z);
  let projected = vec2<f32>(
    pos3d.x * perspective_scale,
    pos3d.y * perspective_scale
  );

  // Translate back to world position
  let rotated_pos = projected + center;

  // Apply view transform
  let transformed = uniforms.view_transform * vec4<f32>(rotated_pos, 0.0, 1.0);

  // Map z-depth to [0, 1] range for depth buffer.
  // Nearer to camera (negative z) = smaller depth value = wins depth test.
  // Range: z=0 maps to 0.5, z=-d*0.9 maps to 0.0, z=+d maps to 1.0
  let depth = clamp((clamped_z + d) / (2.0 * d), 0.0, 1.0);

  // Convert to clip space (-1 to 1)
  let clip_pos = vec4<f32>(
    (transformed.x / uniforms.canvas_width) * 2.0 - 1.0,
    1.0 - (transformed.y / uniforms.canvas_height) * 2.0, // Flip Y
    depth,
    1.0
  );

  var output: VertexOutput;
  output.position = clip_pos;
  output.uv = uv;
  output.glyph_index = instance_index;
  output.instance_color = instance.color;
  output.clip_rect = instance.clip_rect;
  output.world_pos = world_pos;

  return output;
}

// ============================================================================
// Fragment Shader - Slug Algorithm
// ============================================================================

// Solve quadratic equation ax² + bx + c = 0
// Returns number of real roots, roots stored in out_roots
fn solve_quadratic(a: f32, b: f32, c: f32, out_roots: ptr<function, array<f32, 2>>) -> u32 {
  let epsilon = 0.0001;

  if abs(a) < epsilon {
    // Linear equation: bx + c = 0
    if abs(b) < epsilon {
      return 0u;
    }
    (*out_roots)[0] = -c / b;
    return 1u;
  }

  let discriminant = b * b - 4.0 * a * c;

  if discriminant < 0.0 {
    return 0u;
  }

  if discriminant < epsilon {
    (*out_roots)[0] = -b / (2.0 * a);
    return 1u;
  }

  let sqrt_d = sqrt(discriminant);
  (*out_roots)[0] = (-b - sqrt_d) / (2.0 * a);
  (*out_roots)[1] = (-b + sqrt_d) / (2.0 * a);
  return 2u;
}

// Test if a horizontal ray from (px, py) going in +X direction intersects the curve
// Returns winding contribution: +1 for upward crossing, -1 for downward
fn test_curve_intersection_horizontal(
  curve: QuadraticCurve,
  px: f32,
  py: f32,
) -> i32 {
  // Quadratic Bézier: B(t) = (1-t)²P1 + 2(1-t)tP2 + t²P3
  // We need to find t where B(t).y = py, then check if B(t).x > px

  let p1y = curve.p1_y;
  let p2y = curve.p2_y;
  let p3y = curve.p3_y;

  // Early exit: if ray is completely above or below curve bbox, no intersection
  let min_y = min(min(p1y, p2y), p3y);
  let max_y = max(max(p1y, p2y), p3y);
  if py < min_y || py > max_y {
    return 0;
  }

  // Coefficients for y(t) = at² + bt + c
  let a = p1y - 2.0 * p2y + p3y;
  let b = 2.0 * (p2y - p1y);
  let c = p1y - py;

  var roots: array<f32, 2>;
  let num_roots = solve_quadratic(a, b, c, &roots);

  var crossings = 0;

  for (var i = 0u; i < num_roots; i++) {
    let t = roots[i];

    // Use half-open interval [0, 1) to avoid double-counting shared vertices
    // This ensures each endpoint is counted by exactly one curve
    if t < 0.0 || t >= 1.0 {
      continue;
    }

    // Evaluate x at this t
    let p1x = curve.p1_x;
    let p2x = curve.p2_x;
    let p3x = curve.p3_x;

    let mt = 1.0 - t;
    let x = mt * mt * p1x + 2.0 * mt * t * p2x + t * t * p3x;

    // Check if intersection is to the right of the point
    if x > px {
      // Check direction of curve at intersection (for winding rule)
      // Derivative: dy/dt = 2(1-t)(p2y-p1y) + 2t(p3y-p2y)
      let dy = 2.0 * mt * (p2y - p1y) + 2.0 * t * (p3y - p2y);

      // Use a small threshold to avoid issues with nearly horizontal tangents
      if dy > 0.001 {
        crossings += 1;
      } else if dy < -0.001 {
        crossings -= 1;
      }
      // Near-zero dy means curve is nearly tangent to ray - skip to avoid artifacts
    }
  }

  return crossings;
}

// Count winding number for a glyph at the given position
// Uses horizontal band acceleration when bands are available (O(sqrt(n)) vs O(n))
fn compute_winding_number(
  glyph: GlyphData,
  pos: vec2<f32>,
) -> i32 {
  var winding = 0;

  // Use band acceleration if bands are available
  if glyph.h_band_count > 0u {
    let bbox_height = glyph.bbox_max_y - glyph.bbox_min_y;
    if bbox_height <= 0.0 {
      return 0;
    }
    let band_height = bbox_height / f32(glyph.h_band_count);
    let band_f = (pos.y - glyph.bbox_min_y) / band_height;
    let band_idx = clamp(u32(floor(band_f)), 0u, glyph.h_band_count - 1u);
    let band = bands[glyph.h_band_offset + band_idx];

    // Iterate only curves in this band using forward indices
    // Forward indices are stored first, then reverse indices (each band.curve_count entries)
    for (var i = 0u; i < band.curve_count; i++) {
      let curve_local_idx = band_indices[band.data_offset + i];
      let curve = curves[glyph.curve_offset + curve_local_idx];
      winding += test_curve_intersection_horizontal(curve, pos.x, pos.y);
    }
  } else {
    // Fallback: test all curves (no bands available)
    for (var i = 0u; i < glyph.curve_count; i++) {
      let curve = curves[glyph.curve_offset + i];
      winding += test_curve_intersection_horizontal(curve, pos.x, pos.y);
    }
  }

  return winding;
}

// Compute minimum distance from pixel to glyph boundary using ray intersections.
// Uses band acceleration to only test curves in the relevant band.
// Returns the closest distance in pixel units.
fn compute_min_curve_distance(
  glyph: GlyphData,
  pos: vec2<f32>,
  ems_per_pixel: vec2<f32>,
) -> f32 {
  var min_dist_px: f32 = 100000.0;

  // Use band acceleration if bands are available
  if glyph.h_band_count > 0u {
    let bbox_height = glyph.bbox_max_y - glyph.bbox_min_y;
    if bbox_height <= 0.0 {
      return min_dist_px;
    }
    let band_height = bbox_height / f32(glyph.h_band_count);
    let band_f = (pos.y - glyph.bbox_min_y) / band_height;
    let band_idx = clamp(u32(floor(band_f)), 0u, glyph.h_band_count - 1u);
    let band = bands[glyph.h_band_offset + band_idx];

    for (var i = 0u; i < band.curve_count; i++) {
      let curve_local_idx = band_indices[band.data_offset + i];
      min_dist_px = min(min_dist_px, curve_distance_rays(glyph, curve_local_idx, pos, ems_per_pixel));
    }
  } else {
    for (var i = 0u; i < glyph.curve_count; i++) {
      min_dist_px = min(min_dist_px, curve_distance_rays(glyph, i, pos, ems_per_pixel));
    }
  }

  return min_dist_px;
}

// Distance from a single curve to a point using horizontal + vertical ray tests
fn curve_distance_rays(
  glyph: GlyphData,
  curve_idx: u32,
  pos: vec2<f32>,
  ems_per_pixel: vec2<f32>,
) -> f32 {
  let curve = curves[glyph.curve_offset + curve_idx];
  var min_dist_px: f32 = 100000.0;

  let p1x = curve.p1_x;
  let p1y = curve.p1_y;
  let p2x = curve.p2_x;
  let p2y = curve.p2_y;
  let p3x = curve.p3_x;
  let p3y = curve.p3_y;

  // --- Horizontal ray: solve y(t) = pos.y, measure x-distance ---
  let min_y = min(min(p1y, p2y), p3y);
  let max_y = max(max(p1y, p2y), p3y);
  if pos.y >= min_y && pos.y <= max_y {
    let ay = p1y - 2.0 * p2y + p3y;
    let by = 2.0 * (p2y - p1y);
    let cy = p1y - pos.y;

    var roots: array<f32, 2>;
    let num_roots = solve_quadratic(ay, by, cy, &roots);

    for (var j = 0u; j < num_roots; j++) {
      let t = roots[j];
      if t < 0.0 || t >= 1.0 { continue; }
      let mt = 1.0 - t;
      let x = mt * mt * p1x + 2.0 * mt * t * p2x + t * t * p3x;
      let dx_px = abs(x - pos.x) / max(ems_per_pixel.x, 0.0001);
      if dx_px < min_dist_px {
        min_dist_px = dx_px;
      }
    }
  }

  // --- Vertical ray: solve x(t) = pos.x, measure y-distance ---
  let min_x = min(min(p1x, p2x), p3x);
  let max_x = max(max(p1x, p2x), p3x);
  if pos.x >= min_x && pos.x <= max_x {
    let ax = p1x - 2.0 * p2x + p3x;
    let bx = 2.0 * (p2x - p1x);
    let cx = p1x - pos.x;

    var roots: array<f32, 2>;
    let num_roots = solve_quadratic(ax, bx, cx, &roots);

    for (var j = 0u; j < num_roots; j++) {
      let t = roots[j];
      if t < 0.0 || t >= 1.0 { continue; }
      let mt = 1.0 - t;
      let y = mt * mt * p1y + 2.0 * mt * t * p2y + t * t * p3y;
      let dy_px = abs(y - pos.y) / max(ems_per_pixel.y, 0.0001);
      if dy_px < min_dist_px {
        min_dist_px = dy_px;
      }
    }
  }

  return min_dist_px;
}

// Compute coverage using winding number + geometric distance with screen-space AA
// Uses fwidth() for perspective-correct antialiasing (Lengyel 2017/2026 reference shader).
// fwidth(em_pos) returns how many em-units one screen pixel spans, automatically
// adapting the AA band width under any projection including perspective.
fn compute_coverage_loopblinn(
  glyph: GlyphData,
  pos: vec2<f32>,
  dpos_dx: vec2<f32>,
  dpos_dy: vec2<f32>,
) -> f32 {
  // Use winding number for robust inside/outside determination
  let winding = compute_winding_number(glyph, pos);
  let is_inside = winding != 0;

  // fwidth: L1 pixel footprint in em-space, per axis
  let ems_per_pixel = abs(dpos_dx) + abs(dpos_dy);

  // Get minimum distance to curve boundary (already in pixel units,
  // using both horizontal and vertical ray intersections)
  let pixel_dist = compute_min_curve_distance(glyph, pos, ems_per_pixel);

  // Signed distance: negative inside, positive outside
  let signed_dist = select(pixel_dist, -pixel_dist, is_inside);

  // Perspective-correct AA: transition over exactly 1 screen pixel
  let coverage = clamp(0.5 - signed_dist, 0.0, 1.0);

  return coverage;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
  // Clip to parent frame bounds
  let wp = input.world_pos;
  let cr = input.clip_rect;
  if wp.x < cr.x || wp.x > cr.z || wp.y < cr.y || wp.y > cr.w {
    discard;
  }

  let instance = glyph_instances[input.glyph_index];
  let glyph = glyph_data[instance.glyph_id];

  // Convert UV back to glyph coordinate space
  let bbox_min = vec2<f32>(glyph.bbox_min_x, glyph.bbox_min_y);
  let bbox_max = vec2<f32>(glyph.bbox_max_x, glyph.bbox_max_y);
  let pos = mix(bbox_min, bbox_max, input.uv);

  // Use screen-space derivatives to get the rate of change of glyph coords per pixel
  // This is the key to zoom-independent crisp rendering (Figma-like quality)
  let dpos_dx = dpdx(pos);
  let dpos_dy = dpdy(pos);

  // Compute coverage using Loop-Blinn implicit curves with screen-space derivatives
  // This gives pixel-perfect antialiasing at any zoom level
  let coverage = compute_coverage_loopblinn(glyph, pos, dpos_dx, dpos_dy);

  if coverage < 0.001 {
    discard;
  }

  // Use per-instance color
  var color = input.instance_color;
  color.a *= coverage;

  return color;
}
`;

/**
 * Pixel grid shader - renders subtle grid lines like Figma when zoomed in
 */
export const GRID_SHADER_CODE = /* wgsl */ `
struct GridUniforms {
  // Canvas dimensions
  canvas_width: f32,
  canvas_height: f32,
  // View transform (zoom + pan)
  zoom: f32,
  pan_x: f32,
  pan_y: f32,
  // Padding for vec4 alignment (vec4 must be 16-byte aligned)
  _pad0: f32,
  _pad1: f32,
  _pad2: f32,
  // Grid appearance
  grid_color: vec4<f32>,
  bg_color: vec4<f32>,
  // Zoom threshold for grid visibility (e.g., 4.0 = 400%)
  zoom_threshold: f32,
}

@group(0) @binding(0) var<uniform> grid_uniforms: GridUniforms;

struct VertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) screen_pos: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
  // Fullscreen triangle (covers entire screen with 3 vertices)
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
  );

  var output: VertexOutput;
  output.position = vec4<f32>(positions[vertex_index], 0.0, 1.0);
  // Convert to screen coordinates (0 to canvas size)
  output.screen_pos = vec2<f32>(
    (positions[vertex_index].x * 0.5 + 0.5) * grid_uniforms.canvas_width,
    (0.5 - positions[vertex_index].y * 0.5) * grid_uniforms.canvas_height
  );
  return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
  // Only show grid when zoomed in past threshold
  if grid_uniforms.zoom < grid_uniforms.zoom_threshold {
    discard;
  }

  // Convert screen position to world position (before zoom/pan)
  let world_pos = (input.screen_pos - vec2<f32>(grid_uniforms.pan_x, grid_uniforms.pan_y)) / grid_uniforms.zoom;

  // Grid spacing in world units - appears to grow as you zoom
  // This mimics Figma's behavior where the grid is fixed in world space
  let grid_spacing = 3.0; // 5 world units per grid cell

  // Calculate distance to nearest grid line in world space
  let grid_pos = world_pos / grid_spacing;
  let grid_frac = fract(grid_pos);

  // Distance to nearest grid line (0 at line, 0.5 at center of cell)
  let dist_to_line_x = min(grid_frac.x, 1.0 - grid_frac.x);
  let dist_to_line_y = min(grid_frac.y, 1.0 - grid_frac.y);

  // Convert distance to screen pixels for consistent line width
  let dist_to_line_screen_x = dist_to_line_x * grid_spacing * grid_uniforms.zoom;
  let dist_to_line_screen_y = dist_to_line_y * grid_spacing * grid_uniforms.zoom;

  // Line width: 0.5 means half-pixel on each side of center = 1px total line width
  // Scale inversely with zoom so lines stay visually consistent relative to grid cells
  let base_width = 0.5; // True 1px line at threshold zoom
  let line_width = base_width;

  // Check if we're on a grid line (within line_width pixels)
  let on_line_x = dist_to_line_screen_x < line_width;
  let on_line_y = dist_to_line_screen_y < line_width;
  let on_line = on_line_x || on_line_y;

  if !on_line {
    discard;
  }

  // Fade in grid as zoom increases past threshold
  let fade_range = 3.0; // Fade in over 3x zoom range (500% to 800%)
  let fade = clamp((grid_uniforms.zoom - grid_uniforms.zoom_threshold) / fade_range, 0.0, 1.0);

  let final_alpha = grid_uniforms.grid_color.a * fade;

  return vec4<f32>(grid_uniforms.grid_color.rgb, final_alpha);
}
`;

/**
 * Variable Font Shader - optimized for variable fonts
 *
 * This shader is identical to SLUG_SHADER_CODE but includes only the
 * bindings necessary for variable fonts (no bands). This allows for
 * a simpler bind group layout when rendering variable fonts.
 *
 * Key difference: Uses a 4-binding layout instead of 6-binding layout.
 * Uses the same proven winding calculation as the standard shader.
 */
export const VARIABLE_FONT_SHADER_CODE = /* wgsl */ `
struct Uniforms {
  view_transform: mat4x4<f32>,
  canvas_width: f32,
  canvas_height: f32,
  font_size: f32,
  units_per_em: f32,
  color: vec4<f32>,
  bg_color: vec4<f32>,
  node_scale_x: f32,
  node_scale_y: f32,
  node_center_x: f32,
  node_center_y: f32,
  node_rotation: f32,
  _pad1: f32,
  _pad2: f32,
  _pad3: f32,
}

struct GlyphInstance {
  glyph_id: u32,
  x: f32,
  y: f32,
  _pad: f32,
  color: vec4<f32>,
}

struct GlyphData {
  curve_offset: u32,
  curve_count: u32,
  h_band_offset: u32,
  v_band_offset: u32,
  h_band_count: u32,
  v_band_count: u32,
  bbox_min_x: f32,
  bbox_min_y: f32,
  bbox_max_x: f32,
  bbox_max_y: f32,
  advance_width: f32,
  left_side_bearing: f32,
}

struct QuadraticCurve {
  p1_x: f32,
  p1_y: f32,
  p2_x: f32,
  p2_y: f32,
  p3_x: f32,
  p3_y: f32,
}

struct VertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) @interpolate(flat) glyph_index: u32,
  @location(2) @interpolate(flat) instance_color: vec4<f32>,
}

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> glyph_instances: array<GlyphInstance>;
@group(0) @binding(2) var<storage, read> glyph_data: array<GlyphData>;
@group(0) @binding(3) var<storage, read> curves: array<QuadraticCurve>;

@vertex
fn vs_main(
  @builtin(vertex_index) vertex_index: u32,
  @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
  let instance = glyph_instances[instance_index];
  let glyph = glyph_data[instance.glyph_id];
  let scale = uniforms.font_size / uniforms.units_per_em;

  let bbox_min = vec2<f32>(glyph.bbox_min_x, glyph.bbox_min_y);
  let bbox_max = vec2<f32>(glyph.bbox_max_x, glyph.bbox_max_y);

  var local_pos: vec2<f32>;
  var uv: vec2<f32>;

  let quad_index = vertex_index % 6u;
  switch quad_index {
    case 0u: { local_pos = vec2<f32>(bbox_min.x, -bbox_max.y); uv = vec2<f32>(0.0, 1.0); }
    case 1u: { local_pos = vec2<f32>(bbox_max.x, -bbox_max.y); uv = vec2<f32>(1.0, 1.0); }
    case 2u: { local_pos = vec2<f32>(bbox_min.x, -bbox_min.y); uv = vec2<f32>(0.0, 0.0); }
    case 3u: { local_pos = vec2<f32>(bbox_min.x, -bbox_min.y); uv = vec2<f32>(0.0, 0.0); }
    case 4u: { local_pos = vec2<f32>(bbox_max.x, -bbox_max.y); uv = vec2<f32>(1.0, 1.0); }
    case 5u: { local_pos = vec2<f32>(bbox_max.x, -bbox_min.y); uv = vec2<f32>(1.0, 0.0); }
    default: { local_pos = vec2<f32>(0.0, 0.0); uv = vec2<f32>(0.0, 0.0); }
  }

  let world_pos = vec2<f32>(instance.x, instance.y) + local_pos * scale;

  let flipped_pos = vec2<f32>(
    world_pos.x * uniforms.node_scale_x + uniforms.node_center_x * (1.0 - uniforms.node_scale_x),
    world_pos.y * uniforms.node_scale_y + uniforms.node_center_y * (1.0 - uniforms.node_scale_y)
  );

  let center = vec2<f32>(uniforms.node_center_x, uniforms.node_center_y);
  let cos_r = cos(uniforms.node_rotation);
  let sin_r = sin(uniforms.node_rotation);
  let relative = flipped_pos - center;
  let rotated_pos = vec2<f32>(
    relative.x * cos_r - relative.y * sin_r + center.x,
    relative.x * sin_r + relative.y * cos_r + center.y
  );

  let transformed = uniforms.view_transform * vec4<f32>(rotated_pos, 0.0, 1.0);

  let clip_pos = vec4<f32>(
    (transformed.x / uniforms.canvas_width) * 2.0 - 1.0,
    1.0 - (transformed.y / uniforms.canvas_height) * 2.0,
    0.0,
    1.0
  );

  var output: VertexOutput;
  output.position = clip_pos;
  output.uv = uv;
  output.glyph_index = instance_index;
  output.instance_color = instance.color;
  return output;
}

// Solve quadratic equation ax² + bx + c = 0
fn solve_quadratic(a: f32, b: f32, c: f32, out_roots: ptr<function, array<f32, 2>>) -> u32 {
  let epsilon = 0.0001;

  if abs(a) < epsilon {
    if abs(b) < epsilon {
      return 0u;
    }
    (*out_roots)[0] = -c / b;
    return 1u;
  }

  let discriminant = b * b - 4.0 * a * c;

  if discriminant < 0.0 {
    return 0u;
  }

  if discriminant < epsilon {
    (*out_roots)[0] = -b / (2.0 * a);
    return 1u;
  }

  let sqrt_d = sqrt(discriminant);
  (*out_roots)[0] = (-b - sqrt_d) / (2.0 * a);
  (*out_roots)[1] = (-b + sqrt_d) / (2.0 * a);
  return 2u;
}

// Test if a horizontal ray from (px, py) going in +X direction intersects the curve
// Returns winding contribution: +1 for upward crossing, -1 for downward
fn test_curve_intersection_horizontal(
  curve: QuadraticCurve,
  px: f32,
  py: f32,
) -> i32 {
  let p1y = curve.p1_y;
  let p2y = curve.p2_y;
  let p3y = curve.p3_y;

  // Early exit: if ray is completely above or below curve bbox, no intersection
  let min_y = min(min(p1y, p2y), p3y);
  let max_y = max(max(p1y, p2y), p3y);
  if py < min_y || py > max_y {
    return 0;
  }

  // Coefficients for y(t) = at² + bt + c
  let a = p1y - 2.0 * p2y + p3y;
  let b = 2.0 * (p2y - p1y);
  let c = p1y - py;

  var roots: array<f32, 2>;
  let num_roots = solve_quadratic(a, b, c, &roots);

  var crossings = 0;

  for (var i = 0u; i < num_roots; i++) {
    let t = roots[i];

    // Use half-open interval [0, 1) to avoid double-counting shared vertices
    if t < 0.0 || t >= 1.0 {
      continue;
    }

    // Evaluate x at this t
    let p1x = curve.p1_x;
    let p2x = curve.p2_x;
    let p3x = curve.p3_x;

    let mt = 1.0 - t;
    let x = mt * mt * p1x + 2.0 * mt * t * p2x + t * t * p3x;

    // Check if intersection is to the right of the point
    if x > px {
      // Check direction of curve at intersection (for winding rule)
      let dy = 2.0 * mt * (p2y - p1y) + 2.0 * t * (p3y - p2y);

      if dy > 0.001 {
        crossings += 1;
      } else if dy < -0.001 {
        crossings -= 1;
      }
    }
  }

  return crossings;
}

fn compute_winding_number(glyph: GlyphData, pos: vec2<f32>) -> i32 {
  var winding = 0;
  for (var i = 0u; i < glyph.curve_count; i++) {
    let curve = curves[glyph.curve_offset + i];
    winding += test_curve_intersection_horizontal(curve, pos.x, pos.y);
  }
  return winding;
}

// Dual-ray intersection distance (same as main shader)
fn compute_min_curve_distance(glyph: GlyphData, pos: vec2<f32>, ems_per_pixel: vec2<f32>) -> f32 {
  var min_dist_px: f32 = 100000.0;
  for (var i = 0u; i < glyph.curve_count; i++) {
    let curve = curves[glyph.curve_offset + i];
    let p1x = curve.p1_x; let p1y = curve.p1_y;
    let p2x = curve.p2_x; let p2y = curve.p2_y;
    let p3x = curve.p3_x; let p3y = curve.p3_y;

    // Horizontal ray: solve y(t) = pos.y
    let min_y = min(min(p1y, p2y), p3y);
    let max_y = max(max(p1y, p2y), p3y);
    if pos.y >= min_y && pos.y <= max_y {
      let ay = p1y - 2.0 * p2y + p3y;
      let by = 2.0 * (p2y - p1y);
      let cy = p1y - pos.y;
      var roots: array<f32, 2>;
      let num_roots = solve_quadratic(ay, by, cy, &roots);
      for (var j = 0u; j < num_roots; j++) {
        let t = roots[j];
        if t < 0.0 || t >= 1.0 { continue; }
        let mt = 1.0 - t;
        let x = mt * mt * p1x + 2.0 * mt * t * p2x + t * t * p3x;
        let dx_px = abs(x - pos.x) / max(ems_per_pixel.x, 0.0001);
        if dx_px < min_dist_px { min_dist_px = dx_px; }
      }
    }

    // Vertical ray: solve x(t) = pos.x
    let min_x = min(min(p1x, p2x), p3x);
    let max_x = max(max(p1x, p2x), p3x);
    if pos.x >= min_x && pos.x <= max_x {
      let ax = p1x - 2.0 * p2x + p3x;
      let bx = 2.0 * (p2x - p1x);
      let cx = p1x - pos.x;
      var roots: array<f32, 2>;
      let num_roots = solve_quadratic(ax, bx, cx, &roots);
      for (var j = 0u; j < num_roots; j++) {
        let t = roots[j];
        if t < 0.0 || t >= 1.0 { continue; }
        let mt = 1.0 - t;
        let y = mt * mt * p1y + 2.0 * mt * t * p2y + t * t * p3y;
        let dy_px = abs(y - pos.y) / max(ems_per_pixel.y, 0.0001);
        if dy_px < min_dist_px { min_dist_px = dy_px; }
      }
    }
  }
  return min_dist_px;
}

fn compute_coverage_loopblinn(
  glyph: GlyphData,
  pos: vec2<f32>,
  dpos_dx: vec2<f32>,
  dpos_dy: vec2<f32>,
) -> f32 {
  let winding = compute_winding_number(glyph, pos);
  let is_inside = winding != 0;
  let ems_per_pixel = abs(dpos_dx) + abs(dpos_dy);
  let pixel_dist = compute_min_curve_distance(glyph, pos, ems_per_pixel);
  let signed_dist = select(pixel_dist, -pixel_dist, is_inside);
  let coverage = clamp(0.5 - signed_dist, 0.0, 1.0);
  return coverage;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
  let instance = glyph_instances[input.glyph_index];
  let glyph = glyph_data[instance.glyph_id];

  let bbox_min = vec2<f32>(glyph.bbox_min_x, glyph.bbox_min_y);
  let bbox_max = vec2<f32>(glyph.bbox_max_x, glyph.bbox_max_y);
  let pos = mix(bbox_min, bbox_max, input.uv);

  let dpos_dx = dpdx(pos);
  let dpos_dy = dpdy(pos);

  let coverage = compute_coverage_loopblinn(glyph, pos, dpos_dx, dpos_dy);

  if coverage < 0.001 {
    discard;
  }

  // Use per-instance color
  var color = input.instance_color;
  color.a *= coverage;
  return color;
}
`;

/**
 * Compute shader for GPU-side variable font interpolation
 *
 * Interpolates curve control points based on variation deltas and axis values.
 * This eliminates the WASM round-trip when changing axis values, enabling
 * real-time axis changes entirely on the GPU.
 */
export const VARIATION_COMPUTE_SHADER_CODE = /* wgsl */ `
// Uniforms for variation interpolation
struct VariationUniforms {
  // Number of variation axes
  axis_count: u32,
  // Number of variation regions
  region_count: u32,
  // Number of glyphs
  glyph_count: u32,
  // Total number of curves
  total_curves: u32,
  // Normalized axis coordinates (max 8 axes)
  axis_coords: array<f32, 8>,
}

// Region peak coordinates (flattened: region_count * axis_count)
struct RegionPeaks {
  peaks: array<f32>,
}

// Glyph metadata for looking up curve and delta data
struct GlyphInfo {
  curve_offset: u32,   // Offset into base curves
  curve_count: u32,    // Number of curves for this glyph
  delta_offset: u32,   // Offset into delta data
  point_count: u32,    // Number of control points
}

// Base curve (read-only)
struct BaseCurve {
  p1_x: f32,
  p1_y: f32,
  p2_x: f32,
  p2_y: f32,
  p3_x: f32,
  p3_y: f32,
}

// Interpolated curve (write)
struct InterpolatedCurve {
  p1_x: f32,
  p1_y: f32,
  p2_x: f32,
  p2_y: f32,
  p3_x: f32,
  p3_y: f32,
}

@group(0) @binding(0) var<uniform> uniforms: VariationUniforms;
@group(0) @binding(1) var<storage, read> region_peaks: array<f32>;
@group(0) @binding(2) var<storage, read> glyph_info: array<GlyphInfo>;
@group(0) @binding(3) var<storage, read> base_curves: array<BaseCurve>;
@group(0) @binding(4) var<storage, read> deltas: array<i32>;  // Packed dx, dy as i16 pairs in i32
@group(0) @binding(5) var<storage, read_write> output_curves: array<InterpolatedCurve>;

// Calculate scalar for a single region
fn calculate_region_scalar(region_idx: u32) -> f32 {
  var scalar = 1.0;

  for (var axis_idx = 0u; axis_idx < uniforms.axis_count; axis_idx++) {
    let peak_idx = region_idx * uniforms.axis_count + axis_idx;
    let peak = region_peaks[peak_idx];

    // If peak is 0, this axis doesn't affect this region
    if peak == 0.0 {
      continue;
    }

    let coord = uniforms.axis_coords[axis_idx];

    // Simple linear interpolation toward peak
    // At coord=0, contribution is 0; at coord=peak, contribution is 1
    var axis_scalar: f32;
    if peak > 0.0 {
      // Positive peak: only contributes when coord > 0
      if coord <= 0.0 {
        axis_scalar = 0.0;
      } else {
        axis_scalar = min(coord / peak, 1.0);
      }
    } else {
      // Negative peak: only contributes when coord < 0
      if coord >= 0.0 {
        axis_scalar = 0.0;
      } else {
        axis_scalar = min(coord / peak, 1.0);
      }
    }

    scalar *= axis_scalar;

    // Early exit if scalar becomes 0
    if scalar == 0.0 {
      break;
    }
  }

  return scalar;
}

// Unpack i16 from packed i32 (little-endian)
fn unpack_i16_low(packed: i32) -> i32 {
  // Extract low 16 bits and sign-extend
  let val = packed & 0xFFFF;
  if (val & 0x8000) != 0 {
    return val | 0xFFFF0000;
  }
  return val;
}

fn unpack_i16_high(packed: i32) -> i32 {
  // Extract high 16 bits (already sign-extended by arithmetic shift)
  return packed >> 16;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
  let curve_idx = global_id.x;

  if curve_idx >= uniforms.total_curves {
    return;
  }

  // Find which glyph this curve belongs to
  var glyph_idx = 0u;
  var curve_in_glyph = curve_idx;

  for (var i = 0u; i < uniforms.glyph_count; i++) {
    let info = glyph_info[i];
    if curve_idx >= info.curve_offset && curve_idx < info.curve_offset + info.curve_count {
      glyph_idx = i;
      curve_in_glyph = curve_idx - info.curve_offset;
      break;
    }
  }

  let info = glyph_info[glyph_idx];

  // If no deltas for this glyph, just copy base curve
  if info.point_count == 0 {
    output_curves[curve_idx] = InterpolatedCurve(
      base_curves[curve_idx].p1_x,
      base_curves[curve_idx].p1_y,
      base_curves[curve_idx].p2_x,
      base_curves[curve_idx].p2_y,
      base_curves[curve_idx].p3_x,
      base_curves[curve_idx].p3_y
    );
    return;
  }

  // Each curve has 3 control points (p1, p2, p3)
  // Point indices for this curve
  let point_base = curve_in_glyph * 3u;

  // Load base curve
  let base = base_curves[curve_idx];
  var p1 = vec2<f32>(base.p1_x, base.p1_y);
  var p2 = vec2<f32>(base.p2_x, base.p2_y);
  var p3 = vec2<f32>(base.p3_x, base.p3_y);

  // Apply deltas from each region
  for (var region_idx = 0u; region_idx < uniforms.region_count; region_idx++) {
    let scalar = calculate_region_scalar(region_idx);

    if scalar == 0.0 {
      continue;
    }

    // Delta data is organized as: [point][region] with dx, dy packed as i16 pairs
    // Each point has (dx, dy) for each region
    let deltas_per_point = uniforms.region_count;

    // For each control point in this curve
    for (var pt = 0u; pt < 3u; pt++) {
      let point_idx = point_base + pt;

      // Check bounds
      if point_idx >= info.point_count {
        continue;
      }

      // Delta offset: delta_offset + (point_idx * region_count + region_idx) * 2
      // Each delta entry is 2 i16 values (dx, dy) packed into one i32
      let delta_idx = info.delta_offset + (point_idx * deltas_per_point + region_idx);
      let packed = deltas[delta_idx];
      let dx = f32(unpack_i16_low(packed));
      let dy = f32(unpack_i16_high(packed));

      // Apply scaled delta
      switch pt {
        case 0u: { p1 += vec2<f32>(dx, dy) * scalar; }
        case 1u: { p2 += vec2<f32>(dx, dy) * scalar; }
        case 2u: { p3 += vec2<f32>(dx, dy) * scalar; }
        default: {}
      }
    }
  }

  // Write interpolated curve
  output_curves[curve_idx] = InterpolatedCurve(p1.x, p1.y, p2.x, p2.y, p3.x, p3.y);
}
`;

/**
 * Simple shader for debugging - just renders solid quads
 */
export const DEBUG_SHADER_CODE = /* wgsl */ `
struct Uniforms {
  view_transform: mat4x4<f32>,
  canvas_width: f32,
  canvas_height: f32,
  font_size: f32,
  units_per_em: f32,
  color: vec4<f32>,
  bg_color: vec4<f32>,
}

struct GlyphInstance {
  glyph_id: u32,
  x: f32,
  y: f32,
  _pad: f32,
}

struct GlyphData {
  curve_offset: u32,
  curve_count: u32,
  h_band_offset: u32,
  v_band_offset: u32,
  h_band_count: u32,
  v_band_count: u32,
  bbox_min_x: f32,
  bbox_min_y: f32,
  bbox_max_x: f32,
  bbox_max_y: f32,
  advance_width: f32,
  left_side_bearing: f32,
}

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> glyph_instances: array<GlyphInstance>;
@group(0) @binding(2) var<storage, read> glyph_data: array<GlyphData>;

struct VertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(
  @builtin(vertex_index) vertex_index: u32,
  @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
  let instance = glyph_instances[instance_index];
  let glyph = glyph_data[instance.glyph_id];

  let scale = uniforms.font_size / uniforms.units_per_em;

  let bbox_min = vec2<f32>(glyph.bbox_min_x, glyph.bbox_min_y);
  let bbox_max = vec2<f32>(glyph.bbox_max_x, glyph.bbox_max_y);

  var local_pos: vec2<f32>;
  var uv: vec2<f32>;

  let quad_index = vertex_index % 6u;
  switch quad_index {
    case 0u: { local_pos = bbox_min; uv = vec2<f32>(0.0, 0.0); }
    case 1u: { local_pos = vec2<f32>(bbox_max.x, bbox_min.y); uv = vec2<f32>(1.0, 0.0); }
    case 2u: { local_pos = vec2<f32>(bbox_min.x, bbox_max.y); uv = vec2<f32>(0.0, 1.0); }
    case 3u: { local_pos = vec2<f32>(bbox_min.x, bbox_max.y); uv = vec2<f32>(0.0, 1.0); }
    case 4u: { local_pos = vec2<f32>(bbox_max.x, bbox_min.y); uv = vec2<f32>(1.0, 0.0); }
    case 5u: { local_pos = bbox_max; uv = vec2<f32>(1.0, 1.0); }
    default: { local_pos = vec2<f32>(0.0, 0.0); uv = vec2<f32>(0.0, 0.0); }
  }

  let world_pos = vec2<f32>(instance.x, instance.y) + local_pos * scale;
  let transformed = uniforms.view_transform * vec4<f32>(world_pos, 0.0, 1.0);

  let clip_pos = vec4<f32>(
    (transformed.x / uniforms.canvas_width) * 2.0 - 1.0,
    1.0 - (transformed.y / uniforms.canvas_height) * 2.0,
    0.0,
    1.0
  );

  var output: VertexOutput;
  output.position = clip_pos;
  output.uv = uv;
  return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
  // Debug: show UV as color
  return vec4<f32>(input.uv, 0.5, 1.0);
}
`;
