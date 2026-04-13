//! Variable Font Variation Data Extraction
//!
//! Extracts gvar (glyph variation) delta data from variable fonts for GPU-side interpolation.
//! This allows axis changes to happen entirely on the GPU without CPU round-trips.

use crate::types::Vec2;
use std::collections::HashMap;

/// A variation axis definition from fvar table
#[derive(Debug, Clone)]
pub struct VariationAxis {
    /// 4-character tag (e.g., "wght", "wdth")
    pub tag: [u8; 4],
    /// Minimum axis value
    pub min_value: f32,
    /// Default axis value
    pub default_value: f32,
    /// Maximum axis value
    pub max_value: f32,
    /// Axis name ID (for display)
    pub name_id: u16,
}

impl VariationAxis {
    pub fn tag_string(&self) -> String {
        String::from_utf8_lossy(&self.tag).to_string()
    }

    /// Normalize a user value to the -1.0 to 1.0 range
    pub fn normalize(&self, value: f32) -> f32 {
        if value < self.default_value {
            if self.default_value == self.min_value {
                0.0
            } else {
                (value - self.default_value) / (self.default_value - self.min_value)
            }
        } else if value > self.default_value {
            if self.default_value == self.max_value {
                0.0
            } else {
                (value - self.default_value) / (self.max_value - self.default_value)
            }
        } else {
            0.0
        }
    }
}

/// A region in variation space defined by peak coordinates
/// (simplified - full regions have start/peak/end for each axis)
#[derive(Debug, Clone)]
pub struct VariationRegion {
    /// Peak coordinate for each axis (normalized -1.0 to 1.0)
    /// Index matches axis index in fvar
    pub peak_coords: Vec<f32>,
    /// Start coordinates (for intermediate regions)
    pub start_coords: Vec<f32>,
    /// End coordinates (for intermediate regions)
    pub end_coords: Vec<f32>,
}

impl VariationRegion {
    /// Calculate the scalar multiplier for this region given normalized coordinates
    pub fn calculate_scalar(&self, coords: &[f32]) -> f32 {
        let mut scalar = 1.0f32;

        for (i, &coord) in coords.iter().enumerate() {
            let peak = self.peak_coords.get(i).copied().unwrap_or(0.0);
            let start = self.start_coords.get(i).copied().unwrap_or(peak.min(0.0).max(-1.0));
            let end = self.end_coords.get(i).copied().unwrap_or(peak.max(0.0).min(1.0));

            // If peak is 0, this axis doesn't contribute
            if peak == 0.0 {
                continue;
            }

            // Calculate per-axis scalar
            let axis_scalar = if coord < start || coord > end {
                0.0
            } else if coord == peak {
                1.0
            } else if coord < peak {
                (coord - start) / (peak - start)
            } else {
                (end - coord) / (end - peak)
            };

            scalar *= axis_scalar;

            // Early out if scalar becomes 0
            if scalar == 0.0 {
                break;
            }
        }

        scalar
    }
}

/// Delta values for a single point across all regions
#[derive(Debug, Clone, Default)]
pub struct PointDeltas {
    /// Delta X values per region (index matches region index)
    pub dx: Vec<i16>,
    /// Delta Y values per region
    pub dy: Vec<i16>,
}

/// Variation data for a single glyph
#[derive(Debug, Clone)]
pub struct GlyphVariationData {
    /// Glyph ID
    pub glyph_id: u16,
    /// Number of points in the glyph (including phantom points)
    pub point_count: usize,
    /// Regions that affect this glyph (indices into global region array)
    pub region_indices: Vec<u16>,
    /// Delta data per point per region
    /// Outer index: point index, Inner: per-region deltas
    pub point_deltas: Vec<PointDeltas>,
}

/// Complete variation data extracted from a font
#[derive(Debug, Clone)]
pub struct FontVariationData {
    /// Variation axes from fvar
    pub axes: Vec<VariationAxis>,
    /// All variation regions (shared tuples + per-glyph)
    pub regions: Vec<VariationRegion>,
    /// Per-glyph variation data
    pub glyph_data: HashMap<u16, GlyphVariationData>,
}

impl FontVariationData {
    /// Create empty variation data (for non-variable fonts)
    pub fn empty() -> Self {
        Self {
            axes: Vec::new(),
            regions: Vec::new(),
            glyph_data: HashMap::new(),
        }
    }

    /// Check if this font has variation data
    pub fn is_variable(&self) -> bool {
        !self.axes.is_empty()
    }

    /// Get normalized coordinates for a set of axis values
    pub fn normalize_coords(&self, values: &HashMap<String, f32>) -> Vec<f32> {
        self.axes.iter().map(|axis| {
            let tag = axis.tag_string();
            let value = values.get(&tag).copied().unwrap_or(axis.default_value);
            axis.normalize(value)
        }).collect()
    }

    /// Calculate interpolated point position
    pub fn interpolate_point(
        &self,
        base_point: Vec2,
        glyph_id: u16,
        point_index: usize,
        normalized_coords: &[f32],
    ) -> Vec2 {
        let glyph_data = match self.glyph_data.get(&glyph_id) {
            Some(data) => data,
            None => return base_point,
        };

        let point_deltas = match glyph_data.point_deltas.get(point_index) {
            Some(deltas) => deltas,
            None => return base_point,
        };

        let mut dx_total = 0.0f32;
        let mut dy_total = 0.0f32;

        for (i, &region_idx) in glyph_data.region_indices.iter().enumerate() {
            let region = match self.regions.get(region_idx as usize) {
                Some(r) => r,
                None => continue,
            };

            let scalar = region.calculate_scalar(normalized_coords);
            if scalar == 0.0 {
                continue;
            }

            let dx = point_deltas.dx.get(i).copied().unwrap_or(0) as f32;
            let dy = point_deltas.dy.get(i).copied().unwrap_or(0) as f32;

            dx_total += scalar * dx;
            dy_total += scalar * dy;
        }

        Vec2 {
            x: base_point.x + dx_total,
            y: base_point.y + dy_total,
        }
    }
}

/// Extract variation data from a font using ttf-parser
pub fn extract_variation_data(face: &ttf_parser::Face) -> FontVariationData {
    let mut data = FontVariationData::empty();

    // Extract axes from fvar table
    if let Some(fvar) = face.tables().fvar {
        for axis in fvar.axes {
            data.axes.push(VariationAxis {
                tag: axis.tag.to_bytes(),
                min_value: axis.min_value,
                default_value: axis.def_value,
                max_value: axis.max_value,
                name_id: axis.name_id,
            });
        }
    }

    // If no axes, not a variable font
    if data.axes.is_empty() {
        return data;
    }

    // TODO: Parse gvar table for delta data
    // ttf-parser doesn't expose raw gvar data, so we need to parse it manually
    // For now, we'll use a simplified approach that extracts deltas by comparing
    // outlines at different axis values

    data
}

/// Extract deltas by comparing outlines at different axis positions
/// This is a fallback when raw gvar parsing isn't available
pub fn extract_deltas_by_comparison(
    font_data: &[u8],
    axes: &[VariationAxis],
    glyph_ids: &[u16],
) -> HashMap<u16, GlyphVariationData> {
    use crate::curves::OutlineExtractor;

    let mut result = HashMap::new();

    // For each axis, we'll sample at min, default, and max
    // and compute deltas from the default position

    let num_axes = axes.len();
    if num_axes == 0 {
        return result;
    }

    // Create regions: one for each axis extremum
    // Region at +1.0 for each axis (max value)
    // Region at -1.0 for each axis (min value)
    let mut regions = Vec::new();

    for axis_idx in 0..num_axes {
        // Region for max value of this axis
        let mut peak_max = vec![0.0f32; num_axes];
        peak_max[axis_idx] = 1.0;
        regions.push(VariationRegion {
            peak_coords: peak_max.clone(),
            start_coords: vec![0.0; num_axes],
            end_coords: peak_max,
        });

        // Region for min value of this axis
        let mut peak_min = vec![0.0f32; num_axes];
        peak_min[axis_idx] = -1.0;
        regions.push(VariationRegion {
            peak_coords: peak_min.clone(),
            start_coords: peak_min.clone(),
            end_coords: vec![0.0; num_axes],
        });
    }

    // Get base outlines (at default values)
    let base_face = ttf_parser::Face::parse(font_data, 0).ok();

    for &glyph_id in glyph_ids {
        let gid = ttf_parser::GlyphId(glyph_id);

        // Extract base outline
        let base_points = if let Some(ref face) = base_face {
            let mut extractor = OutlineExtractor::new();
            let _ = face.outline_glyph(gid, &mut extractor);
            extractor.into_points()
        } else {
            continue;
        };

        if base_points.is_empty() {
            continue;
        }

        let point_count = base_points.len();
        let mut point_deltas = vec![PointDeltas::default(); point_count];
        let region_indices: Vec<u16> = (0..regions.len() as u16).collect();

        // For each region (axis extremum), compute deltas
        for (region_idx, region) in regions.iter().enumerate() {
            // Find which axis this region affects
            let axis_idx = region_idx / 2;
            let is_max = region_idx % 2 == 0;

            if axis_idx >= axes.len() {
                continue;
            }

            // Create a face with this axis at its extremum
            let mut face = match ttf_parser::Face::parse(font_data, 0) {
                Ok(f) => f,
                Err(_) => continue,
            };

            // Set the variation value
            let axis = &axes[axis_idx];
            let tag = ttf_parser::Tag::from_bytes(&axis.tag);
            let value = if is_max { axis.max_value } else { axis.min_value };
            face.set_variation(tag, value);

            // Extract outline at this variation
            let mut extractor = OutlineExtractor::new();
            let _ = face.outline_glyph(gid, &mut extractor);
            let var_points = extractor.into_points();

            // Compute deltas
            for (point_idx, point_delta) in point_deltas.iter_mut().enumerate() {
                let base = base_points.get(point_idx).copied().unwrap_or(Vec2::ZERO);
                let var = var_points.get(point_idx).copied().unwrap_or(base);

                let dx = (var.x - base.x).round() as i16;
                let dy = (var.y - base.y).round() as i16;

                // Ensure we have enough delta entries
                while point_delta.dx.len() <= region_idx {
                    point_delta.dx.push(0);
                    point_delta.dy.push(0);
                }

                point_delta.dx[region_idx] = dx;
                point_delta.dy[region_idx] = dy;
            }
        }

        result.insert(glyph_id, GlyphVariationData {
            glyph_id,
            point_count,
            region_indices,
            point_deltas,
        });
    }

    result
}

/// Serializable variation data for GPU upload
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GpuVariationData {
    /// Number of axes
    pub axis_count: u32,
    /// Axis definitions (tag, min, default, max per axis)
    pub axes: Vec<GpuAxisDef>,
    /// Number of regions
    pub region_count: u32,
    /// Region peak coordinates (flattened: region_count * axis_count)
    pub region_peaks: Vec<f32>,
    /// Per-glyph delta data offset table
    pub glyph_delta_offsets: Vec<u32>,
    /// Packed delta data (per-glyph: point_count, then dx/dy pairs per region)
    pub delta_data: Vec<i16>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GpuAxisDef {
    pub tag: [u8; 4],
    pub min_value: f32,
    pub default_value: f32,
    pub max_value: f32,
}

impl GpuVariationData {
    /// Create from FontVariationData for GPU upload
    pub fn from_font_variation_data(
        data: &FontVariationData,
        glyph_count: usize,
    ) -> Self {
        let axis_count = data.axes.len() as u32;

        let axes: Vec<GpuAxisDef> = data.axes.iter().map(|a| GpuAxisDef {
            tag: a.tag,
            min_value: a.min_value,
            default_value: a.default_value,
            max_value: a.max_value,
        }).collect();

        let region_count = data.regions.len() as u32;

        // Flatten region peaks
        let mut region_peaks = Vec::new();
        for region in &data.regions {
            for &peak in &region.peak_coords {
                region_peaks.push(peak);
            }
            // Pad to axis_count if needed
            for _ in region.peak_coords.len()..(axis_count as usize) {
                region_peaks.push(0.0);
            }
        }

        // Pack delta data per glyph
        let mut glyph_delta_offsets = vec![0u32; glyph_count + 1];
        let mut delta_data = Vec::new();

        for glyph_id in 0..glyph_count as u16 {
            glyph_delta_offsets[glyph_id as usize] = delta_data.len() as u32;

            if let Some(glyph_data) = data.glyph_data.get(&glyph_id) {
                // Write point count
                delta_data.push(glyph_data.point_count as i16);
                // Write region count for this glyph
                delta_data.push(glyph_data.region_indices.len() as i16);

                // Write deltas: for each point, for each region, dx then dy
                for point_deltas in &glyph_data.point_deltas {
                    for i in 0..glyph_data.region_indices.len() {
                        let dx = point_deltas.dx.get(i).copied().unwrap_or(0);
                        let dy = point_deltas.dy.get(i).copied().unwrap_or(0);
                        delta_data.push(dx);
                        delta_data.push(dy);
                    }
                }
            }
        }
        glyph_delta_offsets[glyph_count] = delta_data.len() as u32;

        Self {
            axis_count,
            axes,
            region_count,
            region_peaks,
            glyph_delta_offsets,
            delta_data,
        }
    }
}
