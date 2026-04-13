//! Main font processor
//!
//! Orchestrates the conversion of TrueType/OpenType fonts to GPU-optimized format.

#[cfg(not(feature = "wasm"))]
use std::time::Instant;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use ttf_parser::{Face, GlyphId, Tag};
use std::collections::HashMap;

use crate::bands::compute_bands;
use crate::clipping::clip_bounding_box_corners;
use crate::curves::{curves_bounding_box, CurveExtractor, OutlineExtractor};
use crate::error::{Error, Result};
use crate::types::*;

/// Configuration for font processing
#[derive(Debug, Clone)]
pub struct ProcessorConfig {
    /// Tolerance for cubic to quadratic conversion (in font units)
    pub cubic_tolerance: f32,
    /// Maximum curves per glyph (for subdivision limit)
    pub max_curves_per_glyph: usize,
    /// Subdivision threshold for cubic to quadratic conversion
    pub cubic_subdivision_threshold: f32,
    /// Whether to use corner clipping optimization
    pub enable_clipping: bool,
    /// Whether to use parallel processing (ignored in WASM)
    pub parallel: bool,
}

impl Default for ProcessorConfig {
    fn default() -> Self {
        Self {
            cubic_tolerance: 1.0,
            max_curves_per_glyph: 1000,
            cubic_subdivision_threshold: 0.5,
            enable_clipping: true,
            parallel: true,
        }
    }
}

/// Font processor
pub struct FontProcessor {
    config: ProcessorConfig,
}

impl FontProcessor {
    pub fn new(config: ProcessorConfig) -> Self {
        Self { config }
    }

    /// Process a font from raw bytes
    pub fn process(&self, font_data: &[u8]) -> Result<(ProcessedFont, ProcessingStats)> {
        self.process_font_data(font_data)
    }
    
    /// Process a font from raw bytes (alias for WASM compatibility)
    pub fn process_font_data(&self, font_data: &[u8]) -> Result<(ProcessedFont, ProcessingStats)> {
        self.process_font_data_with_variations(font_data, &HashMap::new())
    }

    /// Process a font with specific variation axis values
    ///
    /// # Arguments
    /// * `font_data` - Raw font file bytes
    /// * `variations` - Map of axis tag (e.g., "wght") to value (e.g., 700.0)
    pub fn process_font_data_with_variations(
        &self,
        font_data: &[u8],
        variations: &HashMap<String, f32>,
    ) -> Result<(ProcessedFont, ProcessingStats)> {
        #[cfg(not(feature = "wasm"))]
        let start = Instant::now();
        #[cfg(feature = "wasm")]
        let start = js_sys::Date::now();

        let mut face = Face::parse(font_data, 0)
            .map_err(|e| Error::FontParse(format!("{:?}", e)))?;

        // Apply variation axis values if this is a variable font
        for (tag_str, value) in variations {
            if tag_str.len() == 4 {
                let tag_bytes = tag_str.as_bytes();
                let tag = Tag::from_bytes(&[tag_bytes[0], tag_bytes[1], tag_bytes[2], tag_bytes[3]]);
                face.set_variation(tag, *value);
            }
        }

        let metadata = self.extract_metadata(&face);
        let num_glyphs = face.number_of_glyphs();

        // Process each glyph (potentially in parallel)
        // Note: ttf_parser::Face is not Send, so we need to re-parse per thread
        #[cfg(feature = "parallel")]
        let glyphs: Vec<ProcessedGlyph> = if self.config.parallel {
            let variations = variations.clone();
            (0..num_glyphs)
                .into_par_iter()
                .map(|glyph_idx| {
                    // Re-parse face for this thread (ttf_parser::Face is not Send)
                    let mut face = Face::parse(font_data, 0).unwrap();
                    // Re-apply variations
                    for (tag_str, value) in &variations {
                        if tag_str.len() == 4 {
                            let tag_bytes = tag_str.as_bytes();
                            let tag = Tag::from_bytes(&[tag_bytes[0], tag_bytes[1], tag_bytes[2], tag_bytes[3]]);
                            face.set_variation(tag, *value);
                        }
                    }
                    self.process_glyph(&face, GlyphId(glyph_idx))
                })
                .collect()
        } else {
            (0..num_glyphs)
                .map(|glyph_idx| self.process_glyph(&face, GlyphId(glyph_idx)))
                .collect()
        };

        #[cfg(not(feature = "parallel"))]
        let glyphs: Vec<ProcessedGlyph> = (0..num_glyphs)
            .map(|glyph_idx| self.process_glyph(&face, GlyphId(glyph_idx)))
            .collect();

        // Count statistics
        let total_curves: usize = glyphs.iter().map(|g| g.curves.len()).sum();
        let total_bands: usize = glyphs
            .iter()
            .map(|g| g.horizontal_bands.len() + g.vertical_bands.len())
            .sum();
        let cubics_converted: usize = 0; // Would need to track this in CurveExtractor

        // Extract cmap (full Unicode coverage)
        let cmap = self.extract_cmap(&face);

        // Extract kerning (basic pairs only - full kerning requires GPOS parsing)
        let kerning = self.extract_basic_kerning(&face);

        // Extract variation data for variable fonts
        let variation = if metadata.is_variable {
            self.extract_variation_data(font_data, &face, &glyphs)
        } else {
            FontVariationInfo::default()
        };

        #[cfg(not(feature = "wasm"))]
        let processing_time_ms = start.elapsed().as_millis() as u64;
        #[cfg(feature = "wasm")]
        let processing_time_ms = (js_sys::Date::now() - start) as u64;

        let stats = ProcessingStats {
            total_glyphs: num_glyphs as usize,
            total_curves,
            total_bands,
            cubics_converted,
            processing_time_ms,
            input_size_bytes: font_data.len(),
            output_size_bytes: 0, // Will be set after serialization
            compression_ratio: 0.0,
        };

        Ok((
            ProcessedFont {
                metadata,
                glyphs,
                cmap,
                kerning,
                variation,
            },
            stats,
        ))
    }

    fn extract_metadata(&self, face: &Face) -> FontMetadata {
        let get_name = |name_id: u16| {
            face.names()
                .into_iter()
                .filter(|n| n.name_id == name_id)
                .find_map(|n| n.to_string())
        };

        FontMetadata {
            family: get_name(ttf_parser::name_id::FAMILY).unwrap_or_else(|| "Unknown".to_string()),
            subfamily: get_name(ttf_parser::name_id::SUBFAMILY).unwrap_or_else(|| "Regular".to_string()),
            full_name: get_name(ttf_parser::name_id::FULL_NAME).unwrap_or_else(|| "Unknown".to_string()),
            postscript_name: get_name(ttf_parser::name_id::POST_SCRIPT_NAME),
            version: get_name(ttf_parser::name_id::VERSION),
            units_per_em: face.units_per_em(),
            ascender: face.ascender(),
            descender: face.descender(),
            line_gap: face.line_gap(),
            cap_height: face.capital_height(),
            x_height: face.x_height(),
            weight: Some(face.weight().to_number()),
            width: Some(face.width().to_number()),
            is_variable: face.is_variable(),
        }
    }

    fn process_glyph(&self, face: &Face, glyph_id: GlyphId) -> ProcessedGlyph {
        let mut extractor = CurveExtractor::with_tolerance(self.config.cubic_tolerance);
        let _ = face.outline_glyph(glyph_id, &mut extractor);

        let curves = extractor.curves;
        let bbox = curves_bounding_box(&curves);

        // Compute bands for early-out optimization
        let horizontal_bands = compute_bands(&curves, &bbox, BandDirection::Horizontal);
        let vertical_bands = compute_bands(&curves, &bbox, BandDirection::Vertical);

        // Compute clipped vertices for reduced overdraw
        let clipped_vertices = if self.config.enable_clipping && !curves.is_empty() {
            clip_bounding_box_corners(&curves, &bbox)
        } else {
            Vec::new()
        };

        let advance_width = face.glyph_hor_advance(glyph_id).unwrap_or(0) as f32;
        let left_side_bearing = face.glyph_hor_side_bearing(glyph_id).unwrap_or(0) as f32;

        ProcessedGlyph {
            glyph_id: glyph_id.0,
            unicode: None, // Will be filled from cmap if needed
            advance_width,
            left_side_bearing,
            curves,
            bbox,
            horizontal_bands,
            vertical_bands,
            clipped_vertices,
        }
    }

    /// Extract character map covering common Unicode ranges
    fn extract_cmap(&self, face: &Face) -> Vec<(u32, u16)> {
        let mut cmap = Vec::new();

        // Define Unicode ranges to extract
        let ranges: &[(u32, u32)] = &[
            (0x0000, 0x007F),   // Basic Latin (ASCII)
            (0x0080, 0x00FF),   // Latin-1 Supplement
            (0x0100, 0x017F),   // Latin Extended-A
            (0x0180, 0x024F),   // Latin Extended-B
            (0x0250, 0x02AF),   // IPA Extensions
            (0x02B0, 0x02FF),   // Spacing Modifier Letters
            (0x0300, 0x036F),   // Combining Diacritical Marks
            (0x0370, 0x03FF),   // Greek and Coptic
            (0x0400, 0x04FF),   // Cyrillic
            (0x0500, 0x052F),   // Cyrillic Supplement
            (0x0590, 0x05FF),   // Hebrew
            (0x0600, 0x06FF),   // Arabic
            (0x0900, 0x097F),   // Devanagari
            (0x0980, 0x09FF),   // Bengali
            (0x0E00, 0x0E7F),   // Thai
            (0x1100, 0x11FF),   // Hangul Jamo
            (0x2000, 0x206F),   // General Punctuation
            (0x2070, 0x209F),   // Superscripts and Subscripts
            (0x20A0, 0x20CF),   // Currency Symbols
            (0x2100, 0x214F),   // Letterlike Symbols
            (0x2150, 0x218F),   // Number Forms
            (0x2190, 0x21FF),   // Arrows
            (0x2200, 0x22FF),   // Mathematical Operators
            (0x2300, 0x23FF),   // Miscellaneous Technical
            (0x2460, 0x24FF),   // Enclosed Alphanumerics
            (0x2500, 0x257F),   // Box Drawing
            (0x2580, 0x259F),   // Block Elements
            (0x25A0, 0x25FF),   // Geometric Shapes
            (0x2600, 0x26FF),   // Miscellaneous Symbols
            (0x2700, 0x27BF),   // Dingbats
            (0x3000, 0x303F),   // CJK Symbols and Punctuation
            (0x3040, 0x309F),   // Hiragana
            (0x30A0, 0x30FF),   // Katakana
            (0xAC00, 0xD7AF),   // Hangul Syllables
            (0xFB00, 0xFB4F),   // Alphabetic Presentation Forms
            (0xFE00, 0xFE0F),   // Variation Selectors
            (0xFE50, 0xFE6F),   // Small Form Variants
            (0xFF00, 0xFFEF),   // Halfwidth and Fullwidth Forms
            (0x1F300, 0x1F5FF), // Miscellaneous Symbols and Pictographs
            (0x1F600, 0x1F64F), // Emoticons
            (0x1F680, 0x1F6FF), // Transport and Map Symbols
            (0x1F900, 0x1F9FF), // Supplemental Symbols and Pictographs
        ];

        for &(start, end) in ranges {
            for cp in start..=end {
                if let Some(c) = char::from_u32(cp) {
                    if let Some(gid) = face.glyph_index(c) {
                        // Only add if it's not the .notdef glyph (usually 0)
                        if gid.0 != 0 {
                            cmap.push((cp, gid.0));
                        }
                    }
                }
            }
        }

        // Sort by codepoint for binary search
        cmap.sort_by_key(|&(cp, _)| cp);
        cmap
    }

    /// Extract variation data for GPU-side interpolation
    ///
    /// This extracts delta values by comparing glyph outlines at different axis positions.
    /// For each axis, we compute deltas at min and max values relative to the default.
    fn extract_variation_data(
        &self,
        font_data: &[u8],
        face: &Face,
        glyphs: &[ProcessedGlyph],
    ) -> FontVariationInfo {
        let mut info = FontVariationInfo::default();

        // Extract axes from fvar table
        let fvar = match face.tables().fvar {
            Some(fvar) => fvar,
            None => return info,
        };

        let axes: Vec<_> = fvar.axes.into_iter().collect();
        if axes.is_empty() {
            return info;
        }

        // Store axis definitions
        for axis in &axes {
            info.axes.push(VariationAxisDef {
                tag: axis.tag.to_bytes(),
                min_value: axis.min_value,
                default_value: axis.def_value,
                max_value: axis.max_value,
            });
        }

        let num_axes = info.axes.len();

        // Create regions: for each axis, one region at max (+1.0) and one at min (-1.0)
        for axis_idx in 0..num_axes {
            // Max region for this axis
            let mut peak_max = vec![0.0f32; num_axes];
            peak_max[axis_idx] = 1.0;
            info.regions.push(VariationRegionDef { peak_coords: peak_max });

            // Min region for this axis
            let mut peak_min = vec![0.0f32; num_axes];
            peak_min[axis_idx] = -1.0;
            info.regions.push(VariationRegionDef { peak_coords: peak_min });
        }

        let num_regions = info.regions.len();

        // Initialize glyph deltas
        info.glyph_deltas = vec![None; glyphs.len()];

        // For each glyph, extract deltas by comparing outlines
        for glyph in glyphs {
            if glyph.curves.is_empty() {
                continue;
            }

            let gid = GlyphId(glyph.glyph_id);

            // Get base outline points (at default axis values)
            let base_points = {
                let base_face = match Face::parse(font_data, 0) {
                    Ok(f) => f,
                    Err(_) => continue,
                };
                let mut extractor = OutlineExtractor::new();
                let _ = base_face.outline_glyph(gid, &mut extractor);
                extractor.into_points()
            };

            if base_points.is_empty() {
                continue;
            }

            let point_count = base_points.len();
            let mut delta_x = vec![0i16; point_count * num_regions];
            let mut delta_y = vec![0i16; point_count * num_regions];

            // For each region, compute deltas
            for (region_idx, region) in info.regions.iter().enumerate() {
                // Find which axis this region affects
                let axis_idx = region_idx / 2;
                let is_max = region_idx % 2 == 0;

                if axis_idx >= axes.len() {
                    continue;
                }

                // Create a face with this axis at its extremum
                let mut var_face = match Face::parse(font_data, 0) {
                    Ok(f) => f,
                    Err(_) => continue,
                };

                let axis = &axes[axis_idx];
                let value = if is_max { axis.max_value } else { axis.min_value };
                var_face.set_variation(axis.tag, value);

                // Extract outline at this variation
                let mut extractor = OutlineExtractor::new();
                let _ = var_face.outline_glyph(gid, &mut extractor);
                let var_points = extractor.into_points();

                // Compute deltas for each point
                for (point_idx, base_point) in base_points.iter().enumerate() {
                    let var_point = var_points.get(point_idx).copied().unwrap_or(*base_point);
                    let dx = (var_point.x - base_point.x).round() as i16;
                    let dy = (var_point.y - base_point.y).round() as i16;

                    let flat_idx = point_idx * num_regions + region_idx;
                    if flat_idx < delta_x.len() {
                        delta_x[flat_idx] = dx;
                        delta_y[flat_idx] = dy;
                    }
                }
            }

            // Only store if there are actual deltas
            let has_deltas = delta_x.iter().any(|&d| d != 0) || delta_y.iter().any(|&d| d != 0);
            if has_deltas {
                info.glyph_deltas[glyph.glyph_id as usize] = Some(GlyphVariationDeltas {
                    point_count: point_count as u16,
                    delta_x,
                    delta_y,
                });
            }
        }

        info
    }

    /// Extract basic kerning pairs from the kern table
    fn extract_basic_kerning(&self, face: &Face) -> Vec<((u16, u16), i16)> {
        let mut kerning = Vec::new();

        // ttf-parser provides access to kern subtables
        if let Some(kern_table) = face.tables().kern {
            for subtable in kern_table.subtables {
                if !subtable.horizontal {
                    continue; // Only horizontal kerning
                }
                if subtable.variable {
                    continue; // Skip variable kerning for now
                }

                // Iterate over kerning pairs
                // Note: This is O(n) iteration, which can be slow for large fonts
                // For production, consider limiting to common character pairs
                for glyph1 in 0..face.number_of_glyphs().min(256) {
                    for glyph2 in 0..face.number_of_glyphs().min(256) {
                        let g1 = GlyphId(glyph1);
                        let g2 = GlyphId(glyph2);
                        if let Some(value) = subtable.glyphs_kerning(g1, g2) {
                            if value != 0 {
                                kerning.push(((glyph1, glyph2), value));
                            }
                        }
                    }
                }
            }
        }

        kerning
    }
}

impl Default for FontProcessor {
    fn default() -> Self {
        Self::new(ProcessorConfig::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_processor_config_default() {
        let config = ProcessorConfig::default();
        assert!(config.enable_clipping);
        assert!(config.parallel);
        assert_eq!(config.cubic_tolerance, 1.0);
        assert_eq!(config.max_curves_per_glyph, 1000);
    }
}
