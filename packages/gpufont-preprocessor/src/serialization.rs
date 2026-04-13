//! Binary serialization for .gpufont format
//!
//! Based on Lengyel 2017 "GPU-Centered Font Rendering" paper.
//!
//! Format V3 optimizations:
//! - Interleaved band indices (forward/reverse in same texel like RGBA)
//! - Optional gzip compression
//! - Compact band headers

use std::io::Write;
use crate::error::Result;
use crate::types::ProcessedFont;
use half::f16;
use flate2::write::GzEncoder;
use flate2::Compression;

/// Magic number: "GPUF" in little-endian
const MAGIC: u32 = 0x46555047;
const VERSION: u32 = 4; // V4 adds variation data support

/// Flags for the header
const FLAG_COMPRESSED: u32 = 0x01;
const FLAG_HAS_VARIATION: u32 = 0x02;

/// Serialization options
#[derive(Debug, Clone)]
pub struct SerializeOptions {
    /// Whether to gzip compress the output
    pub compress: bool,
    /// Compression level (0-9)
    pub compression_level: u32,
}

impl Default for SerializeOptions {
    fn default() -> Self {
        Self {
            compress: true,
            compression_level: 6,
        }
    }
}

/// File format V4:
///
/// Header (64 bytes):
///   magic: u32
///   version: u32
///   flags: u32 (bit 0 = compressed, bit 1 = has variation data)
///   glyph_count: u32
///   units_per_em: u16
///   ascender: i16
///   descender: i16
///   line_gap: i16
///   glyph_table_offset: u32
///   curve_data_offset: u32
///   band_data_offset: u32
///   cmap_offset: u32
///   variation_offset: u32      (NEW in V4)
///   reserved: 20 bytes
///
/// Glyph Table Entry (26 bytes each):
///   glyph_id: u16              (2)
///   curve_offset: u32          (4) - curve index, not bytes
///   curve_count: u16           (2)
///   h_band_offset: u16         (2) - band index
///   v_band_offset: u16         (2) - band index
///   h_band_count: u8           (1)
///   v_band_count: u8           (1)
///   bbox: f16 * 4              (8) - min_x, min_y, max_x, max_y
///   advance_width: f16         (2)
///   left_side_bearing: f16     (2)
///
/// Curve Data (12 bytes per curve):
///   (p1.x, p1.y, p2.x, p2.y, p3.x, p3.y) as f16 * 6
///
/// Band Data:
///   Band headers (6 bytes each):
///     curve_count: u16
///     split_location: f16
///     data_offset: u16 (index into band indices)
///   Band indices (interleaved, 4 bytes per curve):
///     forward_idx: u16, reverse_idx: u16
///
/// Cmap:
///   count: u32
///   entries: [(unicode: u32, glyph_id: u16, pad: u16)]
///
/// Variation Data (V4, if FLAG_HAS_VARIATION):
///   axis_count: u32
///   region_count: u32
///   For each axis:
///     tag: [u8; 4]
///     min_value: f32
///     default_value: f32
///     max_value: f32
///   For each region:
///     peak_coords: f32[axis_count]
///   glyph_delta_offsets: u32[glyph_count + 1] (byte offset into delta_data)
///   delta_data: packed per-glyph delta data
///     point_count: u16
///     deltas: i16[] (dx, dy pairs for each point for each region)

pub fn serialize_gpufont(font: &ProcessedFont) -> Result<Vec<u8>> {
    serialize_gpufont_with_options(font, &SerializeOptions::default())
}

pub fn serialize_gpufont_with_options(font: &ProcessedFont, options: &SerializeOptions) -> Result<Vec<u8>> {
    let mut data = serialize_uncompressed(font)?;
    
    if options.compress {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::new(options.compression_level));
        // Write header uncompressed (first 64 bytes)
        let header = &data[..64];
        let body = &data[64..];
        
        // Update flags in header to indicate compression
        let mut final_header = header.to_vec();
        let flags = FLAG_COMPRESSED;
        final_header[8..12].copy_from_slice(&flags.to_le_bytes());
        
        encoder.write_all(body)?;
        let compressed_body = encoder.finish()?;
        
        final_header.extend(compressed_body);
        data = final_header;
    }
    
    Ok(data)
}

pub fn serialize_uncompressed(font: &ProcessedFont) -> Result<Vec<u8>> {
    let mut out = Vec::new();

    // === Calculate sizes and offsets ===
    let header_size = 64u32;
    let glyph_entry_size = 26u32; // 2+4+2+2+2+1+1+8+2+2 = 26 bytes
    let glyph_table_size = font.glyphs.len() as u32 * glyph_entry_size;

    let total_curves: u32 = font.glyphs.iter().map(|g| g.curves.len() as u32).sum();
    let curve_data_size = total_curves * 12; // 6 * f16

    // Count bands and band indices
    let mut total_bands = 0u32;
    let mut total_band_indices = 0u32;
    for glyph in &font.glyphs {
        for band in glyph.horizontal_bands.iter().chain(glyph.vertical_bands.iter()) {
            total_bands += 1;
            total_band_indices += band.curve_indices.len() as u32;
        }
    }
    let band_header_size = total_bands * 6; // 6 bytes per band header
    let band_indices_size = total_band_indices * 4; // 4 bytes per interleaved pair
    let band_data_size = band_header_size + band_indices_size;

    let glyph_table_offset = header_size;
    let curve_data_offset = glyph_table_offset + glyph_table_size;
    let band_data_offset = curve_data_offset + curve_data_size;
    let cmap_offset = band_data_offset + band_data_size;

    // Calculate cmap size
    let cmap_size = 4 + font.cmap.len() as u32 * 8; // count + entries

    // Calculate variation data offset (after cmap)
    let has_variation = font.variation.is_variable();
    let variation_offset = cmap_offset + cmap_size;

    // Calculate flags
    let mut flags = 0u32;
    if has_variation {
        flags |= FLAG_HAS_VARIATION;
    }

    // === Write Header (64 bytes) ===
    out.write_all(&MAGIC.to_le_bytes())?;
    out.write_all(&VERSION.to_le_bytes())?;
    out.write_all(&flags.to_le_bytes())?;
    out.write_all(&(font.glyphs.len() as u32).to_le_bytes())?;
    out.write_all(&font.metadata.units_per_em.to_le_bytes())?;
    out.write_all(&font.metadata.ascender.to_le_bytes())?;
    out.write_all(&font.metadata.descender.to_le_bytes())?;
    out.write_all(&font.metadata.line_gap.to_le_bytes())?;
    out.write_all(&glyph_table_offset.to_le_bytes())?;
    out.write_all(&curve_data_offset.to_le_bytes())?;
    out.write_all(&band_data_offset.to_le_bytes())?;
    out.write_all(&cmap_offset.to_le_bytes())?;
    out.write_all(&variation_offset.to_le_bytes())?;
    out.write_all(&[0u8; 20])?; // reserved (20 bytes now, was 24)

    debug_assert_eq!(out.len(), header_size as usize);
    
    // === Write Glyph Table (28 bytes each) ===
    let mut curve_offset = 0u32;
    let mut band_offset = 0u16;
    
    for glyph in &font.glyphs {
        let h_band_offset = band_offset;
        let h_band_count = glyph.horizontal_bands.len() as u8;
        band_offset += h_band_count as u16;
        
        let v_band_offset = band_offset;
        let v_band_count = glyph.vertical_bands.len() as u8;
        band_offset += v_band_count as u16;
        
        out.write_all(&glyph.glyph_id.to_le_bytes())?;           // 2
        out.write_all(&curve_offset.to_le_bytes())?;              // 4
        out.write_all(&(glyph.curves.len() as u16).to_le_bytes())?; // 2
        out.write_all(&h_band_offset.to_le_bytes())?;             // 2
        out.write_all(&v_band_offset.to_le_bytes())?;             // 2
        out.write_all(&h_band_count.to_le_bytes())?;              // 1
        out.write_all(&v_band_count.to_le_bytes())?;              // 1
        write_f16(&mut out, glyph.bbox.min_x)?;                   // 2
        write_f16(&mut out, glyph.bbox.min_y)?;                   // 2
        write_f16(&mut out, glyph.bbox.max_x)?;                   // 2
        write_f16(&mut out, glyph.bbox.max_y)?;                   // 2
        write_f16(&mut out, glyph.advance_width)?;                // 2
        write_f16(&mut out, glyph.left_side_bearing)?;            // 2
        // Total: 26 bytes
        
        curve_offset += glyph.curves.len() as u32;
    }
    
    debug_assert_eq!(out.len(), curve_data_offset as usize);
    
    // === Write Curve Data (12 bytes per curve) ===
    for glyph in &font.glyphs {
        for curve in &glyph.curves {
            write_f16(&mut out, curve.p1.x)?;
            write_f16(&mut out, curve.p1.y)?;
            write_f16(&mut out, curve.p2.x)?;
            write_f16(&mut out, curve.p2.y)?;
            write_f16(&mut out, curve.p3.x)?;
            write_f16(&mut out, curve.p3.y)?;
        }
    }
    
    debug_assert_eq!(out.len(), band_data_offset as usize);
    
    // === Write Band Data ===
    // First: all band headers
    let mut index_offset = 0u16;
    for glyph in &font.glyphs {
        for band in glyph.horizontal_bands.iter().chain(glyph.vertical_bands.iter()) {
            out.write_all(&(band.curve_indices.len() as u16).to_le_bytes())?;
            write_f16(&mut out, band.split_location)?;
            out.write_all(&index_offset.to_le_bytes())?;
            index_offset += band.curve_indices.len() as u16;
        }
    }
    
    // Then: all interleaved indices
    for glyph in &font.glyphs {
        for band in glyph.horizontal_bands.iter().chain(glyph.vertical_bands.iter()) {
            // Interleave forward and reverse indices (like RGBA channels)
            for i in 0..band.curve_indices.len() {
                out.write_all(&band.curve_indices[i].to_le_bytes())?;
                out.write_all(&band.curve_indices_reverse[i].to_le_bytes())?;
            }
        }
    }
    
    debug_assert_eq!(out.len(), cmap_offset as usize);
    
    // === Write Cmap ===
    out.write_all(&(font.cmap.len() as u32).to_le_bytes())?;
    for &(unicode, glyph_id) in &font.cmap {
        out.write_all(&unicode.to_le_bytes())?;
        out.write_all(&glyph_id.to_le_bytes())?;
        out.write_all(&[0u8; 2])?; // padding
    }

    debug_assert_eq!(out.len(), variation_offset as usize);

    // === Write Variation Data (V4) ===
    if has_variation {
        let variation = &font.variation;
        let axis_count = variation.axes.len() as u32;
        let region_count = variation.regions.len() as u32;

        out.write_all(&axis_count.to_le_bytes())?;
        out.write_all(&region_count.to_le_bytes())?;

        // Write axis definitions
        for axis in &variation.axes {
            out.write_all(&axis.tag)?;
            out.write_all(&axis.min_value.to_le_bytes())?;
            out.write_all(&axis.default_value.to_le_bytes())?;
            out.write_all(&axis.max_value.to_le_bytes())?;
        }

        // Write region peak coordinates
        for region in &variation.regions {
            for &peak in &region.peak_coords {
                out.write_all(&peak.to_le_bytes())?;
            }
            // Pad to axis_count if needed
            for _ in region.peak_coords.len()..(axis_count as usize) {
                out.write_all(&0.0f32.to_le_bytes())?;
            }
        }

        // Write glyph delta offsets and data
        // First, collect all delta data and compute offsets
        let mut delta_data: Vec<u8> = Vec::new();
        let mut glyph_delta_offsets: Vec<u32> = Vec::with_capacity(font.glyphs.len() + 1);

        for glyph_deltas in &variation.glyph_deltas {
            glyph_delta_offsets.push(delta_data.len() as u32);

            if let Some(deltas) = glyph_deltas {
                // Write point count
                delta_data.extend_from_slice(&deltas.point_count.to_le_bytes());
                // Write region count for this glyph
                delta_data.extend_from_slice(&(region_count as u16).to_le_bytes());
                // Write deltas (dx, dy interleaved for each point, for each region)
                for (dx, dy) in deltas.delta_x.iter().zip(deltas.delta_y.iter()) {
                    delta_data.extend_from_slice(&dx.to_le_bytes());
                    delta_data.extend_from_slice(&dy.to_le_bytes());
                }
            }
        }
        glyph_delta_offsets.push(delta_data.len() as u32);

        // Write glyph delta offsets
        for offset in &glyph_delta_offsets {
            out.write_all(&offset.to_le_bytes())?;
        }

        // Write delta data
        out.write_all(&delta_data)?;
    }

    Ok(out)
}

fn write_f16(out: &mut Vec<u8>, value: f32) -> Result<()> {
    let half = f16::from_f32(value);
    out.write_all(&half.to_le_bytes())?;
    Ok(())
}

/// Read and validate header
pub fn read_gpufont_header(data: &[u8]) -> Option<GpufontHeader> {
    if data.len() < 64 {
        return None;
    }

    let magic = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
    if magic != MAGIC {
        return None;
    }

    Some(GpufontHeader {
        version: u32::from_le_bytes([data[4], data[5], data[6], data[7]]),
        flags: u32::from_le_bytes([data[8], data[9], data[10], data[11]]),
        glyph_count: u32::from_le_bytes([data[12], data[13], data[14], data[15]]),
        units_per_em: u16::from_le_bytes([data[16], data[17]]),
        ascender: i16::from_le_bytes([data[18], data[19]]),
        descender: i16::from_le_bytes([data[20], data[21]]),
        line_gap: i16::from_le_bytes([data[22], data[23]]),
        glyph_table_offset: u32::from_le_bytes([data[24], data[25], data[26], data[27]]),
        curve_data_offset: u32::from_le_bytes([data[28], data[29], data[30], data[31]]),
        band_data_offset: u32::from_le_bytes([data[32], data[33], data[34], data[35]]),
        cmap_offset: u32::from_le_bytes([data[36], data[37], data[38], data[39]]),
        variation_offset: u32::from_le_bytes([data[40], data[41], data[42], data[43]]),
    })
}

#[derive(Debug, Clone)]
pub struct GpufontHeader {
    pub version: u32,
    pub flags: u32,
    pub glyph_count: u32,
    pub units_per_em: u16,
    pub ascender: i16,
    pub descender: i16,
    pub line_gap: i16,
    pub glyph_table_offset: u32,
    pub curve_data_offset: u32,
    pub band_data_offset: u32,
    pub cmap_offset: u32,
    pub variation_offset: u32,
}

impl GpufontHeader {
    pub fn is_compressed(&self) -> bool {
        (self.flags & FLAG_COMPRESSED) != 0
    }

    pub fn has_variation(&self) -> bool {
        (self.flags & FLAG_HAS_VARIATION) != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::*;
    
    #[test]
    fn test_serialize_empty_font() {
        let font = ProcessedFont {
            metadata: FontMetadata {
                family: "Test".to_string(),
                subfamily: "Regular".to_string(),
                full_name: "Test Regular".to_string(),
                postscript_name: None,
                version: None,
                units_per_em: 1000,
                ascender: 800,
                descender: -200,
                line_gap: 90,
                cap_height: Some(700),
                x_height: Some(500),
                weight: Some(400),
                width: Some(5),
                is_variable: false,
            },
            glyphs: vec![],
            cmap: vec![],
            kerning: vec![],
            variation: FontVariationInfo::default(),
        };
        
        let data = serialize_uncompressed(&font).unwrap();
        let header = read_gpufont_header(&data).unwrap();
        
        assert_eq!(header.version, VERSION);
        assert_eq!(header.glyph_count, 0);
        assert_eq!(header.units_per_em, 1000);
    }
}
