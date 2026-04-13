//! WebAssembly bindings for gpufont-preprocessor
//!
//! This module exposes the GPU font preprocessing functionality to JavaScript/TypeScript.
//! For font introspection (features, axes, Unicode coverage), use the font-inspector package.

#![cfg(feature = "wasm")]

use wasm_bindgen::prelude::*;
use serde::{Serialize, Deserialize};
use std::collections::HashMap;

use crate::processor::{FontProcessor, ProcessorConfig};
use crate::serialization::{serialize_gpufont_with_options, SerializeOptions};

/// Initialize panic hook for better error messages in browser console
#[wasm_bindgen(start)]
pub fn init() {
    console_error_panic_hook::set_once();
}

/// GPU font processing result
#[derive(Serialize, Deserialize, Clone)]
#[wasm_bindgen(getter_with_clone)]
pub struct GpuFontResult {
    /// Number of glyphs processed
    pub glyph_count: usize,
    /// Total number of curves
    pub curve_count: usize,
    /// Number of cmap entries
    pub cmap_count: usize,
    /// Processing time in milliseconds
    pub processing_time_ms: f64,
    /// Output size in bytes
    pub output_size: usize,
    /// Whether compression was used
    pub compressed: bool,
}

/// Process options for WASM
#[wasm_bindgen]
pub struct ProcessOptions {
    /// Whether to compress the output
    compress: bool,
    /// Compression level (0-9)
    compression_level: u32,
}

#[wasm_bindgen]
impl ProcessOptions {
    #[wasm_bindgen(constructor)]
    pub fn new() -> ProcessOptions {
        ProcessOptions {
            compress: true,
            compression_level: 6,
        }
    }

    #[wasm_bindgen(setter)]
    pub fn set_compress(&mut self, compress: bool) {
        self.compress = compress;
    }

    #[wasm_bindgen(setter)]
    pub fn set_compression_level(&mut self, level: u32) {
        self.compression_level = level.min(9);
    }
}

impl Default for ProcessOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Main entry point: process a font file and return GPU-ready binary data
///
/// # Arguments
/// * `font_data` - Raw font file bytes (TTF, OTF, WOFF, WOFF2)
/// * `options` - Optional processing options
///
/// # Returns
/// * `Uint8Array` containing the .gpufont binary data
#[wasm_bindgen]
pub fn process_font(font_data: &[u8], options: Option<ProcessOptions>) -> Result<js_sys::Uint8Array, JsError> {
    let opts = options.unwrap_or_default();

    // Configure processor (no parallel processing in WASM)
    let config = ProcessorConfig {
        parallel: false,
        max_curves_per_glyph: 1000,
        cubic_subdivision_threshold: 0.5,
        cubic_tolerance: 1.0,
        enable_clipping: true,
    };

    let processor = FontProcessor::new(config);

    // Process the font
    let (processed, _stats) = processor.process_font_data(font_data)
        .map_err(|e| JsError::new(&format!("Font processing failed: {}", e)))?;

    // Serialize to binary format
    let serialize_opts = SerializeOptions {
        compress: opts.compress,
        compression_level: opts.compression_level,
    };

    let binary = serialize_gpufont_with_options(&processed, &serialize_opts)
        .map_err(|e| JsError::new(&format!("Serialization failed: {}", e)))?;

    Ok(js_sys::Uint8Array::from(binary.as_slice()))
}

/// Process a font and return both the binary data and processing stats
#[wasm_bindgen]
pub fn process_font_with_stats(font_data: &[u8], options: Option<ProcessOptions>) -> Result<GpuFontProcessResult, JsError> {
    let start = js_sys::Date::now();
    let opts = options.unwrap_or_default();

    // Configure processor
    let config = ProcessorConfig {
        parallel: false,
        max_curves_per_glyph: 1000,
        cubic_subdivision_threshold: 0.5,
        cubic_tolerance: 1.0,
        enable_clipping: true,
    };

    let processor = FontProcessor::new(config);

    // Process the font
    let (processed, _stats) = processor.process_font_data(font_data)
        .map_err(|e| JsError::new(&format!("Font processing failed: {}", e)))?;

    let glyph_count = processed.glyphs.len();
    let curve_count: usize = processed.glyphs.iter().map(|g| g.curves.len()).sum();
    let cmap_count = processed.cmap.len();

    // Serialize to binary format
    let serialize_opts = SerializeOptions {
        compress: opts.compress,
        compression_level: opts.compression_level,
    };

    let binary = serialize_gpufont_with_options(&processed, &serialize_opts)
        .map_err(|e| JsError::new(&format!("Serialization failed: {}", e)))?;

    let end = js_sys::Date::now();

    Ok(GpuFontProcessResult {
        data: js_sys::Uint8Array::from(binary.as_slice()),
        stats: GpuFontResult {
            glyph_count,
            curve_count,
            cmap_count,
            processing_time_ms: end - start,
            output_size: binary.len(),
            compressed: opts.compress,
        },
    })
}

/// Result containing both binary data and stats
#[wasm_bindgen(getter_with_clone)]
pub struct GpuFontProcessResult {
    /// The GPU font binary data
    pub data: js_sys::Uint8Array,
    /// Processing statistics
    pub stats: GpuFontResult,
}

/// Process a font with specific variation axis values
///
/// # Arguments
/// * `font_data` - Raw font file bytes
/// * `variations` - JS object mapping axis tags to values (e.g., {"wght": 700, "wdth": 100})
/// * `options` - Optional processing options
#[wasm_bindgen]
pub fn process_font_with_variations(
    font_data: &[u8],
    variations: &JsValue,
    options: Option<ProcessOptions>,
) -> Result<GpuFontProcessResult, JsError> {
    let start = js_sys::Date::now();
    let opts = options.unwrap_or_default();

    // Parse variations from JS object
    let variations_map: HashMap<String, f32> = if variations.is_object() {
        serde_wasm_bindgen::from_value(variations.clone())
            .unwrap_or_else(|_| HashMap::new())
    } else {
        HashMap::new()
    };

    // Configure processor
    let config = ProcessorConfig {
        parallel: false,
        max_curves_per_glyph: 1000,
        cubic_subdivision_threshold: 0.5,
        cubic_tolerance: 1.0,
        enable_clipping: true,
    };

    let processor = FontProcessor::new(config);

    // Process the font with variations
    let (processed, _stats) = processor.process_font_data_with_variations(font_data, &variations_map)
        .map_err(|e| JsError::new(&format!("Font processing failed: {}", e)))?;

    let glyph_count = processed.glyphs.len();
    let curve_count: usize = processed.glyphs.iter().map(|g| g.curves.len()).sum();
    let cmap_count = processed.cmap.len();

    // Serialize to binary format
    let serialize_opts = SerializeOptions {
        compress: opts.compress,
        compression_level: opts.compression_level,
    };

    let binary = serialize_gpufont_with_options(&processed, &serialize_opts)
        .map_err(|e| JsError::new(&format!("Serialization failed: {}", e)))?;

    let end = js_sys::Date::now();

    Ok(GpuFontProcessResult {
        data: js_sys::Uint8Array::from(binary.as_slice()),
        stats: GpuFontResult {
            glyph_count,
            curve_count,
            cmap_count,
            processing_time_ms: end - start,
            output_size: binary.len(),
            compressed: opts.compress,
        },
    })
}

/// Result from fast curve extraction including per-glyph offsets and bboxes
#[wasm_bindgen(getter_with_clone)]
pub struct FastCurveResult {
    /// Curve data: [p1x, p1y, p2x, p2y, p3x, p3y, ...]
    pub curves: js_sys::Float32Array,
    /// Per-glyph curve counts (one per glyph)
    pub curve_counts: js_sys::Uint32Array,
    /// Per-glyph bounding boxes: [minX, minY, maxX, maxY, ...] (4 floats per glyph)
    pub bboxes: js_sys::Float32Array,
    /// Total number of curves
    pub total_curves: u32,
}

/// Fast path: Extract only curve data with variations applied
///
/// This is MUCH faster than full reprocessing because it skips:
/// - Band computation
/// - Kerning extraction
/// - Serialization/compression
/// - Full binary format generation
///
/// Returns curves, per-glyph curve counts, AND updated bounding boxes.
#[wasm_bindgen]
pub fn extract_curves_fast(
    font_data: &[u8],
    variations: &JsValue,
) -> Result<FastCurveResult, JsError> {
    use crate::curves::{CurveExtractor, curves_bounding_box};
    use ttf_parser::{Face, GlyphId};

    // Parse variations
    let variations_map: HashMap<String, f32> = if variations.is_object() {
        serde_wasm_bindgen::from_value(variations.clone())
            .unwrap_or_else(|_| HashMap::new())
    } else {
        HashMap::new()
    };

    // Parse font with variations applied
    let mut face = Face::parse(font_data, 0)
        .map_err(|e| JsError::new(&format!("Failed to parse font: {:?}", e)))?;

    // Apply variations
    for (tag, value) in &variations_map {
        if tag.len() == 4 {
            let tag_bytes: [u8; 4] = tag.as_bytes().try_into().unwrap_or([0; 4]);
            let tag = ttf_parser::Tag::from_bytes(&tag_bytes);
            face.set_variation(tag, *value);
        }
    }

    // Extract curves for all glyphs
    let num_glyphs = face.number_of_glyphs();
    let mut all_curves: Vec<f32> = Vec::with_capacity(num_glyphs as usize * 50 * 6);
    let mut curve_counts: Vec<u32> = Vec::with_capacity(num_glyphs as usize);
    let mut bboxes: Vec<f32> = Vec::with_capacity(num_glyphs as usize * 4);

    for glyph_id in 0..num_glyphs {
        let gid = GlyphId(glyph_id);
        let mut extractor = CurveExtractor::new();
        let _ = face.outline_glyph(gid, &mut extractor);

        // Record curve count for this glyph
        curve_counts.push(extractor.curves.len() as u32);

        // Compute bounding box from curves
        let bbox = curves_bounding_box(&extractor.curves);
        bboxes.push(bbox.min_x);
        bboxes.push(bbox.min_y);
        bboxes.push(bbox.max_x);
        bboxes.push(bbox.max_y);

        // Add curves to output
        for curve in &extractor.curves {
            all_curves.push(curve.p1.x);
            all_curves.push(curve.p1.y);
            all_curves.push(curve.p2.x);
            all_curves.push(curve.p2.y);
            all_curves.push(curve.p3.x);
            all_curves.push(curve.p3.y);
        }
    }

    let total_curves = (all_curves.len() / 6) as u32;

    Ok(FastCurveResult {
        curves: js_sys::Float32Array::from(all_curves.as_slice()),
        curve_counts: js_sys::Uint32Array::from(curve_counts.as_slice()),
        bboxes: js_sys::Float32Array::from(bboxes.as_slice()),
        total_curves,
    })
}

/// Check if a file is a valid font
#[wasm_bindgen]
pub fn is_valid_font(data: &[u8]) -> bool {
    ttf_parser::Face::parse(data, 0).is_ok()
}

/// Get the number of fonts in a font collection (TTC/OTC)
#[wasm_bindgen]
pub fn get_fonts_in_collection(data: &[u8]) -> u32 {
    ttf_parser::fonts_in_collection(data).unwrap_or(1)
}
