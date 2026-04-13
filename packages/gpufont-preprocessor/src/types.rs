//! Core types for the GPU font preprocessor

use half::f16;
use serde::{Deserialize, Serialize};

/// A 2D point/vector
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const ZERO: Vec2 = Vec2 { x: 0.0, y: 0.0 };

    #[inline]
    pub fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    #[inline]
    pub fn distance_squared(&self, other: &Vec2) -> f32 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        dx * dx + dy * dy
    }

    #[inline]
    pub fn lerp(&self, other: &Vec2, t: f32) -> Vec2 {
        Vec2 {
            x: self.x + t * (other.x - self.x),
            y: self.y + t * (other.y - self.y),
        }
    }
}

/// Compact Vec2 using float16 for storage
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Vec2Half {
    pub x: f16,
    pub y: f16,
}

impl From<Vec2> for Vec2Half {
    fn from(v: Vec2) -> Self {
        Self {
            x: f16::from_f32(v.x),
            y: f16::from_f32(v.y),
        }
    }
}

impl From<Vec2Half> for Vec2 {
    fn from(v: Vec2Half) -> Self {
        Self {
            x: v.x.to_f32(),
            y: v.y.to_f32(),
        }
    }
}

/// A quadratic Bézier curve (the native format for TrueType fonts)
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct QuadraticCurve {
    /// Start point (on-curve)
    pub p1: Vec2,
    /// Control point (off-curve)
    pub p2: Vec2,
    /// End point (on-curve)
    pub p3: Vec2,
}

impl QuadraticCurve {
    /// Evaluate the curve at parameter t ∈ [0, 1]
    #[inline]
    pub fn eval(&self, t: f32) -> Vec2 {
        let mt = 1.0 - t;
        Vec2 {
            x: mt * mt * self.p1.x + 2.0 * mt * t * self.p2.x + t * t * self.p3.x,
            y: mt * mt * self.p1.y + 2.0 * mt * t * self.p2.y + t * t * self.p3.y,
        }
    }

    /// Compute the derivative at parameter t
    #[inline]
    pub fn derivative(&self, t: f32) -> Vec2 {
        Vec2 {
            x: 2.0 * (1.0 - t) * (self.p2.x - self.p1.x) + 2.0 * t * (self.p3.x - self.p2.x),
            y: 2.0 * (1.0 - t) * (self.p2.y - self.p1.y) + 2.0 * t * (self.p3.y - self.p2.y),
        }
    }

    /// Split the curve at parameter t using de Casteljau's algorithm
    pub fn split(&self, t: f32) -> (QuadraticCurve, QuadraticCurve) {
        let p01 = self.p1.lerp(&self.p2, t);
        let p12 = self.p2.lerp(&self.p3, t);
        let p012 = p01.lerp(&p12, t);

        (
            QuadraticCurve {
                p1: self.p1,
                p2: p01,
                p3: p012,
            },
            QuadraticCurve {
                p1: p012,
                p2: p12,
                p3: self.p3,
            },
        )
    }
}

/// Axis-aligned bounding box
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BoundingBox {
    pub min_x: f32,
    pub min_y: f32,
    pub max_x: f32,
    pub max_y: f32,
}

impl BoundingBox {
    pub const EMPTY: BoundingBox = BoundingBox {
        min_x: f32::INFINITY,
        min_y: f32::INFINITY,
        max_x: f32::NEG_INFINITY,
        max_y: f32::NEG_INFINITY,
    };

    #[inline]
    pub fn new(min_x: f32, min_y: f32, max_x: f32, max_y: f32) -> Self {
        Self { min_x, min_y, max_x, max_y }
    }

    #[inline]
    pub fn width(&self) -> f32 {
        self.max_x - self.min_x
    }

    #[inline]
    pub fn height(&self) -> f32 {
        self.max_y - self.min_y
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.min_x > self.max_x || self.min_y > self.max_y
    }

    /// Expand this bbox to include a point
    #[inline]
    pub fn expand(&mut self, x: f32, y: f32) {
        self.min_x = self.min_x.min(x);
        self.min_y = self.min_y.min(y);
        self.max_x = self.max_x.max(x);
        self.max_y = self.max_y.max(y);
    }

    /// Merge with another bounding box
    #[inline]
    pub fn union(&self, other: &BoundingBox) -> BoundingBox {
        BoundingBox {
            min_x: self.min_x.min(other.min_x),
            min_y: self.min_y.min(other.min_y),
            max_x: self.max_x.max(other.max_x),
            max_y: self.max_y.max(other.max_y),
        }
    }
}

/// Direction for band computation
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BandDirection {
    Horizontal,
    Vertical,
}

/// A band containing curve indices for efficient rendering
/// 
/// From the Slug paper: "We divide each glyph into a number of equal-width
/// horizontal and vertical bands."
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Band {
    /// Curve indices sorted by max coordinate (for positive ray direction)
    pub curve_indices: Vec<u16>,
    /// Curve indices sorted by min coordinate (for negative ray direction)  
    pub curve_indices_reverse: Vec<u16>,
    /// Split location for choosing ray direction (median of curve centers)
    pub split_location: f32,
}

/// A processed glyph ready for GPU rendering
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessedGlyph {
    /// Glyph ID (index in the font)
    pub glyph_id: u16,
    /// Unicode codepoint (if available)
    pub unicode: Option<u32>,
    /// Horizontal advance width
    pub advance_width: f32,
    /// Left side bearing
    pub left_side_bearing: f32,
    /// All quadratic curves for this glyph
    pub curves: Vec<QuadraticCurve>,
    /// Tight bounding box
    pub bbox: BoundingBox,
    /// Horizontal bands (for Y-axis rays)
    pub horizontal_bands: Vec<Band>,
    /// Vertical bands (for X-axis rays)
    pub vertical_bands: Vec<Band>,
    /// Clipped bounding box vertices (up to 8 points)
    pub clipped_vertices: Vec<Vec2>,
}

impl ProcessedGlyph {
    pub fn is_empty(&self) -> bool {
        self.curves.is_empty()
    }
}

/// Font metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FontMetadata {
    pub family: String,
    pub subfamily: String,
    pub full_name: String,
    pub postscript_name: Option<String>,
    pub version: Option<String>,
    pub units_per_em: u16,
    pub ascender: i16,
    pub descender: i16,
    pub line_gap: i16,
    pub cap_height: Option<i16>,
    pub x_height: Option<i16>,
    pub weight: Option<u16>,
    pub width: Option<u16>,
    pub is_variable: bool,
}

/// Variation axis definition for GPU upload
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VariationAxisDef {
    /// 4-character tag (e.g., "wght", "wdth")
    pub tag: [u8; 4],
    /// Minimum axis value
    pub min_value: f32,
    /// Default axis value
    pub default_value: f32,
    /// Maximum axis value
    pub max_value: f32,
}

/// Variation region (defines where in variation space this applies)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VariationRegionDef {
    /// Peak coordinates for each axis (normalized -1.0 to 1.0)
    pub peak_coords: Vec<f32>,
}

/// Per-glyph variation delta data
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlyphVariationDeltas {
    /// Number of control points in this glyph
    pub point_count: u16,
    /// Delta X values: [point][region] flattened
    pub delta_x: Vec<i16>,
    /// Delta Y values: [point][region] flattened
    pub delta_y: Vec<i16>,
}

/// Complete variation data for GPU-side interpolation
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FontVariationInfo {
    /// Variation axes
    pub axes: Vec<VariationAxisDef>,
    /// Variation regions (for delta application)
    pub regions: Vec<VariationRegionDef>,
    /// Per-glyph delta data (indexed by glyph ID)
    pub glyph_deltas: Vec<Option<GlyphVariationDeltas>>,
}

impl FontVariationInfo {
    pub fn is_variable(&self) -> bool {
        !self.axes.is_empty()
    }
}

/// A fully processed font ready for GPU rendering
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessedFont {
    /// Font metadata
    pub metadata: FontMetadata,
    /// All processed glyphs, indexed by glyph ID
    pub glyphs: Vec<ProcessedGlyph>,
    /// Unicode to glyph ID mapping (for simple lookups without HarfBuzz)
    pub cmap: Vec<(u32, u16)>,
    /// Kerning pairs (glyph1, glyph2) -> adjustment
    pub kerning: Vec<((u16, u16), i16)>,
    /// Variation data for GPU-side interpolation (if variable font)
    #[serde(default)]
    pub variation: FontVariationInfo,
}

/// Statistics about the preprocessing
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProcessingStats {
    pub total_glyphs: usize,
    pub total_curves: usize,
    pub total_bands: usize,
    pub cubics_converted: usize,
    pub processing_time_ms: u64,
    pub input_size_bytes: usize,
    pub output_size_bytes: usize,
    pub compression_ratio: f32,
}
