//! Band computation for the Slug algorithm
//!
//! From the paper (Section 3):
//! "We divide each glyph into a number of equal-width horizontal and vertical bands.
//! The number of bands is proportional to the total number of Bézier curves composing
//! the glyph's outline up to a limit of 16 in each direction."
//!
//! Bands enable early-out optimizations during rendering by only testing curves
//! that actually intersect the current pixel's band.

use crate::curves::curve_bounding_box;
use crate::types::{Band, BandDirection, BoundingBox, QuadraticCurve};

/// Maximum number of bands in each direction
const MAX_BANDS: usize = 16;

/// Minimum number of curves to trigger band creation
const MIN_CURVES_FOR_BANDS: usize = 2;

/// Computes bands for a set of curves
///
/// # Arguments
/// * `curves` - The curves to organize into bands
/// * `bbox` - The bounding box of all curves
/// * `direction` - Whether to create horizontal or vertical bands
///
/// # Returns
/// A vector of bands, each containing sorted curve indices
pub fn compute_bands(
    curves: &[QuadraticCurve],
    bbox: &BoundingBox,
    direction: BandDirection,
) -> Vec<Band> {
    if curves.len() < MIN_CURVES_FOR_BANDS || bbox.is_empty() {
        return Vec::new();
    }

    // Number of bands: proportional to sqrt(curve_count), max 16
    let band_count = (curves.len() as f32).sqrt().ceil() as usize;
    let band_count = band_count.clamp(1, MAX_BANDS);

    // Band range based on direction
    let (range_min, range_max) = match direction {
        BandDirection::Horizontal => (bbox.min_y, bbox.max_y),
        BandDirection::Vertical => (bbox.min_x, bbox.max_x),
    };

    let band_width = (range_max - range_min) / band_count as f32;
    if band_width <= 0.0 {
        return Vec::new();
    }

    let mut bands = Vec::with_capacity(band_count);

    // Precompute curve bounding boxes and perpendicular extents
    let curve_extents: Vec<CurveExtent> = curves
        .iter()
        .enumerate()
        .map(|(idx, curve)| {
            let cb = curve_bounding_box(curve);
            let (band_min, band_max, perp_min, perp_max) = match direction {
                BandDirection::Horizontal => (cb.min_y, cb.max_y, cb.min_x, cb.max_x),
                BandDirection::Vertical => (cb.min_x, cb.max_x, cb.min_y, cb.max_y),
            };
            CurveExtent {
                index: idx as u16,
                band_min,
                band_max,
                perp_min,
                perp_max,
            }
        })
        .collect();

    for band_idx in 0..band_count {
        let band_min = range_min + band_idx as f32 * band_width;
        let band_max = range_min + (band_idx + 1) as f32 * band_width;

        // Find curves that intersect this band
        let intersecting: Vec<&CurveExtent> = curve_extents
            .iter()
            .filter(|ce| ce.band_max >= band_min && ce.band_min <= band_max)
            .collect();

        if intersecting.is_empty() {
            bands.push(Band {
                curve_indices: Vec::new(),
                curve_indices_reverse: Vec::new(),
                split_location: (band_min + band_max) / 2.0,
            });
            continue;
        }

        // Sort by max perpendicular coord descending (for positive ray early-out)
        let mut sorted_by_max: Vec<u16> = intersecting.iter().map(|ce| ce.index).collect();
        sorted_by_max.sort_by(|&a, &b| {
            let ext_a = &curve_extents[a as usize];
            let ext_b = &curve_extents[b as usize];
            ext_b
                .perp_max
                .partial_cmp(&ext_a.perp_max)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Sort by min perpendicular coord ascending (for negative ray early-out)
        let mut sorted_by_min: Vec<u16> = intersecting.iter().map(|ce| ce.index).collect();
        sorted_by_min.sort_by(|&a, &b| {
            let ext_a = &curve_extents[a as usize];
            let ext_b = &curve_extents[b as usize];
            ext_a
                .perp_min
                .partial_cmp(&ext_b.perp_min)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Compute split location (median of curve centers)
        // This determines whether to shoot rays in + or - direction
        let split_location = compute_split_location(&intersecting);

        bands.push(Band {
            curve_indices: sorted_by_max,
            curve_indices_reverse: sorted_by_min,
            split_location,
        });
    }

    bands
}

/// Helper struct for tracking curve extents
struct CurveExtent {
    index: u16,
    band_min: f32,  // Min coord in band direction
    band_max: f32,  // Max coord in band direction
    perp_min: f32,  // Min coord perpendicular to band
    perp_max: f32,  // Max coord perpendicular to band
}

/// Compute the split location for a band
///
/// From the paper: "split each band into two parts at a location roughly
/// corresponding to the median position of the Bézier curves in that band"
fn compute_split_location(curves: &[&CurveExtent]) -> f32 {
    if curves.is_empty() {
        return 0.0;
    }

    // Compute center of each curve (in perpendicular direction)
    let mut centers: Vec<f32> = curves
        .iter()
        .map(|ce| (ce.perp_min + ce.perp_max) / 2.0)
        .collect();

    // Find median
    centers.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    centers[centers.len() / 2]
}

/// Estimates the optimal number of bands for a glyph
pub fn estimate_band_count(curve_count: usize) -> usize {
    if curve_count < MIN_CURVES_FOR_BANDS {
        return 0;
    }
    ((curve_count as f32).sqrt().ceil() as usize).clamp(1, MAX_BANDS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Vec2;

    fn make_test_curve(x1: f32, y1: f32, x2: f32, y2: f32) -> QuadraticCurve {
        QuadraticCurve {
            p1: Vec2::new(x1, y1),
            p2: Vec2::new((x1 + x2) / 2.0, (y1 + y2) / 2.0),
            p3: Vec2::new(x2, y2),
        }
    }

    #[test]
    fn test_compute_bands_empty() {
        let curves: Vec<QuadraticCurve> = Vec::new();
        let bbox = BoundingBox::EMPTY;
        let bands = compute_bands(&curves, &bbox, BandDirection::Horizontal);
        assert!(bands.is_empty());
    }

    #[test]
    fn test_compute_bands_simple() {
        let curves = vec![
            make_test_curve(0.0, 0.0, 100.0, 50.0),
            make_test_curve(0.0, 50.0, 100.0, 100.0),
            make_test_curve(50.0, 0.0, 50.0, 100.0),
            make_test_curve(0.0, 25.0, 100.0, 75.0),
        ];
        let bbox = BoundingBox::new(0.0, 0.0, 100.0, 100.0);

        let h_bands = compute_bands(&curves, &bbox, BandDirection::Horizontal);
        let v_bands = compute_bands(&curves, &bbox, BandDirection::Vertical);

        // Should have created some bands
        assert!(!h_bands.is_empty());
        assert!(!v_bands.is_empty());

        // Each band should have curves
        for band in &h_bands {
            // Not all bands need curves, but indices should be valid
            for &idx in &band.curve_indices {
                assert!((idx as usize) < curves.len());
            }
        }
    }

    #[test]
    fn test_estimate_band_count() {
        assert_eq!(estimate_band_count(0), 0);
        assert_eq!(estimate_band_count(1), 0);
        assert_eq!(estimate_band_count(4), 2);
        assert_eq!(estimate_band_count(16), 4);
        assert_eq!(estimate_band_count(256), 16);
        assert_eq!(estimate_band_count(1000), 16); // Capped at MAX_BANDS
    }
}
