//! Curve processing utilities
//!
//! Handles:
//! - Cubic to quadratic Bézier conversion
//! - Bounding box computation with extrema finding
//! - Curve extraction from font glyphs

use crate::types::{BoundingBox, QuadraticCurve, Vec2};

/// Maximum recursion depth for cubic subdivision
const MAX_SUBDIVISION_DEPTH: u32 = 10;

/// Default tolerance for cubic to quadratic conversion (in font units)
const DEFAULT_TOLERANCE: f32 = 1.0;

/// Convert a cubic Bézier to one or more quadratic Béziers
///
/// Uses recursive subdivision until the error is below the tolerance.
/// This is based on the midpoint approximation method.
pub fn cubic_to_quadratics(
    p0: Vec2,
    p1: Vec2,
    p2: Vec2,
    p3: Vec2,
    tolerance: f32,
) -> Vec<QuadraticCurve> {
    let mut result = Vec::new();
    cubic_to_quadratics_recursive(p0, p1, p2, p3, tolerance, 0, &mut result);
    result
}

fn cubic_to_quadratics_recursive(
    p0: Vec2,
    p1: Vec2,
    p2: Vec2,
    p3: Vec2,
    tolerance: f32,
    depth: u32,
    result: &mut Vec<QuadraticCurve>,
) {
    // Calculate the midpoint of the cubic at t=0.5
    let cubic_mid = Vec2 {
        x: 0.125 * (p0.x + 3.0 * p1.x + 3.0 * p2.x + p3.x),
        y: 0.125 * (p0.y + 3.0 * p1.y + 3.0 * p2.y + p3.y),
    };

    // Best-fit quadratic control point
    // This minimizes the maximum distance between cubic and quadratic
    let quad_control = Vec2 {
        x: 0.25 * (-p0.x + 3.0 * p1.x + 3.0 * p2.x - p3.x),
        y: 0.25 * (-p0.y + 3.0 * p1.y + 3.0 * p2.y - p3.y),
    };

    // Quadratic midpoint at t=0.5
    let quad_mid = Vec2 {
        x: 0.25 * (p0.x + 2.0 * quad_control.x + p3.x),
        y: 0.25 * (p0.y + 2.0 * quad_control.y + p3.y),
    };

    // Error is distance between midpoints
    let error_sq = cubic_mid.distance_squared(&quad_mid);

    if error_sq <= tolerance * tolerance || depth >= MAX_SUBDIVISION_DEPTH {
        // Good enough, or max depth reached
        result.push(QuadraticCurve {
            p1: p0,
            p2: quad_control,
            p3: p3,
        });
        return;
    }

    // Subdivide cubic at t=0.5 using de Casteljau
    let p01 = p0.lerp(&p1, 0.5);
    let p12 = p1.lerp(&p2, 0.5);
    let p23 = p2.lerp(&p3, 0.5);
    let p012 = p01.lerp(&p12, 0.5);
    let p123 = p12.lerp(&p23, 0.5);
    let p0123 = p012.lerp(&p123, 0.5);

    // Recursively convert both halves
    cubic_to_quadratics_recursive(p0, p01, p012, p0123, tolerance, depth + 1, result);
    cubic_to_quadratics_recursive(p0123, p123, p23, p3, tolerance, depth + 1, result);
}

/// Compute the tight bounding box of a quadratic Bézier curve
///
/// This finds the actual extrema of the curve, not just the control point bounds.
pub fn curve_bounding_box(curve: &QuadraticCurve) -> BoundingBox {
    let mut bbox = BoundingBox {
        min_x: curve.p1.x.min(curve.p3.x),
        min_y: curve.p1.y.min(curve.p3.y),
        max_x: curve.p1.x.max(curve.p3.x),
        max_y: curve.p1.y.max(curve.p3.y),
    };

    // Find extrema where derivative = 0
    // For quadratic: B'(t) = 2(1-t)(P2-P1) + 2t(P3-P2)
    // Setting to 0: t = (P1 - P2) / (P1 - 2*P2 + P3)

    // X extrema
    let denom_x = curve.p1.x - 2.0 * curve.p2.x + curve.p3.x;
    if denom_x.abs() > 1e-6 {
        let t_x = (curve.p1.x - curve.p2.x) / denom_x;
        if t_x > 0.0 && t_x < 1.0 {
            let x = curve.eval(t_x).x;
            bbox.min_x = bbox.min_x.min(x);
            bbox.max_x = bbox.max_x.max(x);
        }
    }

    // Y extrema
    let denom_y = curve.p1.y - 2.0 * curve.p2.y + curve.p3.y;
    if denom_y.abs() > 1e-6 {
        let t_y = (curve.p1.y - curve.p2.y) / denom_y;
        if t_y > 0.0 && t_y < 1.0 {
            let y = curve.eval(t_y).y;
            bbox.min_y = bbox.min_y.min(y);
            bbox.max_y = bbox.max_y.max(y);
        }
    }

    bbox
}

/// Compute bounding box for a set of curves
pub fn curves_bounding_box(curves: &[QuadraticCurve]) -> BoundingBox {
    if curves.is_empty() {
        return BoundingBox::EMPTY;
    }

    let mut bbox = curve_bounding_box(&curves[0]);
    for curve in &curves[1..] {
        bbox = bbox.union(&curve_bounding_box(curve));
    }
    bbox
}

/// Outline builder that collects curves from ttf-parser
pub struct CurveExtractor {
    pub curves: Vec<QuadraticCurve>,
    current: Vec2,
    start: Vec2,
    tolerance: f32,
    pub cubics_converted: usize,
}

impl CurveExtractor {
    pub fn new() -> Self {
        Self::with_tolerance(DEFAULT_TOLERANCE)
    }

    pub fn with_tolerance(tolerance: f32) -> Self {
        Self {
            curves: Vec::new(),
            current: Vec2::ZERO,
            start: Vec2::ZERO,
            tolerance,
            cubics_converted: 0,
        }
    }

    pub fn clear(&mut self) {
        self.curves.clear();
        self.current = Vec2::ZERO;
        self.start = Vec2::ZERO;
        self.cubics_converted = 0;
    }
}

impl Default for CurveExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl ttf_parser::OutlineBuilder for CurveExtractor {
    fn move_to(&mut self, x: f32, y: f32) {
        self.current = Vec2::new(x, y);
        self.start = self.current;
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let end = Vec2::new(x, y);
        // Convert line to degenerate quadratic with control point at midpoint
        let mid = self.current.lerp(&end, 0.5);
        self.curves.push(QuadraticCurve {
            p1: self.current,
            p2: mid,
            p3: end,
        });
        self.current = end;
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        // Native quadratic - add directly
        self.curves.push(QuadraticCurve {
            p1: self.current,
            p2: Vec2::new(x1, y1),
            p3: Vec2::new(x, y),
        });
        self.current = Vec2::new(x, y);
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        // Cubic Bézier - convert to quadratics
        let quads = cubic_to_quadratics(
            self.current,
            Vec2::new(x1, y1),
            Vec2::new(x2, y2),
            Vec2::new(x, y),
            self.tolerance,
        );
        self.cubics_converted += 1;
        self.curves.extend(quads);
        self.current = Vec2::new(x, y);
    }

    fn close(&mut self) {
        // Close path - add line back to start if needed
        // Use a very small threshold (effectively always close) to ensure
        // curve counts are deterministic regardless of variation axis values
        let dx = self.current.x - self.start.x;
        let dy = self.current.y - self.start.y;
        if dx.abs() > 0.0001 || dy.abs() > 0.0001 {
            self.line_to(self.start.x, self.start.y);
        }
        self.current = self.start;
    }
}

/// Outline builder that collects raw points (for variation delta extraction)
pub struct OutlineExtractor {
    /// All points extracted from the outline (on-curve and control points)
    points: Vec<Vec2>,
    current: Vec2,
    start: Vec2,
}

impl OutlineExtractor {
    pub fn new() -> Self {
        Self {
            points: Vec::new(),
            current: Vec2::ZERO,
            start: Vec2::ZERO,
        }
    }

    /// Consume the extractor and return the collected points
    pub fn into_points(self) -> Vec<Vec2> {
        self.points
    }
}

impl Default for OutlineExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl ttf_parser::OutlineBuilder for OutlineExtractor {
    fn move_to(&mut self, x: f32, y: f32) {
        self.current = Vec2::new(x, y);
        self.start = self.current;
        self.points.push(self.current);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let end = Vec2::new(x, y);
        self.points.push(end);
        self.current = end;
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        // Add control point and end point
        self.points.push(Vec2::new(x1, y1));
        self.points.push(Vec2::new(x, y));
        self.current = Vec2::new(x, y);
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        // Add both control points and end point
        self.points.push(Vec2::new(x1, y1));
        self.points.push(Vec2::new(x2, y2));
        self.points.push(Vec2::new(x, y));
        self.current = Vec2::new(x, y);
    }

    fn close(&mut self) {
        // Closing doesn't add points - the start point is already recorded
        self.current = self.start;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ttf_parser::OutlineBuilder;

    #[test]
    fn test_cubic_to_quadratic_straight_line() {
        // A cubic that's essentially a straight line
        let p0 = Vec2::new(0.0, 0.0);
        let p1 = Vec2::new(33.0, 0.0);
        let p2 = Vec2::new(66.0, 0.0);
        let p3 = Vec2::new(100.0, 0.0);

        let quads = cubic_to_quadratics(p0, p1, p2, p3, 1.0);

        // Should produce a small number of quadratics
        assert!(quads.len() <= 2);
        
        // First should start at p0
        assert!((quads[0].p1.x - 0.0).abs() < 0.01);
        
        // Last should end at p3
        let last = quads.last().unwrap();
        assert!((last.p3.x - 100.0).abs() < 0.01);
    }

    #[test]
    fn test_curve_bounding_box_with_extremum() {
        // A curve that bulges above its endpoints
        let curve = QuadraticCurve {
            p1: Vec2::new(0.0, 0.0),
            p2: Vec2::new(50.0, 100.0), // Control point above
            p3: Vec2::new(100.0, 0.0),
        };

        let bbox = curve_bounding_box(&curve);

        assert_eq!(bbox.min_x, 0.0);
        assert_eq!(bbox.max_x, 100.0);
        assert_eq!(bbox.min_y, 0.0);
        // Max Y should be at t=0.5: (1-0.5)²*0 + 2*0.5*0.5*100 + 0.5²*0 = 50
        assert!((bbox.max_y - 50.0).abs() < 0.01);
    }

    #[test]
    fn test_curve_extractor() {
        let mut extractor = CurveExtractor::new();
        
        // Simple triangle
        extractor.move_to(0.0, 0.0);
        extractor.line_to(100.0, 0.0);
        extractor.line_to(50.0, 100.0);
        extractor.close();

        // Should have 3 curves (3 lines)
        assert_eq!(extractor.curves.len(), 3);
    }
}
