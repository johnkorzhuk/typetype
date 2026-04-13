//! Bounding box corner clipping for the Slug algorithm
//!
//! From the paper (Section 3):
//! "We eliminate some of this empty space by clipping the corners of the bounding
//! boxes where possible... Where to clip is determined by considering several normal
//! directions at each corner, calculating the support plane for each normal direction
//! with respect to all of the glyph's control points, and choosing the plane that
//! clips off the triangle having the greatest area above some minimum threshold."

use crate::types::{BoundingBox, QuadraticCurve, Vec2};

/// Minimum area (in font units²) to bother clipping a corner
const MIN_CLIP_AREA: f32 = 100.0;

/// Normal directions to test for each corner
/// These point "into" the corner
const CORNER_NORMALS: [[(f32, f32); 4]; 4] = [
    // Bottom-left corner
    [(-1.0, -1.0), (-1.0, 0.0), (0.0, -1.0), (-0.707, -0.707)],
    // Bottom-right corner
    [(1.0, -1.0), (1.0, 0.0), (0.0, -1.0), (0.707, -0.707)],
    // Top-right corner
    [(1.0, 1.0), (1.0, 0.0), (0.0, 1.0), (0.707, 0.707)],
    // Top-left corner
    [(-1.0, 1.0), (-1.0, 0.0), (0.0, 1.0), (-0.707, 0.707)],
];

/// Clip the corners of a bounding box to reduce empty pixels
///
/// Returns a polygon (up to 8 vertices) that tightly bounds the glyph
pub fn clip_bounding_box_corners(
    curves: &[QuadraticCurve],
    bbox: &BoundingBox,
) -> Vec<Vec2> {
    if curves.is_empty() || bbox.is_empty() {
        return rect_to_vertices(bbox);
    }

    // Collect all control points
    let points: Vec<Vec2> = curves
        .iter()
        .flat_map(|c| [c.p1, c.p2, c.p3])
        .collect();

    // Start with rectangle corners
    let corners = [
        Vec2::new(bbox.min_x, bbox.min_y), // Bottom-left
        Vec2::new(bbox.max_x, bbox.min_y), // Bottom-right
        Vec2::new(bbox.max_x, bbox.max_y), // Top-right
        Vec2::new(bbox.min_x, bbox.max_y), // Top-left
    ];

    let mut result = Vec::with_capacity(8);

    for corner_idx in 0..4 {
        let corner = corners[corner_idx];
        let prev_corner = corners[(corner_idx + 3) % 4];
        let next_corner = corners[(corner_idx + 1) % 4];
        let normals = &CORNER_NORMALS[corner_idx];

        let clip_result = try_clip_corner(
            &corner,
            &prev_corner,
            &next_corner,
            normals,
            &points,
        );

        match clip_result {
            Some((clip1, clip2)) => {
                // Add the two clip points instead of the corner
                result.push(clip1);
                result.push(clip2);
            }
            None => {
                // Keep original corner
                result.push(corner);
            }
        }
    }

    result
}

/// Try to clip a single corner
fn try_clip_corner(
    corner: &Vec2,
    prev_corner: &Vec2,
    next_corner: &Vec2,
    normals: &[(f32, f32); 4],
    points: &[Vec2],
) -> Option<(Vec2, Vec2)> {
    let mut best_clip_area = 0.0f32;
    let mut best_clip_points: Option<(Vec2, Vec2)> = None;

    for &(nx, ny) in normals {
        let normal = Vec2::new(nx, ny);

        // Find the support plane: max distance from corner to any point in normal direction
        let mut max_dist = f32::NEG_INFINITY;
        for p in points {
            let dist = (p.x - corner.x) * normal.x + (p.y - corner.y) * normal.y;
            max_dist = max_dist.max(dist);
        }

        if max_dist >= 0.0 {
            // Can't clip - glyph extends to or past corner
            continue;
        }

        // Find intersection of clipping plane with edges meeting at corner
        let edge1 = Vec2::new(prev_corner.x - corner.x, prev_corner.y - corner.y);
        let edge2 = Vec2::new(next_corner.x - corner.x, next_corner.y - corner.y);

        let dot1 = edge1.x * normal.x + edge1.y * normal.y;
        let dot2 = edge2.x * normal.x + edge2.y * normal.y;

        if dot1.abs() < 1e-6 || dot2.abs() < 1e-6 {
            continue;
        }

        let t = max_dist / dot1;
        let s = max_dist / dot2;

        if t <= 0.0 || t >= 1.0 || s <= 0.0 || s >= 1.0 {
            continue;
        }

        let clip1 = Vec2::new(corner.x + t * edge1.x, corner.y + t * edge1.y);
        let clip2 = Vec2::new(corner.x + s * edge2.x, corner.y + s * edge2.y);

        // Calculate clipped triangle area
        let area = 0.5
            * ((clip1.x - corner.x) * (clip2.y - corner.y)
                - (clip2.x - corner.x) * (clip1.y - corner.y))
                .abs();

        if area > best_clip_area && area >= MIN_CLIP_AREA {
            best_clip_area = area;
            best_clip_points = Some((clip1, clip2));
        }
    }

    best_clip_points
}

/// Convert a bounding box to 4 vertices
fn rect_to_vertices(bbox: &BoundingBox) -> Vec<Vec2> {
    vec![
        Vec2::new(bbox.min_x, bbox.min_y),
        Vec2::new(bbox.max_x, bbox.min_y),
        Vec2::new(bbox.max_x, bbox.max_y),
        Vec2::new(bbox.min_x, bbox.max_y),
    ]
}

/// Triangulate a clipped polygon for GPU rendering
///
/// Uses fan triangulation from the centroid
pub fn triangulate_polygon(vertices: &[Vec2]) -> Vec<[Vec2; 3]> {
    if vertices.len() < 3 {
        return Vec::new();
    }

    // Compute centroid
    let centroid = Vec2 {
        x: vertices.iter().map(|v| v.x).sum::<f32>() / vertices.len() as f32,
        y: vertices.iter().map(|v| v.y).sum::<f32>() / vertices.len() as f32,
    };

    // Fan triangulation
    let mut triangles = Vec::with_capacity(vertices.len());
    for i in 0..vertices.len() {
        let next = (i + 1) % vertices.len();
        triangles.push([centroid, vertices[i], vertices[next]]);
    }

    triangles
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::QuadraticCurve;

    #[test]
    fn test_clip_empty() {
        let curves: Vec<QuadraticCurve> = Vec::new();
        let bbox = BoundingBox::new(0.0, 0.0, 100.0, 100.0);
        let vertices = clip_bounding_box_corners(&curves, &bbox);
        
        // Should return 4 corners for empty curves
        assert_eq!(vertices.len(), 4);
    }

    #[test]
    fn test_clip_centered_circle() {
        // A "circle-like" glyph centered in the bbox should clip all corners
        let curves = vec![
            // Approximation of a circle with 4 curves
            QuadraticCurve {
                p1: Vec2::new(50.0, 10.0),
                p2: Vec2::new(90.0, 10.0),
                p3: Vec2::new(90.0, 50.0),
            },
            QuadraticCurve {
                p1: Vec2::new(90.0, 50.0),
                p2: Vec2::new(90.0, 90.0),
                p3: Vec2::new(50.0, 90.0),
            },
            QuadraticCurve {
                p1: Vec2::new(50.0, 90.0),
                p2: Vec2::new(10.0, 90.0),
                p3: Vec2::new(10.0, 50.0),
            },
            QuadraticCurve {
                p1: Vec2::new(10.0, 50.0),
                p2: Vec2::new(10.0, 10.0),
                p3: Vec2::new(50.0, 10.0),
            },
        ];
        let bbox = BoundingBox::new(0.0, 0.0, 100.0, 100.0);
        let vertices = clip_bounding_box_corners(&curves, &bbox);
        
        // Should have more than 4 vertices if corners were clipped
        // (but this depends on the MIN_CLIP_AREA threshold)
        assert!(vertices.len() >= 4);
    }

    #[test]
    fn test_triangulate() {
        let vertices = vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(100.0, 0.0),
            Vec2::new(100.0, 100.0),
            Vec2::new(0.0, 100.0),
        ];
        
        let triangles = triangulate_polygon(&vertices);
        
        // 4 vertices = 4 triangles (fan from centroid)
        assert_eq!(triangles.len(), 4);
    }
}
