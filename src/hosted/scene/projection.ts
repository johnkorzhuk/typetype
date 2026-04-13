/**
 * 3D Projection Math
 *
 * Shared projection functions for transforming world coordinates to screen space.
 * Used by both visual rendering (text-box-overlay) and hit testing.
 *
 * Key design: One source of truth for projection = hitbox always matches visual.
 */

import type { Bounds } from "./types";

// =============================================================================
// Types
// =============================================================================

export interface Point2D {
  x: number;
  y: number;
}

export interface ProjectedCorners {
  nw: Point2D;
  ne: Point2D;
  se: Point2D;
  sw: Point2D;
}

// =============================================================================
// Projection Functions
// =============================================================================

/**
 * Project a world-space point through 3D rotation and perspective to screen space.
 * This matches the shader's transformation exactly.
 */
export function projectPoint(
  worldX: number,
  worldY: number,
  centerX: number,
  centerY: number,
  rotationZ: number,
  rotationX: number,
  rotationY: number,
  perspectiveDistance: number,
  zoom: number,
  panX: number,
  panY: number,
  dpr: number,
  scaleX: number = 1,
  scaleY: number = 1
): Point2D {
  // 0. Apply scale (flip) around center - matches shader lines 179-182
  // flipped_pos = world_pos * scale + center * (1 - scale)
  const scaledX = worldX * scaleX + centerX * (1 - scaleX);
  const scaledY = worldY * scaleY + centerY * (1 - scaleY);

  // 1. Translate to origin (relative to node center)
  let x = scaledX - centerX;
  let y = scaledY - centerY;
  let z = 0;

  // 2. Apply rotations in shader order: Z, then X, then Y

  // Rotate around Z axis
  if (rotationZ !== 0) {
    const cosZ = Math.cos(rotationZ);
    const sinZ = Math.sin(rotationZ);
    const newX = x * cosZ - y * sinZ;
    const newY = x * sinZ + y * cosZ;
    x = newX;
    y = newY;
  }

  // Rotate around X axis (pitch)
  if (rotationX !== 0) {
    const cosX = Math.cos(rotationX);
    const sinX = Math.sin(rotationX);
    const newY = y * cosX - z * sinX;
    const newZ = y * sinX + z * cosX;
    y = newY;
    z = newZ;
  }

  // Rotate around Y axis (yaw)
  if (rotationY !== 0) {
    const cosY = Math.cos(rotationY);
    const sinY = Math.sin(rotationY);
    const newX = x * cosY + z * sinY;
    const newZ = -x * sinY + z * cosY;
    x = newX;
    z = newZ;
  }

  // 3. Apply perspective projection
  // Clamp z to prevent objects from going behind the camera (matches shader)
  const clampedZ = Math.max(z, -perspectiveDistance * 0.9);
  const perspectiveScale = perspectiveDistance / (perspectiveDistance + clampedZ);
  x *= perspectiveScale;
  y *= perspectiveScale;

  // 4. Translate back to world position
  x += centerX;
  y += centerY;

  // 5. Convert to screen (CSS) coordinates
  return {
    x: (x + panX) * zoom / dpr,
    y: (y + panY) * zoom / dpr,
  };
}

/**
 * Get the 4 corners of the bounding box projected to screen space
 */
export function getProjectedCorners(
  bounds: Bounds,
  rotationZ: number,
  rotationX: number,
  rotationY: number,
  perspectiveDistance: number,
  zoom: number,
  pan: { x: number; y: number },
  dpr: number,
  rotationOrigin?: { x: number; y: number } | null,
  scale: { x: number; y: number } = { x: 1, y: 1 }
): ProjectedCorners {
  // Use rotation origin if provided, otherwise use bounds center
  const centerX = rotationOrigin?.x ?? (bounds.x + bounds.width / 2);
  const centerY = rotationOrigin?.y ?? (bounds.y + bounds.height / 2);

  const project = (wx: number, wy: number) =>
    projectPoint(
      wx, wy,
      centerX, centerY,
      rotationZ, rotationX, rotationY,
      perspectiveDistance,
      zoom, pan.x, pan.y, dpr,
      scale.x, scale.y
    );

  return {
    nw: project(bounds.x, bounds.y),
    ne: project(bounds.x + bounds.width, bounds.y),
    se: project(bounds.x + bounds.width, bounds.y + bounds.height),
    sw: project(bounds.x, bounds.y + bounds.height),
  };
}

/**
 * Get edge midpoints from corners
 */
export function getEdgeMidpoints(corners: ProjectedCorners): {
  top: Point2D;
  bottom: Point2D;
  left: Point2D;
  right: Point2D;
} {
  return {
    top: { x: (corners.nw.x + corners.ne.x) / 2, y: (corners.nw.y + corners.ne.y) / 2 },
    bottom: { x: (corners.sw.x + corners.se.x) / 2, y: (corners.sw.y + corners.se.y) / 2 },
    left: { x: (corners.nw.x + corners.sw.x) / 2, y: (corners.nw.y + corners.sw.y) / 2 },
    right: { x: (corners.ne.x + corners.se.x) / 2, y: (corners.ne.y + corners.se.y) / 2 },
  };
}

/**
 * Get the axis-aligned bounding rect of projected corners
 */
export function getProjectedBoundingRect(corners: ProjectedCorners): {
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  centerX: number;
  centerY: number;
} {
  const xs = [corners.nw.x, corners.ne.x, corners.se.x, corners.sw.x];
  const ys = [corners.nw.y, corners.ne.y, corners.se.y, corners.sw.y];
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);
  return { minX, maxX, minY, maxY, centerX: (minX + maxX) / 2, centerY: (minY + maxY) / 2 };
}

// =============================================================================
// Hit Testing
// =============================================================================

/**
 * Check if a point is inside a convex polygon (4 corners).
 * Uses the cross-product method for robustness.
 */
export function pointInPolygon(x: number, y: number, corners: ProjectedCorners): boolean {
  const points = [corners.nw, corners.ne, corners.se, corners.sw];

  // Check if point is on the same side of all edges
  let sign: number | null = null;

  for (let i = 0; i < 4; i++) {
    const p1 = points[i]!;
    const p2 = points[(i + 1) % 4]!;

    // Cross product of edge vector and point vector
    const cross = (p2.x - p1.x) * (y - p1.y) - (p2.y - p1.y) * (x - p1.x);

    if (cross !== 0) {
      const currentSign = cross > 0 ? 1 : -1;
      if (sign === null) {
        sign = currentSign;
      } else if (sign !== currentSign) {
        return false; // Point is on different side of an edge
      }
    }
  }

  return true;
}
