/**
 * Hit Testing for Scene Nodes
 *
 * Functions for detecting which scene nodes are under a point or within a rectangle.
 * Used for selection, hover detection, and drag operations.
 *
 * Key design: Uses same projection as visual rendering, so hitbox = visual box.
 */

import { sceneNodeStore } from "./scene-node-store";
import { designStore } from "./design-store";
import { type AnySceneNode, type Bounds, boundsIntersect } from "./types";
import { getProjectedCorners, pointInPolygon } from "./projection";

// =============================================================================
// Coordinate Conversion
// =============================================================================

/**
 * Convert screen coordinates to world coordinates
 */
export function screenToWorld(
  screenX: number,
  screenY: number,
  zoom: number,
  pan: { x: number; y: number },
  dpr: number
): { x: number; y: number } {
  return {
    x: (screenX * dpr) / zoom - pan.x,
    y: (screenY * dpr) / zoom - pan.y,
  };
}

/**
 * Convert world coordinates to screen coordinates
 */
export function worldToScreen(
  worldX: number,
  worldY: number,
  zoom: number,
  pan: { x: number; y: number },
  dpr: number
): { x: number; y: number } {
  return {
    x: ((worldX + pan.x) * zoom) / dpr,
    y: ((worldY + pan.y) * zoom) / dpr,
  };
}

/**
 * Convert screen delta to world delta
 */
export function screenDeltaToWorld(
  deltaX: number,
  deltaY: number,
  zoom: number,
  dpr: number
): { x: number; y: number } {
  return {
    x: (deltaX * dpr) / zoom,
    y: (deltaY * dpr) / zoom,
  };
}

// =============================================================================
// Projection-Based Hit Testing
// =============================================================================

/**
 * Check if a screen point is inside a node's projected bounds.
 * Uses same projection as visual rendering for exact match.
 */
function hitTestNode(
  screenX: number,
  screenY: number,
  node: AnySceneNode,
  zoom: number,
  pan: { x: number; y: number },
  dpr: number,
  perspectiveDistance: number,
): boolean {
  const { rotationX, rotationY, rotationOrigin } = designStore.state;

  const corners = getProjectedCorners(
    node.bounds,
    node.rotation,
    rotationX,
    rotationY,
    perspectiveDistance,
    zoom,
    pan,
    dpr,
    rotationOrigin,
    { x: node.scaleX, y: node.scaleY }
  );

  return pointInPolygon(screenX, screenY, corners);
}

// =============================================================================
// Point Hit Testing
// =============================================================================

/**
 * Find the topmost node at a screen position.
 * Iterates z-order from top to bottom (front to back).
 *
 * @param screenX Screen X coordinate (CSS pixels relative to canvas)
 * @param screenY Screen Y coordinate (CSS pixels relative to canvas)
 * @param zoom Current zoom level
 * @param pan Current pan offset
 * @param dpr Device pixel ratio
 * @returns The topmost node at the position, or null if none
 */
export function hitTestPoint(
  screenX: number,
  screenY: number,
  zoom: number,
  pan: { x: number; y: number },
  dpr: number,
  perspectiveDistance: number,
): AnySceneNode | null {
  const state = sceneNodeStore.state;

  // Iterate from top (end of array) to bottom (front to back for hit testing)
  for (let i = state.zOrder.length - 1; i >= 0; i--) {
    const id = state.zOrder[i];
    if (!id) continue;

    const node = state.nodes.get(id);
    if (!node || !node.visible || node.locked) continue;

    // Use projection-based hit testing (matches visual rendering)
    if (hitTestNode(screenX, screenY, node, zoom, pan, dpr, perspectiveDistance)) {
      return node;
    }
  }

  return null;
}

/**
 * Find all nodes at a screen position (for detecting overlaps).
 * Returns nodes from front to back.
 */
export function hitTestPointAll(
  screenX: number,
  screenY: number,
  zoom: number,
  pan: { x: number; y: number },
  dpr: number,
  perspectiveDistance: number,
): AnySceneNode[] {
  const state = sceneNodeStore.state;
  const results: AnySceneNode[] = [];

  // Iterate from top (end of array) to bottom
  for (let i = state.zOrder.length - 1; i >= 0; i--) {
    const id = state.zOrder[i];
    if (!id) continue;

    const node = state.nodes.get(id);
    if (!node || !node.visible) continue;

    // Use projection-based hit testing (matches visual rendering)
    if (hitTestNode(screenX, screenY, node, zoom, pan, dpr, perspectiveDistance)) {
      results.push(node);
    }
  }

  return results;
}

// =============================================================================
// Rectangle Hit Testing (Marquee Selection)
// =============================================================================

/**
 * Find all nodes intersecting a screen rectangle (for marquee selection).
 * Handles negative width/height (dragging up-left).
 *
 * Note: This uses axis-aligned bounds intersection for simplicity.
 * For rotated nodes, this may select nodes whose AABB intersects even if
 * the rotated bounds don't. This is acceptable for marquee selection UX.
 *
 * @param screenX1 First corner X (CSS pixels)
 * @param screenY1 First corner Y (CSS pixels)
 * @param screenX2 Second corner X (CSS pixels)
 * @param screenY2 Second corner Y (CSS pixels)
 * @param zoom Current zoom level
 * @param pan Current pan offset
 * @param dpr Device pixel ratio
 * @returns All nodes whose bounds intersect the rectangle
 */
export function hitTestRect(
  screenX1: number,
  screenY1: number,
  screenX2: number,
  screenY2: number,
  zoom: number,
  pan: { x: number; y: number },
  dpr: number
): AnySceneNode[] {
  const state = sceneNodeStore.state;
  const results: AnySceneNode[] = [];

  // Convert screen rect corners to world coordinates
  const world1 = screenToWorld(screenX1, screenY1, zoom, pan, dpr);
  const world2 = screenToWorld(screenX2, screenY2, zoom, pan, dpr);

  // Normalize to ensure min/max (handle drag in any direction)
  const selectionBounds: Bounds = {
    x: Math.min(world1.x, world2.x),
    y: Math.min(world1.y, world2.y),
    width: Math.abs(world2.x - world1.x),
    height: Math.abs(world2.y - world1.y),
  };

  for (const [, node] of state.nodes) {
    if (!node.visible || node.locked) continue;

    // Use node bounds directly (stored in visual space)
    if (boundsIntersect(selectionBounds, node.bounds)) {
      results.push(node);
    }
  }

  return results;
}

/**
 * Find all nodes fully contained within a screen rectangle.
 * Stricter than hitTestRect - nodes must be entirely inside.
 */
export function hitTestRectContained(
  screenX1: number,
  screenY1: number,
  screenX2: number,
  screenY2: number,
  zoom: number,
  pan: { x: number; y: number },
  dpr: number
): AnySceneNode[] {
  const state = sceneNodeStore.state;
  const results: AnySceneNode[] = [];

  // Convert screen rect corners to world coordinates
  const world1 = screenToWorld(screenX1, screenY1, zoom, pan, dpr);
  const world2 = screenToWorld(screenX2, screenY2, zoom, pan, dpr);

  // Normalize to ensure min/max
  const minX = Math.min(world1.x, world2.x);
  const minY = Math.min(world1.y, world2.y);
  const maxX = Math.max(world1.x, world2.x);
  const maxY = Math.max(world1.y, world2.y);

  for (const [, node] of state.nodes) {
    if (!node.visible || node.locked) continue;

    // Use node bounds directly (stored in visual space)
    const b = node.bounds;
    // Check if node is fully contained
    if (
      b.x >= minX &&
      b.y >= minY &&
      b.x + b.width <= maxX &&
      b.y + b.height <= maxY
    ) {
      results.push(node);
    }
  }

  return results;
}

// =============================================================================
// Selection Helpers
// =============================================================================

/**
 * Check if a screen point is inside the current selection bounds.
 * Useful for determining if a click should start a move or a new selection.
 */
export function isPointInSelection(
  screenX: number,
  screenY: number,
  zoom: number,
  pan: { x: number; y: number },
  dpr: number,
  perspectiveDistance: number,
): boolean {
  const state = sceneNodeStore.state;
  if (state.selectedIds.size === 0) return false;

  // Check each selected node using projection-based hit testing
  for (const id of state.selectedIds) {
    const node = state.nodes.get(id);
    if (node && hitTestNode(screenX, screenY, node, zoom, pan, dpr, perspectiveDistance)) {
      return true;
    }
  }

  return false;
}

/**
 * Check if a screen point is on a selected node (for move drag detection).
 * Returns the node if found, null otherwise.
 */
export function getSelectedNodeAtPoint(
  screenX: number,
  screenY: number,
  zoom: number,
  pan: { x: number; y: number },
  dpr: number,
  perspectiveDistance: number,
): AnySceneNode | null {
  const state = sceneNodeStore.state;
  if (state.selectedIds.size === 0) return null;

  // Check selected nodes only (in z-order, front to back)
  for (let i = state.zOrder.length - 1; i >= 0; i--) {
    const id = state.zOrder[i];
    if (!id || !state.selectedIds.has(id)) continue;

    const node = state.nodes.get(id);
    if (node && hitTestNode(screenX, screenY, node, zoom, pan, dpr, perspectiveDistance)) {
      return node;
    }
  }

  return null;
}

// =============================================================================
// Drag Threshold
// =============================================================================

/** Minimum distance in pixels before a drag is considered started */
export const DRAG_THRESHOLD = 3;

/**
 * Check if mouse has moved past drag threshold
 */
export function isPastDragThreshold(
  startX: number,
  startY: number,
  currentX: number,
  currentY: number
): boolean {
  const dx = currentX - startX;
  const dy = currentY - startY;
  return Math.sqrt(dx * dx + dy * dy) >= DRAG_THRESHOLD;
}

// =============================================================================
// Bounds Conversion (Visual ↔ Storage)
// =============================================================================

/**
 * Get the visual bounds for a node.
 * When bounds are mirrored (boundsMirroredX/Y = true), they're stored
 * mirrored around rotationOrigin. This function returns the unmirrored
 * bounds for operations that need visual coordinates (e.g., drag).
 *
 * NOTE: This is NOT used for hit testing - hit testing uses projection.
 * This is only for drag operations that need to work in visual space.
 */
export function getVisualBounds(node: AnySceneNode): Bounds {
  const { rotationOrigin } = designStore.state;

  // If bounds aren't mirrored, return as-is
  if (!node.boundsMirroredX && !node.boundsMirroredY) {
    return node.bounds;
  }

  // Need rotationOrigin to unmirror
  if (!rotationOrigin) {
    // Bounds are marked mirrored but no rotationOrigin - this is inconsistent state
    // Return bounds as-is and hope for the best
    return node.bounds;
  }

  // Unmirror bounds
  let { x, y, width, height } = node.bounds;

  if (node.boundsMirroredX) {
    x = 2 * rotationOrigin.x - x - width;
  }
  if (node.boundsMirroredY) {
    y = 2 * rotationOrigin.y - y - height;
  }

  return { x, y, width, height };
}

/**
 * Convert visual bounds to storage bounds for a node.
 * When bounds should be mirrored (boundsMirroredX/Y), we mirror
 * around rotationOrigin for storage. This is the inverse of getVisualBounds.
 *
 * NOTE: This is NOT used for hit testing - hit testing uses projection.
 * This is only for drag operations that need to convert back to storage.
 */
export function visualToStorageBounds(
  visualBounds: Bounds,
  boundsMirroredX: boolean,
  boundsMirroredY: boolean
): Bounds {
  const { rotationOrigin } = designStore.state;

  // If not mirrored, no transformation needed
  if (!boundsMirroredX && !boundsMirroredY) {
    return visualBounds;
  }

  // Need rotationOrigin to mirror
  if (!rotationOrigin) {
    return visualBounds;
  }

  // Mirror bounds for storage
  let { x, y, width, height } = visualBounds;

  if (boundsMirroredX) {
    x = 2 * rotationOrigin.x - x - width;
  }
  if (boundsMirroredY) {
    y = 2 * rotationOrigin.y - y - height;
  }

  return { x, y, width, height };
}
