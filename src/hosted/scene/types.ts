/**
 * Scene Node Types
 *
 * Figma-compatible scene graph data model for canvas objects.
 * Each node represents an object on the canvas with position, size, and hierarchy.
 */

// =============================================================================
// Base Types
// =============================================================================

/**
 * Bounding box in world coordinates
 */
export interface Bounds {
  x: number;
  y: number;
  width: number;
  height: number;
}

/**
 * Node type discriminator
 */
export type SceneNodeType = "TEXT" | "RECTANGLE" | "FRAME" | "GROUP";

// =============================================================================
// Base Scene Node
// =============================================================================

/**
 * Base interface for all scene nodes.
 * All objects on canvas inherit from this.
 */
export interface BaseSceneNode {
  /** Unique identifier */
  id: string;

  /** Node type discriminator */
  type: SceneNodeType;

  /** Display name (shown in layers panel) */
  name: string;

  /** World-space bounding box */
  bounds: Bounds;

  /** Horizontal scale (-1 = flipped horizontally, 1 = normal) */
  scaleX: number;

  /** Vertical scale (-1 = flipped vertically, 1 = normal) */
  scaleY: number;

  /** Whether bounds.x is mirrored around rotationOrigin (for 3D flip) */
  boundsMirroredX: boolean;

  /** Whether bounds.y is mirrored around rotationOrigin (for 3D flip) */
  boundsMirroredY: boolean;

  /** Rotation in radians (clockwise) - Z axis */
  rotation: number;

  /** 3D rotation around X axis (pitch) in radians */
  rotationX: number;

  /** 3D rotation around Y axis (yaw) in radians */
  rotationY: number;

  /** Whether node is visible */
  visible: boolean;

  /** Whether node is locked (can't be selected/moved) */
  locked: boolean;

  /** Parent node ID (null for root-level nodes) */
  parentId: string | null;
}

// =============================================================================
// Specialized Node Types
// =============================================================================

/**
 * Text node - links to TextNode in text-node-store
 */
export interface TextSceneNode extends BaseSceneNode {
  type: "TEXT";
  /** Reference to TextNode ID in textNodeStore */
  textNodeId: string;
}

/**
 * Rectangle node (for future expansion)
 */
export interface RectangleSceneNode extends BaseSceneNode {
  type: "RECTANGLE";
  /** Fill color as RGBA (0-1 range) */
  fill: [number, number, number, number];
  /** Stroke color as RGBA (0-1 range) */
  stroke?: [number, number, number, number];
  /** Stroke width in world units */
  strokeWidth?: number;
  /** Corner radius */
  cornerRadius?: number;
}

/**
 * Frame node - container that clips children
 */
export interface FrameSceneNode extends BaseSceneNode {
  type: "FRAME";
  /** Child node IDs (ordered by z-index: first = bottom) */
  children: string[];
  /** Background color */
  fill?: [number, number, number, number];
  /** Whether to clip children to frame bounds */
  clipsContent: boolean;
}

/**
 * Group node - container that doesn't clip
 */
export interface GroupSceneNode extends BaseSceneNode {
  type: "GROUP";
  /** Child node IDs (ordered by z-index: first = bottom) */
  children: string[];
}

/**
 * Union of all scene node types
 */
export type AnySceneNode =
  | TextSceneNode
  | RectangleSceneNode
  | FrameSceneNode
  | GroupSceneNode;

// =============================================================================
// Drag State Types
// =============================================================================

/**
 * Drag operation types
 */
export type DragType = "none" | "pan" | "move" | "marquee" | "resize" | "rotate";

/**
 * Resize handle positions
 */
export type ResizeHandle =
  | "nw" | "n" | "ne"
  | "w"  |       "e"
  | "sw" | "s" | "se";

/**
 * Rotation anchor positions (corners only)
 */
export type RotationAnchor = "nw" | "ne" | "sw" | "se";

/**
 * State for drag operations
 */
export interface DragState {
  /** Current drag operation type */
  type: DragType;

  /** For move: starting visual positions and mirrored state of all selected nodes */
  startPositions: Map<string, { x: number; y: number; boundsMirroredX: boolean; boundsMirroredY: boolean }>;

  /** Mouse position at drag start (screen coords) */
  startMouse: { x: number; y: number };

  /** Current mouse position (screen coords) */
  currentMouse: { x: number; y: number };

  /** Marquee origin (screen coords relative to canvas) */
  marqueeOrigin: { x: number; y: number } | null;

  /** Whether mouse has moved past threshold (3px) */
  hasMoved: boolean;

  /** Active resize handle (if resizing) */
  resizeHandle: ResizeHandle | null;

  /** Starting bounds for resize (global selection bounds) */
  startBounds: Bounds | null;

  /** Active rotation anchor (if rotating) */
  rotationAnchor: RotationAnchor | null;

  /** Starting rotation for each node (if rotating) */
  startRotations: Map<string, number>;

  /** Center point for rotation (world coords) */
  rotationCenter: { x: number; y: number } | null;

  /** Starting angle from center to mouse (radians) */
  startAngle: number;
}

// =============================================================================
// Helpers
// =============================================================================

/**
 * Create initial (empty) drag state
 */
export function createEmptyDragState(): DragState {
  return {
    type: "none",
    startPositions: new Map(),
    startMouse: { x: 0, y: 0 },
    currentMouse: { x: 0, y: 0 },
    marqueeOrigin: null,
    hasMoved: false,
    resizeHandle: null,
    startBounds: null,
    rotationAnchor: null,
    startRotations: new Map(),
    rotationCenter: null,
    startAngle: 0,
  };
}

/**
 * Create a default text scene node
 */
export function createDefaultTextSceneNode(
  id: string,
  textNodeId: string,
  bounds: Bounds
): TextSceneNode {
  return {
    id,
    type: "TEXT",
    name: "Text",
    bounds,
    scaleX: 1,
    scaleY: 1,
    boundsMirroredX: false,
    boundsMirroredY: false,
    rotation: 0,
    rotationX: 0,
    rotationY: 0,
    visible: true,
    locked: false,
    parentId: null,
    textNodeId,
  };
}

/**
 * Create a default rectangle scene node
 */
export function createDefaultRectangleSceneNode(
  id: string,
  bounds: Bounds
): RectangleSceneNode {
  return {
    id,
    type: "RECTANGLE",
    name: "Rectangle",
    bounds,
    scaleX: 1,
    scaleY: 1,
    boundsMirroredX: false,
    boundsMirroredY: false,
    rotation: 0,
    rotationX: 0,
    rotationY: 0,
    visible: true,
    locked: false,
    parentId: null,
    fill: [0.5, 0.5, 0.5, 1],
  };
}

/**
 * Check if a node is a container (has children)
 */
export function isContainerNode(
  node: AnySceneNode
): node is FrameSceneNode | GroupSceneNode {
  return node.type === "FRAME" || node.type === "GROUP";
}

/**
 * Get bounding box that contains all given bounds
 */
export function getUnionBounds(boundsList: Bounds[]): Bounds | null {
  if (boundsList.length === 0) return null;

  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;

  for (const b of boundsList) {
    minX = Math.min(minX, b.x);
    minY = Math.min(minY, b.y);
    maxX = Math.max(maxX, b.x + b.width);
    maxY = Math.max(maxY, b.y + b.height);
  }

  return {
    x: minX,
    y: minY,
    width: maxX - minX,
    height: maxY - minY,
  };
}

/**
 * Check if two bounds intersect (AABB collision)
 */
export function boundsIntersect(a: Bounds, b: Bounds): boolean {
  return !(
    a.x + a.width < b.x ||
    a.x > b.x + b.width ||
    a.y + a.height < b.y ||
    a.y > b.y + b.height
  );
}

/**
 * Check if a point is inside bounds
 */
export function pointInBounds(
  x: number,
  y: number,
  bounds: Bounds
): boolean {
  return (
    x >= bounds.x &&
    x <= bounds.x + bounds.width &&
    y >= bounds.y &&
    y <= bounds.y + bounds.height
  );
}
