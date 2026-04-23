/**
 * Type-safe message protocol between Figma plugin sandbox and hosted UI iframe.
 *
 * All objects are serialized as vector geometry — text is flattened to outlines
 * in the sandbox before being sent. No font files or text shaping needed in the UI.
 *
 * Uint8Array is natively supported (no base64 needed).
 * figma.mixed must NEVER be sent — resolve before posting.
 */

// --- Shared types ---

export interface SerializedPaint {
  type: "SOLID" | "GRADIENT_LINEAR" | "GRADIENT_RADIAL" | "GRADIENT_ANGULAR" | "GRADIENT_DIAMOND" | "IMAGE";
  color?: { r: number; g: number; b: number };
  opacity?: number;
  gradientStops?: Array<{ position: number; color: { r: number; g: number; b: number; a: number } }>;
  gradientTransform?: [[number, number, number], [number, number, number]];
  imageHash?: string;
  scaleMode?: "FILL" | "FIT" | "CROP" | "TILE";
}

export interface NodeTransform {
  x: number;
  y: number;
  width: number;
  height: number;
  rotation: number;
  absoluteTransform: [[number, number, number], [number, number, number]];
}

// --- Geometry types ---

export interface SerializedVectorGeometry {
  type: "vector-network";
  vertices: Array<{ x: number; y: number }>;
  segments: Array<{
    start: number;
    end: number;
    tangentStart: { x: number; y: number };
    tangentEnd: { x: number; y: number };
  }>;
  regions: Array<{
    windingRule: "NONZERO" | "EVENODD";
    loops: number[][];
    fills: SerializedPaint[];
  }>;
}

export interface SerializedPathGeometry {
  type: "svg-paths";
  paths: Array<{ windingRule: string; data: string }>;
}

export interface SerializedRasterGeometry {
  type: "raster";
  png: Uint8Array;
  width: number;
  height: number;
}

export type SerializedGeometry =
  | SerializedVectorGeometry
  | SerializedPathGeometry
  | SerializedRasterGeometry;

// --- Node types ---

export interface SerializedShapeNode {
  kind: "shape";
  id: string;
  name: string;
  transform: NodeTransform;
  geometry: SerializedGeometry;
  fills: SerializedPaint[];
  strokes: SerializedPaint[];
  strokeWeight: number;
  strokeAlign: "INSIDE" | "OUTSIDE" | "CENTER";
  strokeGeometry?: SerializedPathGeometry;
}

export interface SerializedFrameNode {
  kind: "frame";
  id: string;
  name: string;
  transform: NodeTransform;
  fills: SerializedPaint[];
  strokes: SerializedPaint[];
  strokeWeight: number;
  clipsContent: boolean;
  children: SerializedNode[];
}

export interface SerializedGroupNode {
  kind: "group";
  id: string;
  name: string;
  transform: NodeTransform;
  children: SerializedNode[];
  /** World-space bounds of the mask child, if any */
  maskBounds?: { x: number; y: number; width: number; height: number };
}

export interface SerializedImageNode {
  kind: "image";
  id: string;
  name: string;
  transform: NodeTransform;
  imageHash: string;
}

export interface SerializedRasterNode {
  kind: "raster-fallback";
  id: string;
  name: string;
  transform: NodeTransform;
  /** Visual AABB in world space — where the PNG should be drawn, axis-aligned. */
  worldBounds: { x: number; y: number; width: number; height: number };
  png: Uint8Array;
}

export type SerializedNode =
  | SerializedShapeNode
  | SerializedFrameNode
  | SerializedGroupNode
  | SerializedImageNode
  | SerializedRasterNode;

// --- Messages: Sandbox → UI ---

export type PluginMessage =
  | { type: "selection-node"; node: SerializedNode }
  | { type: "selection-done" };

// --- Messages: UI → Sandbox ---

export type UIMessage =
  | { type: "ui-ready" }
  | { type: "import-selection" }
  | { type: "write-back"; nodes: SerializedNode[] };
