/**
 * Convert cubic Bézier curves to quadratic approximations.
 * Also parses SVG path data and vectorNetwork segments into cubic Béziers.
 *
 * The Slug shader only evaluates quadratic Béziers, so all input geometry
 * must be converted before rendering.
 */

export interface Point {
  x: number;
  y: number;
}

export interface QuadraticCurve {
  p1: Point;
  p2: Point;
  p3: Point;
}

export interface CubicCurve {
  p0: Point;
  p1: Point;
  p2: Point;
  p3: Point;
}

// ============================================================================
// Cubic to Quadratic conversion
// ============================================================================

/**
 * Approximate a cubic Bézier with one or more quadratic Béziers.
 * Uses recursive subdivision until the error is below tolerance.
 */
function cubicToQuadratics(cubic: CubicCurve, tolerance: number = 1.0): QuadraticCurve[] {
  // Try single quadratic approximation first
  const mid = singleQuadraticApprox(cubic);
  if (mid && cubicApproxError(cubic, mid) < tolerance) {
    return [{
      p1: cubic.p0,
      p2: mid,
      p3: cubic.p3,
    }];
  }

  // Subdivide and recurse
  const [left, right] = subdivideCubic(cubic, 0.5);
  return [
    ...cubicToQuadratics(left, tolerance),
    ...cubicToQuadratics(right, tolerance),
  ];
}

function singleQuadraticApprox(c: CubicCurve): Point | null {
  // The optimal single quadratic control point is the intersection of
  // tangent lines at the endpoints. If tangents are parallel, return null.
  // Simple midpoint approximation: average of the two cubic control points
  // adjusted to match the cubic's midpoint
  return {
    x: (3 * (c.p1.x + c.p2.x) - (c.p0.x + c.p3.x)) / 4,
    y: (3 * (c.p1.y + c.p2.y) - (c.p0.y + c.p3.y)) / 4,
  };
}

function cubicApproxError(cubic: CubicCurve, quadCP: Point): number {
  // Sample the cubic and the quadratic at several t values, find max deviation
  let maxErr = 0;
  for (let i = 1; i < 8; i++) {
    const t = i / 8;
    const cx = cubicAt(cubic.p0.x, cubic.p1.x, cubic.p2.x, cubic.p3.x, t);
    const cy = cubicAt(cubic.p0.y, cubic.p1.y, cubic.p2.y, cubic.p3.y, t);
    const qx = quadAt(cubic.p0.x, quadCP.x, cubic.p3.x, t);
    const qy = quadAt(cubic.p0.y, quadCP.y, cubic.p3.y, t);
    const dx = cx - qx;
    const dy = cy - qy;
    maxErr = Math.max(maxErr, dx * dx + dy * dy);
  }
  return Math.sqrt(maxErr);
}

function cubicAt(p0: number, p1: number, p2: number, p3: number, t: number): number {
  const mt = 1 - t;
  return mt * mt * mt * p0 + 3 * mt * mt * t * p1 + 3 * mt * t * t * p2 + t * t * t * p3;
}

function quadAt(p0: number, p1: number, p2: number, t: number): number {
  const mt = 1 - t;
  return mt * mt * p0 + 2 * mt * t * p1 + t * t * p2;
}

function subdivideCubic(c: CubicCurve, t: number): [CubicCurve, CubicCurve] {
  const mt = 1 - t;
  const q0 = { x: mt * c.p0.x + t * c.p1.x, y: mt * c.p0.y + t * c.p1.y };
  const q1 = { x: mt * c.p1.x + t * c.p2.x, y: mt * c.p1.y + t * c.p2.y };
  const q2 = { x: mt * c.p2.x + t * c.p3.x, y: mt * c.p2.y + t * c.p3.y };
  const r0 = { x: mt * q0.x + t * q1.x, y: mt * q0.y + t * q1.y };
  const r1 = { x: mt * q1.x + t * q2.x, y: mt * q1.y + t * q2.y };
  const s = { x: mt * r0.x + t * r1.x, y: mt * r0.y + t * r1.y };

  return [
    { p0: c.p0, p1: q0, p2: r0, p3: s },
    { p0: s, p1: r1, p2: q2, p3: c.p3 },
  ];
}

// ============================================================================
// SVG Path Parsing
// ============================================================================

/**
 * Parse SVG path `d` attribute into cubic Bézier curves.
 * Figma's fillGeometry uses only absolute commands: M, L, C, Q, Z
 */
export function parseSvgPath(d: string): CubicCurve[] {
  const cubics: CubicCurve[] = [];
  const tokens = d.match(/[MLCQZ]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?/g);
  if (!tokens) return cubics;

  let i = 0;
  let cx = 0, cy = 0;  // current point
  let sx = 0, sy = 0;  // subpath start

  function nextNum(): number {
    return parseFloat(tokens![++i]!) || 0;
  }

  while (i < tokens.length) {
    const cmd = tokens[i]!;
    switch (cmd) {
      case "M":
        cx = nextNum();
        cy = nextNum();
        sx = cx;
        sy = cy;
        break;
      case "L": {
        const x = nextNum();
        const y = nextNum();
        // Line as degenerate cubic
        cubics.push({
          p0: { x: cx, y: cy },
          p1: { x: cx + (x - cx) / 3, y: cy + (y - cy) / 3 },
          p2: { x: cx + 2 * (x - cx) / 3, y: cy + 2 * (y - cy) / 3 },
          p3: { x, y },
        });
        cx = x;
        cy = y;
        break;
      }
      case "C": {
        const x1 = nextNum(), y1 = nextNum();
        const x2 = nextNum(), y2 = nextNum();
        const x = nextNum(), y = nextNum();
        cubics.push({
          p0: { x: cx, y: cy },
          p1: { x: x1, y: y1 },
          p2: { x: x2, y: y2 },
          p3: { x, y },
        });
        cx = x;
        cy = y;
        break;
      }
      case "Q": {
        // Quadratic — elevate to cubic for uniform handling
        const qx = nextNum(), qy = nextNum();
        const x = nextNum(), y = nextNum();
        cubics.push({
          p0: { x: cx, y: cy },
          p1: { x: cx + 2 * (qx - cx) / 3, y: cy + 2 * (qy - cy) / 3 },
          p2: { x: x + 2 * (qx - x) / 3, y: y + 2 * (qy - y) / 3 },
          p3: { x, y },
        });
        cx = x;
        cy = y;
        break;
      }
      case "Z":
        if (cx !== sx || cy !== sy) {
          cubics.push({
            p0: { x: cx, y: cy },
            p1: { x: cx + (sx - cx) / 3, y: cy + (sy - cy) / 3 },
            p2: { x: cx + 2 * (sx - cx) / 3, y: cy + 2 * (sy - cy) / 3 },
            p3: { x: sx, y: sy },
          });
        }
        cx = sx;
        cy = sy;
        break;
      default:
        // Skip unknown tokens
        break;
    }
    i++;
  }

  return cubics;
}

// ============================================================================
// VectorNetwork Parsing
// ============================================================================

interface VNVertex { x: number; y: number }
interface VNSegment {
  start: number;
  end: number;
  tangentStart: Point;
  tangentEnd: Point;
}

/**
 * Convert vectorNetwork segments to cubic Bézier curves.
 * Tangents in vectorNetwork are RELATIVE offsets from the vertex.
 */
export function vectorNetworkToCubics(
  vertices: VNVertex[],
  segments: VNSegment[],
): CubicCurve[] {
  const cubics: CubicCurve[] = [];

  for (const seg of segments) {
    const v0 = vertices[seg.start]!;
    const v1 = vertices[seg.end]!;
    const t0 = seg.tangentStart;
    const t1 = seg.tangentEnd;

    cubics.push({
      p0: { x: v0.x, y: v0.y },
      p1: { x: v0.x + t0.x, y: v0.y + t0.y },
      p2: { x: v1.x + t1.x, y: v1.y + t1.y },
      p3: { x: v1.x, y: v1.y },
    });
  }

  return cubics;
}

// ============================================================================
// Band Computation (CPU-side, matching Slug paper)
// ============================================================================

export interface BBox {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

export interface Band {
  curveCount: number;
  splitLocation: number;
  forwardIndices: number[];  // sorted by max perpendicular coord descending
  reverseIndices: number[];  // sorted by min perpendicular coord ascending
}

function computeBBox(curves: QuadraticCurve[]): BBox {
  if (curves.length === 0) return { minX: 0, minY: 0, maxX: 0, maxY: 0 };
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const c of curves) {
    minX = Math.min(minX, c.p1.x, c.p2.x, c.p3.x);
    minY = Math.min(minY, c.p1.y, c.p2.y, c.p3.y);
    maxX = Math.max(maxX, c.p1.x, c.p2.x, c.p3.x);
    maxY = Math.max(maxY, c.p1.y, c.p2.y, c.p3.y);
  }
  // Pad bbox so the AA coverage function has room to fade to zero at edges.
  // Without this, subpixel quad alignment during pan/zoom clips the transition,
  // producing thin fill-colored lines at shape boundaries.
  const pad = 2;
  return { minX: minX - pad, minY: minY - pad, maxX: maxX + pad, maxY: maxY + pad };
}

function computeHorizontalBands(curves: QuadraticCurve[], bbox: BBox): Band[] {
  if (curves.length < 2) return [];
  const bandCount = Math.min(16, Math.ceil(Math.sqrt(curves.length)));
  const range = bbox.maxY - bbox.minY;
  if (range <= 0) return [];
  const bandWidth = range / bandCount;

  const bands: Band[] = [];
  for (let b = 0; b < bandCount; b++) {
    const bandMin = bbox.minY + b * bandWidth;
    const bandMax = bbox.minY + (b + 1) * bandWidth;

    const intersecting: { index: number; minX: number; maxX: number; centerX: number }[] = [];
    for (let i = 0; i < curves.length; i++) {
      const c = curves[i]!;
      const cMinY = Math.min(c.p1.y, c.p2.y, c.p3.y);
      const cMaxY = Math.max(c.p1.y, c.p2.y, c.p3.y);
      if (cMaxY >= bandMin && cMinY <= bandMax) {
        const cMinX = Math.min(c.p1.x, c.p2.x, c.p3.x);
        const cMaxX = Math.max(c.p1.x, c.p2.x, c.p3.x);
        intersecting.push({ index: i, minX: cMinX, maxX: cMaxX, centerX: (cMinX + cMaxX) / 2 });
      }
    }

    const splitLocation = intersecting.length > 0
      ? intersecting.reduce((s, c) => s + c.centerX, 0) / intersecting.length
      : 0;

    const forwardIndices = [...intersecting].sort((a, b) => b.maxX - a.maxX).map(c => c.index);
    const reverseIndices = [...intersecting].sort((a, b) => a.minX - b.minX).map(c => c.index);

    bands.push({
      curveCount: intersecting.length,
      splitLocation,
      forwardIndices,
      reverseIndices,
    });
  }

  return bands;
}

// ============================================================================
// Full Pipeline: Geometry → GPU Buffer Data
// ============================================================================

export interface ProcessedShape {
  curves: QuadraticCurve[];
  bbox: BBox;
  bands: Band[];
}

export interface GPUShapeData {
  /** Flat Float32Array: [p1x, p1y, p2x, p2y, p3x, p3y, ...] per curve */
  curveData: Float32Array;
  /** Per-shape glyph data (12 floats each, matching GlyphData struct) */
  glyphData: Float32Array;
  /** Band headers (4 u32/f32 each, matching Band struct) */
  bandData: Float32Array;
  /** Band indices (interleaved forward/reverse u32) */
  bandIndices: Uint32Array;
  /** Number of shapes */
  shapeCount: number;
  /** Total curves */
  totalCurves: number;
}

/**
 * Process imported Figma geometry into GPU-ready buffer data for the Slug shader.
 */
/** 2x3 affine transform: [[a, b, tx], [c, d, ty]] */
export type AffineTransform = [[number, number, number], [number, number, number]];

function transformPoint(p: Point, t: AffineTransform): Point {
  return {
    x: t[0][0] * p.x + t[0][1] * p.y + t[0][2],
    y: t[1][0] * p.x + t[1][1] * p.y + t[1][2],
  };
}

export function processGeometryForGPU(
  shapes: Array<{
    type: "vector-network" | "svg-paths";
    vertices?: Array<{ x: number; y: number }>;
    segments?: Array<{ start: number; end: number; tangentStart: Point; tangentEnd: Point }>;
    paths?: Array<{ data: string }>;
    /** Affine transform to bake into geometry (absoluteTransform from Figma) */
    transform?: AffineTransform;
  }>
): GPUShapeData {
  const allCurves: QuadraticCurve[] = [];
  const allBands: Band[] = [];
  const allBandIndices: number[] = [];
  const glyphEntries: Array<{
    curveOffset: number;
    curveCount: number;
    hBandOffset: number;
    hBandCount: number;
    bbox: BBox;
  }> = [];

  for (const shape of shapes) {
    let cubics: CubicCurve[] = [];

    if (shape.type === "vector-network" && shape.vertices && shape.segments) {
      cubics = vectorNetworkToCubics(shape.vertices, shape.segments);
    } else if (shape.type === "svg-paths" && shape.paths) {
      for (const path of shape.paths) {
        cubics.push(...parseSvgPath(path.data));
      }
    }

    // Apply affine transform to bake world position/rotation/scale into geometry
    if (shape.transform) {
      const t = shape.transform;
      cubics = cubics.map((c) => ({
        p0: transformPoint(c.p0, t),
        p1: transformPoint(c.p1, t),
        p2: transformPoint(c.p2, t),
        p3: transformPoint(c.p3, t),
      }));
    }

    // Convert cubics to quadratics
    const quadratics: QuadraticCurve[] = [];
    for (const cubic of cubics) {
      quadratics.push(...cubicToQuadratics(cubic, 0.5));
    }

    if (quadratics.length === 0) {
      // Preserve 1:1 correspondence with input shapes — callers index glyphData
      // by the input shape index, so we must always push an entry (even an empty
      // one) or every subsequent shape's metadata shifts by one slot.
      // curveCount=0 makes the shader produce zero coverage for this slot.
      glyphEntries.push({
        curveOffset: 0,
        curveCount: 0,
        hBandOffset: 0,
        hBandCount: 0,
        bbox: { minX: 0, minY: 0, maxX: 0, maxY: 0 },
      });
      continue;
    }

    const bbox = computeBBox(quadratics);
    const bands = computeHorizontalBands(quadratics, bbox);

    const curveOffset = allCurves.length;
    allCurves.push(...quadratics);

    const bandOffset = allBands.length;
    for (const band of bands) {
      allBandIndices.push(...band.forwardIndices);
      allBandIndices.push(...band.reverseIndices);
      allBands.push({
        ...band,
        forwardIndices: band.forwardIndices,
        reverseIndices: band.reverseIndices,
      });
    }

    glyphEntries.push({
      curveOffset,
      curveCount: quadratics.length,
      hBandOffset: bandOffset,
      hBandCount: bands.length,
      bbox,
    });
  }

  // Pack into typed arrays

  // Curves: 6 floats per curve
  const curveData = new Float32Array(allCurves.length * 6);
  for (let i = 0; i < allCurves.length; i++) {
    const c = allCurves[i]!;
    curveData[i * 6 + 0] = c.p1.x;
    curveData[i * 6 + 1] = c.p1.y;
    curveData[i * 6 + 2] = c.p2.x;
    curveData[i * 6 + 3] = c.p2.y;
    curveData[i * 6 + 4] = c.p3.x;
    curveData[i * 6 + 5] = c.p3.y;
  }

  // Glyph data: 12 floats per shape (matching GlyphData struct)
  const glyphData = new Float32Array(glyphEntries.length * 12);
  let bandIndicesOffset = 0;
  for (let i = 0; i < glyphEntries.length; i++) {
    const e = glyphEntries[i]!;
    const view = new DataView(glyphData.buffer, i * 48);
    // curve_offset (u32)
    view.setUint32(0, e.curveOffset, true);
    // curve_count (u32)
    view.setUint32(4, e.curveCount, true);
    // h_band_offset (u32)
    view.setUint32(8, e.hBandOffset, true);
    // v_band_offset (u32) — no vertical bands for now
    view.setUint32(12, e.hBandOffset, true);
    // h_band_count (u32)
    view.setUint32(16, e.hBandCount, true);
    // v_band_count (u32)
    view.setUint32(20, 0, true);
    // bbox
    view.setFloat32(24, e.bbox.minX, true);
    view.setFloat32(28, e.bbox.minY, true);
    view.setFloat32(32, e.bbox.maxX, true);
    view.setFloat32(36, e.bbox.maxY, true);
    // advance_width
    view.setFloat32(40, e.bbox.maxX - e.bbox.minX, true);
    // left_side_bearing
    view.setFloat32(44, e.bbox.minX, true);
  }

  // Band headers: 4 values each (curveCount u32, splitLocation f32, dataOffset u32, pad u32)
  const bandData = new Float32Array(allBands.length * 4);
  bandIndicesOffset = 0;
  for (let i = 0; i < allBands.length; i++) {
    const b = allBands[i]!;
    const view = new DataView(bandData.buffer, i * 16);
    view.setUint32(0, b.curveCount, true);
    view.setFloat32(4, b.splitLocation, true);
    view.setUint32(8, bandIndicesOffset, true);
    view.setUint32(12, 0, true); // padding
    bandIndicesOffset += b.curveCount * 2; // forward + reverse
  }

  const bandIndices = new Uint32Array(allBandIndices);

  return {
    curveData,
    glyphData,
    bandData,
    bandIndices: bandIndices.length > 0 ? bandIndices : new Uint32Array(4),
    shapeCount: glyphEntries.length,
    totalCurves: allCurves.length,
  };
}
