import type {
  SerializedNode,
  SerializedShapeNode,
  SerializedFrameNode,
  SerializedGroupNode,
  SerializedRasterNode,
  SerializedPaint,
  SerializedVectorGeometry,
  SerializedPathGeometry,
  SerializedRasterGeometry,
  NodeTransform,
} from "@/shared/messages";

function extractTransform(node: SceneNode): NodeTransform {
  return {
    x: node.x,
    y: node.y,
    width: node.width,
    height: node.height,
    rotation: "rotation" in node ? (node.rotation as number) : 0,
    absoluteTransform: [
      [node.absoluteTransform[0]![0]!, node.absoluteTransform[0]![1]!, node.absoluteTransform[0]![2]!],
      [node.absoluteTransform[1]![0]!, node.absoluteTransform[1]![1]!, node.absoluteTransform[1]![2]!],
    ],
  };
}

function serializePaint(paint: Paint): SerializedPaint | null {
  if (!paint.visible) return null;

  switch (paint.type) {
    case "SOLID":
      return {
        type: "SOLID",
        color: paint.color,
        opacity: paint.opacity ?? 1,
      };
    case "GRADIENT_LINEAR":
    case "GRADIENT_RADIAL":
    case "GRADIENT_ANGULAR":
    case "GRADIENT_DIAMOND":
      return {
        type: paint.type,
        opacity: paint.opacity ?? 1,
        gradientStops: paint.gradientStops.map((s) => ({
          position: s.position,
          color: s.color,
        })),
        gradientTransform: [
          [paint.gradientTransform[0]![0]!, paint.gradientTransform[0]![1]!, paint.gradientTransform[0]![2]!],
          [paint.gradientTransform[1]![0]!, paint.gradientTransform[1]![1]!, paint.gradientTransform[1]![2]!],
        ],
      };
    case "IMAGE":
      return {
        type: "IMAGE",
        opacity: paint.opacity ?? 1,
        imageHash: paint.imageHash ?? undefined,
        scaleMode: paint.scaleMode,
      };
    default:
      return null;
  }
}

function serializePaints(paints: readonly Paint[] | typeof figma.mixed): SerializedPaint[] {
  if (paints === figma.mixed) return [];
  return paints.map(serializePaint).filter((p): p is SerializedPaint => p !== null);
}

function serializeVectorNetwork(node: VectorNode): SerializedVectorGeometry {
  const vn = node.vectorNetwork;
  return {
    type: "vector-network",
    vertices: vn.vertices.map((v) => ({ x: v.x, y: v.y })),
    segments: vn.segments.map((s) => ({
      start: s.start,
      end: s.end,
      tangentStart: s.tangentStart ?? { x: 0, y: 0 },
      tangentEnd: s.tangentEnd ?? { x: 0, y: 0 },
    })),
    regions: (vn.regions ?? []).map((r) => ({
      windingRule: r.windingRule,
      loops: r.loops.map((loop) => [...loop]),
      fills: r.fills ? serializePaints(r.fills) : [],
    })),
  };
}

function serializeFillGeometry(node: SceneNode & GeometryMixin): SerializedPathGeometry {
  return {
    type: "svg-paths",
    paths: node.fillGeometry.map((p) => ({
      windingRule: p.windingRule,
      data: p.data,
    })),
  };
}

/**
 * Ensure every font used by a TextNode is loaded before figma.flatten().
 * Without this, flatten throws for any unloaded font and aborts serialization.
 */
async function loadFontsForText(node: TextNode): Promise<void> {
  const seen = new Set<string>();
  const load = async (f: FontName) => {
    const key = `${f.family}|${f.style}`;
    if (seen.has(key)) return;
    seen.add(key);
    await figma.loadFontAsync(f);
  };
  if (node.fontName === figma.mixed) {
    const segments = node.getStyledTextSegments(["fontName"]);
    for (const seg of segments) await load(seg.fontName);
  } else {
    await load(node.fontName);
  }
}

/**
 * Serialize a TextNode's glyph outlines to SVG paths.
 *
 * Uses TextNode.fillGeometry (from GeometryMixin), which returns the laid-out
 * text as vector paths in the node's LOCAL coordinate space. The caller pairs
 * this with the TextNode's own absoluteTransform — identical to how every
 * other GeometryMixin shape (RECTANGLE, VECTOR, ELLIPSE, …) is handled, so
 * text bboxes land in the same world-space frame as siblings in multi-select.
 *
 * Avoids figma.flatten() entirely: clone+flatten re-anchors the resulting
 * VectorNode's coordinate system in ways that don't round-trip back to world
 * space when the text's parent chain has its own transforms (nested frames,
 * auto-layout, etc.), which is what broke multi-select.
 */
function textToVectorPaths(node: TextNode): SerializedPathGeometry {
  return {
    type: "svg-paths",
    paths: node.fillGeometry.map((p) => ({
      windingRule: p.windingRule,
      data: p.data,
    })),
  };
}

async function serializeAsRaster(node: SceneNode): Promise<{
  geometry: SerializedRasterGeometry;
  worldBounds: { x: number; y: number; width: number; height: number };
}> {
  const png = await node.exportAsync({
    format: "PNG",
    constraint: { type: "SCALE", value: 2 },
  });
  // Use the visual AABB so the textured quad lands in the same place Figma draws it.
  // exportAsync produces pixels matching this AABB regardless of rotation/effects.
  const bb = node.absoluteBoundingBox;
  const worldBounds = bb
    ? { x: bb.x, y: bb.y, width: bb.width, height: bb.height }
    : { x: node.absoluteTransform[0][2], y: node.absoluteTransform[1][2], width: node.width, height: node.height };
  return {
    geometry: { type: "raster", png, width: node.width, height: node.height },
    worldBounds,
  };
}

function hasEffectsOrMasks(node: SceneNode): boolean {
  if ("effects" in node && Array.isArray((node as FrameNode).effects)) {
    if ((node as FrameNode).effects.length > 0) return true;
  }
  if ("isMask" in node && (node as VectorNode).isMask) return true;
  return false;
}

function nodeHasImageFill(node: SceneNode): boolean {
  if (!("fills" in node)) return false;
  const fills = (node as SceneNode & MinimalFillsMixin).fills;
  if (fills === figma.mixed) return false;
  for (const fill of fills) {
    if (fill.type === "IMAGE" && fill.visible !== false) return true;
  }
  return false;
}

async function rasterFallback(node: SceneNode): Promise<SerializedRasterNode> {
  const { geometry, worldBounds } = await serializeAsRaster(node);
  return {
    kind: "raster-fallback",
    id: node.id,
    name: node.name,
    transform: extractTransform(node),
    worldBounds,
    png: geometry.png,
  };
}

function serializeVectorNode(node: VectorNode, transform: NodeTransform): SerializedShapeNode {
  return {
    kind: "shape",
    id: node.id,
    name: node.name,
    transform,
    geometry: serializeVectorNetwork(node),
    fills: serializePaints(node.fills),
    strokes: serializePaints(node.strokes),
    strokeWeight: typeof node.strokeWeight === "number" ? node.strokeWeight : 1,
    strokeAlign: node.strokeAlign,
    strokeGeometry: node.strokeGeometry.length > 0
      ? { type: "svg-paths", paths: node.strokeGeometry.map((p) => ({ windingRule: p.windingRule, data: p.data })) }
      : undefined,
  };
}

function serializeShapeNode(node: SceneNode & GeometryMixin, transform: NodeTransform): SerializedShapeNode {
  return {
    kind: "shape",
    id: node.id,
    name: node.name,
    transform,
    geometry: serializeFillGeometry(node),
    fills: serializePaints(node.fills),
    strokes: serializePaints(node.strokes),
    strokeWeight: typeof node.strokeWeight === "number" ? node.strokeWeight : 1,
    strokeAlign: node.strokeAlign,
    strokeGeometry: node.strokeGeometry.length > 0
      ? { type: "svg-paths", paths: node.strokeGeometry.map((p) => ({ windingRule: p.windingRule, data: p.data })) }
      : undefined,
  };
}

async function serializeNode(node: SceneNode): Promise<SerializedNode | null> {
  const transform = extractTransform(node);

  switch (node.type) {
    case "TEXT": {
      // Text → vector outlines via the TextNode's own fillGeometry. Treated
      // identically to any other GeometryMixin shape so multi-select world
      // coords line up. Fonts must be loaded first; fillGeometry returns
      // empty paths for unloaded fonts.
      await loadFontsForText(node);
      return {
        kind: "shape",
        id: node.id,
        name: node.name,
        transform,
        geometry: textToVectorPaths(node),
        fills: serializePaints(node.fills),
        strokes: serializePaints(node.strokes),
        strokeWeight: typeof node.strokeWeight === "number" ? node.strokeWeight : 1,
        strokeAlign: node.strokeAlign,
        strokeGeometry: node.strokeGeometry.length > 0
          ? { type: "svg-paths", paths: node.strokeGeometry.map((p) => ({ windingRule: p.windingRule, data: p.data })) }
          : undefined,
      } satisfies SerializedShapeNode;
    }

    case "VECTOR":
      if (nodeHasImageFill(node)) return await rasterFallback(node);
      return serializeVectorNode(node, transform);

    case "RECTANGLE":
    case "ELLIPSE":
    case "POLYGON":
    case "STAR":
    case "LINE":
    case "BOOLEAN_OPERATION":
      if (nodeHasImageFill(node)) return await rasterFallback(node);
      return serializeShapeNode(node, transform);

    case "FRAME":
    case "COMPONENT":
    case "COMPONENT_SET": {
      if (hasEffectsOrMasks(node) || nodeHasImageFill(node)) {
        return await rasterFallback(node);
      }

      const children: SerializedNode[] = [];
      for (const child of node.children) {
        const serialized = await serializeNode(child);
        if (serialized) children.push(serialized);
      }

      return {
        kind: "frame",
        id: node.id,
        name: node.name,
        transform,
        fills: serializePaints(node.fills),
        strokes: serializePaints(node.strokes),
        strokeWeight: typeof node.strokeWeight === "number" ? node.strokeWeight : 1,
        clipsContent: node.clipsContent,
        children,
      } satisfies SerializedFrameNode;
    }

    case "INSTANCE": {
      if (hasEffectsOrMasks(node) || nodeHasImageFill(node)) {
        return await rasterFallback(node);
      }

      const children: SerializedNode[] = [];
      for (const child of node.children) {
        const serialized = await serializeNode(child);
        if (serialized) children.push(serialized);
      }

      return {
        kind: "frame",
        id: node.id,
        name: node.name,
        transform,
        fills: serializePaints(node.fills),
        strokes: serializePaints(node.strokes),
        strokeWeight: typeof node.strokeWeight === "number" ? node.strokeWeight : 1,
        clipsContent: node.clipsContent,
        children,
      } satisfies SerializedFrameNode;
    }

    case "GROUP": {
      // Detect mask child — in Figma, a child with isMask clips its siblings
      let maskBounds: { x: number; y: number; width: number; height: number } | undefined;
      const children: SerializedNode[] = [];
      for (const child of node.children) {
        if ("isMask" in child && (child as SceneNode & { isMask: boolean }).isMask) {
          // Use mask child's absolute bounds as clip rect, skip serializing it
          const at = child.absoluteTransform;
          maskBounds = { x: at[0]![2]!, y: at[1]![2]!, width: child.width, height: child.height };
          continue;
        }
        const serialized = await serializeNode(child);
        if (serialized) children.push(serialized);
      }

      return {
        kind: "group",
        id: node.id,
        name: node.name,
        transform,
        children,
        maskBounds,
      } satisfies SerializedGroupNode;
    }

    default: {
      if ("exportAsync" in node) {
        return await rasterFallback(node);
      }
      return null;
    }
  }
}

/**
 * Path of child indices from page root to the node. Lexicographic comparison
 * of two paths matches Figma's document back-to-front z-order.
 */
function getDocumentPath(node: BaseNode): number[] {
  const path: number[] = [];
  let current: BaseNode | null = node;
  while (current && current.parent) {
    const parent = current.parent as BaseNode & ChildrenMixin;
    path.unshift(parent.children.indexOf(current as SceneNode));
    current = current.parent;
  }
  return path;
}

function compareDocumentPaths(a: number[], b: number[]): number {
  const len = Math.min(a.length, b.length);
  for (let i = 0; i < len; i++) {
    const diff = (a[i] ?? 0) - (b[i] ?? 0);
    if (diff !== 0) return diff;
  }
  return a.length - b.length;
}

/**
 * Serialize the current Figma selection and stream results to the UI.
 * Text nodes are flattened to vector outlines. All other shapes use
 * fillGeometry or vectorNetwork directly. Nodes are emitted in document
 * back-to-front z-order so the UI's draw order matches Figma's canvas.
 */
export async function serializeSelection(): Promise<void> {
  const selection = figma.currentPage.selection;

  if (selection.length === 0) {
    figma.ui.postMessage({ type: "selection-done" });
    return;
  }

  const ordered = [...selection]
    .map((n) => ({ node: n, path: getDocumentPath(n) }))
    .sort((a, b) => compareDocumentPaths(a.path, b.path));

  for (const { node } of ordered) {
    try {
      const serialized = await serializeNode(node);
      if (!serialized) continue;
      figma.ui.postMessage({ type: "selection-node", node: serialized });
    } catch (e) {
      console.error(`[typetype] Failed to serialize node "${node.name}" (${node.type}):`, e);
    }
  }

  figma.ui.postMessage({ type: "selection-done" });
}
