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
 * Non-destructively flatten a node to get vector geometry.
 * Clones the node, flattens the clone, reads geometry, then removes the clone.
 */
function flattenToVector(node: TextNode): {
  geometry: SerializedVectorGeometry;
  fills: SerializedPaint[];
  transform: NodeTransform;
} {
  const clone = node.clone();
  const flattened = figma.flatten([clone]);
  const geometry = serializeVectorNetwork(flattened);
  const fills = serializePaints(flattened.fills);
  // Flatten re-bases the node to a tight glyph bbox; its vectorNetwork vertices
  // are in the flattened node's local space, not the original text's. Ship the
  // flattened node's transform so the two stay consistent downstream.
  const transform = extractTransform(flattened);
  flattened.remove();
  return { geometry, fills, transform };
}

async function serializeAsRaster(node: SceneNode): Promise<SerializedRasterGeometry> {
  const png = await node.exportAsync({
    format: "PNG",
    constraint: { type: "SCALE", value: 2 },
  });
  return { type: "raster", png, width: node.width, height: node.height };
}

function hasEffectsOrMasks(node: SceneNode): boolean {
  if ("effects" in node && Array.isArray((node as FrameNode).effects)) {
    if ((node as FrameNode).effects.length > 0) return true;
  }
  if ("isMask" in node && (node as VectorNode).isMask) return true;
  return false;
}

function findImagePaints(node: SceneNode): string[] {
  const hashes: string[] = [];
  if ("fills" in node) {
    const fills = (node as SceneNode & MinimalFillsMixin).fills;
    if (fills !== figma.mixed) {
      for (const fill of fills) {
        if (fill.type === "IMAGE" && fill.imageHash) {
          hashes.push(fill.imageHash);
        }
      }
    }
  }
  return hashes;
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
      // Flatten text to vector outlines — Figma has already shaped and laid out the text.
      // This avoids needing font files, HarfBuzz, or a text layout engine.
      const { geometry, fills, transform: flatTransform } = flattenToVector(node);
      return {
        kind: "shape",
        id: node.id,
        name: node.name,
        transform: flatTransform,
        geometry,
        fills,
        strokes: serializePaints(node.strokes),
        strokeWeight: typeof node.strokeWeight === "number" ? node.strokeWeight : 1,
        strokeAlign: node.strokeAlign,
        strokeGeometry: node.strokeGeometry.length > 0
          ? { type: "svg-paths", paths: node.strokeGeometry.map((p) => ({ windingRule: p.windingRule, data: p.data })) }
          : undefined,
      } satisfies SerializedShapeNode;
    }

    case "VECTOR":
      return serializeVectorNode(node, transform);

    case "RECTANGLE":
    case "ELLIPSE":
    case "POLYGON":
    case "STAR":
    case "LINE":
    case "BOOLEAN_OPERATION":
      return serializeShapeNode(node, transform);

    case "FRAME":
    case "COMPONENT":
    case "COMPONENT_SET": {
      if (hasEffectsOrMasks(node)) {
        const raster = await serializeAsRaster(node);
        return {
          kind: "raster-fallback",
          id: node.id,
          name: node.name,
          transform,
          png: raster.png,
        } satisfies SerializedRasterNode;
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
      if (hasEffectsOrMasks(node)) {
        const raster = await serializeAsRaster(node);
        return {
          kind: "raster-fallback",
          id: node.id,
          name: node.name,
          transform,
          png: raster.png,
        } satisfies SerializedRasterNode;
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
        const raster = await serializeAsRaster(node);
        return {
          kind: "raster-fallback",
          id: node.id,
          name: node.name,
          transform,
          png: raster.png,
        } satisfies SerializedRasterNode;
      }
      return null;
    }
  }
}

/**
 * Serialize the current Figma selection and stream results to the UI.
 * Text nodes are flattened to vector outlines. All other shapes use
 * fillGeometry or vectorNetwork directly.
 */
export async function serializeSelection(): Promise<void> {
  const selection = figma.currentPage.selection;

  if (selection.length === 0) {
    figma.ui.postMessage({ type: "selection-done" });
    return;
  }

  const imageHashes = new Set<string>();

  for (const node of selection) {
    const serialized = await serializeNode(node);
    if (!serialized) continue;

    for (const hash of findImagePaints(node)) {
      imageHashes.add(hash);
    }

    figma.ui.postMessage({ type: "selection-node", node: serialized });
  }

  for (const hash of imageHashes) {
    const image = figma.getImageByHash(hash);
    if (image) {
      const bytes = await image.getBytesAsync();
      figma.ui.postMessage({ type: "image-data", hash, bytes });
    }
  }

  figma.ui.postMessage({ type: "selection-done" });
}
