import type { SerializedPaint } from "@typetype/plugin-protocol/messages";

/**
 * Convert a Figma Paint to its serialized form. Returns null if the paint is
 * hidden or its type is unsupported. The serialization is intentionally
 * lossless for SOLID and GRADIENT_*; IMAGE only carries the hash + scaleMode
 * so the receiver can rehydrate it via figma.getImageByHash.
 */
export function serializePaint(paint: Paint): SerializedPaint | null {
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

export function serializePaints(paints: readonly Paint[] | typeof figma.mixed): SerializedPaint[] {
  if (paints === figma.mixed) return [];
  return paints.map(serializePaint).filter((p): p is SerializedPaint => p !== null);
}
