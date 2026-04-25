import type {
  SerializedNode,
  SerializedShapeNode,
  SerializedFrameNode,
  SerializedGroupNode,
  SerializedRasterNode,
  NodeTransform,
} from "@typetype/plugin-protocol/messages";

/**
 * Reify (write-back) APIs — the inverse of selection.ts. Both plugins consume
 * these to turn serialized payloads back into Figma nodes. Implementations
 * are deliberately stubbed: typetype's write-back is on the roadmap but not
 * yet built (current main.ts shows `figma.notify("Write-back not yet
 * implemented")`), and fontmatch will need the SVG path first. The
 * signatures here are the contract — implementer fills in the bodies in a
 * follow-up PR.
 */

export interface ReifyOptions {
  /** Where to insert the reified nodes. Defaults to the current page. */
  parent?: BaseNode & ChildrenMixin;
}

export function reifyAll(_nodes: SerializedNode[], _opts: ReifyOptions = {}): SceneNode[] {
  throw new Error("reifyAll: not implemented");
}

export function reifyShapeNode(_node: SerializedShapeNode): VectorNode {
  throw new Error("reifyShapeNode: not implemented");
}

export function reifyFrame(_node: SerializedFrameNode): FrameNode {
  throw new Error("reifyFrame: not implemented");
}

export function reifyGroup(_node: SerializedGroupNode): GroupNode {
  throw new Error("reifyGroup: not implemented");
}

export function reifyRaster(_node: SerializedRasterNode): RectangleNode {
  throw new Error("reifyRaster: not implemented");
}

/**
 * For fontmatch: the hosted UI emits a single SVG string with a 3D-projected
 * transform; the plugin sandbox calls `figma.createNodeFromSvg(svg)` and
 * applies the transform. Stubbed pending the fontmatch implementation.
 */
export function reifySvg(_svg: string, _transform: NodeTransform): VectorNode {
  throw new Error("reifySvg: not implemented");
}
