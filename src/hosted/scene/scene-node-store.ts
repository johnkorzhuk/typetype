/**
 * Scene Node Store
 *
 * TanStack Store for managing scene graph with selection, z-ordering,
 * and Figma-compatible operations for canvas objects.
 */

import { Store } from "@tanstack/store";
import {
  type AnySceneNode,
  type Bounds,
  getUnionBounds,
} from "./types";

// =============================================================================
// Store State
// =============================================================================

interface SceneNodeStoreState {
  /** Map of node ID to SceneNode */
  nodes: Map<string, AnySceneNode>;
  /** Z-order array: node IDs from back to front (index 0 = bottom) */
  zOrder: string[];
  /** Currently selected node IDs */
  selectedIds: Set<string>;
  /** Hovered node ID (for hover states) */
  hoveredId: string | null;
}

function createInitialState(): SceneNodeStoreState {
  return {
    nodes: new Map(),
    zOrder: [],
    selectedIds: new Set(),
    hoveredId: null,
  };
}

// =============================================================================
// Store Instance
// =============================================================================

export const sceneNodeStore = new Store<SceneNodeStoreState>(createInitialState());

// =============================================================================
// Node CRUD Operations
// =============================================================================

/**
 * Remove all nodes and reset the store to initial state
 */
export function clearAllNodes(): void {
  sceneNodeStore.setState(() => createInitialState());
}

/**
 * Add a scene node (adds to top of z-order)
 */
export function createSceneNode(node: AnySceneNode): void {
  sceneNodeStore.setState((state) => {
    const nodes = new Map(state.nodes);
    const zOrder = [...state.zOrder];

    nodes.set(node.id, node);
    zOrder.push(node.id); // Add to top

    return { ...state, nodes, zOrder };
  });
}

/**
 * Import multiple nodes in a single atomic store update.
 * Avoids O(n²) overhead from calling createSceneNode() in a loop.
 */
export function importNodes(nodes: AnySceneNode[]): void {
  sceneNodeStore.setState((state) => {
    const newNodes = new Map(state.nodes);
    const newZOrder = [...state.zOrder];
    for (const node of nodes) {
      newNodes.set(node.id, node);
      newZOrder.push(node.id);
    }
    return { ...state, nodes: newNodes, zOrder: newZOrder };
  });
}

/**
 * Get a scene node by ID
 */
export function getSceneNode(id: string): AnySceneNode | undefined {
  return sceneNodeStore.state.nodes.get(id);
}

/**
 * Get all scene nodes
 */
export function getAllSceneNodes(): AnySceneNode[] {
  return Array.from(sceneNodeStore.state.nodes.values());
}

/**
 * Delete scene nodes
 */
export function deleteSceneNodes(ids: string[]): void {
  sceneNodeStore.setState((state) => {
    const nodes = new Map(state.nodes);
    const zOrder = state.zOrder.filter((id) => !ids.includes(id));
    const selectedIds = new Set(state.selectedIds);

    for (const id of ids) {
      nodes.delete(id);
      selectedIds.delete(id);
    }

    return { ...state, nodes, zOrder, selectedIds };
  });
}

/**
 * Update a scene node's bounds
 */
export function updateNodeBounds(id: string, bounds: Partial<Bounds>): void {
  sceneNodeStore.setState((state) => {
    const node = state.nodes.get(id);
    if (!node) return state;

    const nodes = new Map(state.nodes);
    nodes.set(id, {
      ...node,
      bounds: { ...node.bounds, ...bounds },
    });

    return { ...state, nodes };
  });
}

/**
 * Update a scene node's properties
 */
export function updateSceneNode(
  id: string,
  updates: Partial<Omit<AnySceneNode, "id" | "type">>
): void {
  sceneNodeStore.setState((state) => {
    const node = state.nodes.get(id);
    if (!node) return state;

    const nodes = new Map(state.nodes);
    nodes.set(id, { ...node, ...updates } as AnySceneNode);

    return { ...state, nodes };
  });
}

/**
 * Update a scene node's scale (for flip operations)
 */
export function updateNodeScale(id: string, scaleX: number, scaleY: number): void {
  sceneNodeStore.setState((state) => {
    const node = state.nodes.get(id);
    if (!node) return state;

    const nodes = new Map(state.nodes);
    nodes.set(id, { ...node, scaleX, scaleY });

    return { ...state, nodes };
  });
}

/**
 * Flip node scale on specified axis
 * Also toggles boundsMirrored flags to track mirroring state
 */
export function flipNodeScale(id: string, flipX: boolean, flipY: boolean): void {
  sceneNodeStore.setState((state) => {
    const node = state.nodes.get(id);
    if (!node) return state;

    const nodes = new Map(state.nodes);
    nodes.set(id, {
      ...node,
      scaleX: flipX ? -node.scaleX : node.scaleX,
      scaleY: flipY ? -node.scaleY : node.scaleY,
      // Toggle mirrored state when flipping
      boundsMirroredX: flipX ? !node.boundsMirroredX : node.boundsMirroredX,
      boundsMirroredY: flipY ? !node.boundsMirroredY : node.boundsMirroredY,
    });

    return { ...state, nodes };
  });
}

/**
 * Update node's bounds mirrored state
 */
export function updateNodeBoundsMirrored(id: string, mirroredX: boolean, mirroredY: boolean): void {
  sceneNodeStore.setState((state) => {
    const node = state.nodes.get(id);
    if (!node) return state;

    const nodes = new Map(state.nodes);
    nodes.set(id, {
      ...node,
      boundsMirroredX: mirroredX,
      boundsMirroredY: mirroredY,
    });

    return { ...state, nodes };
  });
}

/**
 * Update a node's rotation
 */
export function updateNodeRotation(id: string, rotation: number): void {
  sceneNodeStore.setState((state) => {
    const node = state.nodes.get(id);
    if (!node) return state;

    const nodes = new Map(state.nodes);
    nodes.set(id, { ...node, rotation });

    return { ...state, nodes };
  });
}

/**
 * Update a node's 3D rotation (X/Y axes for perspective effect)
 */
export function updateNodeRotation3D(
  id: string,
  rotationX: number,
  rotationY: number,
  rotationZ?: number
): void {
  sceneNodeStore.setState((state) => {
    const node = state.nodes.get(id);
    if (!node) return state;

    const nodes = new Map(state.nodes);
    nodes.set(id, {
      ...node,
      rotationX,
      rotationY,
      ...(rotationZ !== undefined ? { rotation: rotationZ } : {}),
    });

    return { ...state, nodes };
  });
}

/**
 * Rotate multiple nodes by delta around their combined center
 */
export function rotateNodes(ids: string[], deltaAngle: number, center: { x: number; y: number }): void {
  sceneNodeStore.setState((state) => {
    const nodes = new Map(state.nodes);

    for (const id of ids) {
      const node = nodes.get(id);
      if (!node || node.locked) continue;

      // Update the node's rotation
      const newRotation = node.rotation + deltaAngle;

      // Rotate the node's position around the center
      const nodeCenterX = node.bounds.x + node.bounds.width / 2;
      const nodeCenterY = node.bounds.y + node.bounds.height / 2;

      const dx = nodeCenterX - center.x;
      const dy = nodeCenterY - center.y;

      const cos = Math.cos(deltaAngle);
      const sin = Math.sin(deltaAngle);

      const newCenterX = center.x + dx * cos - dy * sin;
      const newCenterY = center.y + dx * sin + dy * cos;

      nodes.set(id, {
        ...node,
        rotation: newRotation,
        bounds: {
          ...node.bounds,
          x: newCenterX - node.bounds.width / 2,
          y: newCenterY - node.bounds.height / 2,
        },
      });
    }

    return { ...state, nodes };
  });
}

/**
 * Set absolute rotations for multiple nodes
 */
export function setNodeRotations(rotations: Map<string, number>): void {
  sceneNodeStore.setState((state) => {
    const nodes = new Map(state.nodes);

    for (const [id, rotation] of rotations) {
      const node = nodes.get(id);
      if (!node || node.locked) continue;

      nodes.set(id, { ...node, rotation });
    }

    return { ...state, nodes };
  });
}

// =============================================================================
// Move Operations
// =============================================================================

/**
 * Move multiple nodes by delta (preserves relative positions)
 */
export function moveNodes(ids: string[], deltaX: number, deltaY: number): void {
  sceneNodeStore.setState((state) => {
    const nodes = new Map(state.nodes);

    for (const id of ids) {
      const node = nodes.get(id);
      if (!node || node.locked) continue;

      nodes.set(id, {
        ...node,
        bounds: {
          ...node.bounds,
          x: node.bounds.x + deltaX,
          y: node.bounds.y + deltaY,
        },
      });
    }

    return { ...state, nodes };
  });
}

/**
 * Set absolute positions for multiple nodes
 */
export function setNodePositions(
  positions: Map<string, { x: number; y: number }>
): void {
  sceneNodeStore.setState((state) => {
    const nodes = new Map(state.nodes);

    for (const [id, pos] of positions) {
      const node = nodes.get(id);
      if (!node || node.locked) continue;

      nodes.set(id, {
        ...node,
        bounds: {
          ...node.bounds,
          x: pos.x,
          y: pos.y,
        },
      });
    }

    return { ...state, nodes };
  });
}

// =============================================================================
// Selection Operations
// =============================================================================

/**
 * Select a single node
 * @param additive If true, add to selection (shift+click behavior)
 */
export function selectNode(id: string, additive: boolean = false): void {
  sceneNodeStore.setState((state) => {
    const node = state.nodes.get(id);
    if (!node || node.locked) return state;

    const selectedIds = additive ? new Set(state.selectedIds) : new Set<string>();

    if (additive && selectedIds.has(id)) {
      // Shift+click on already-selected = deselect
      selectedIds.delete(id);
    } else {
      selectedIds.add(id);
    }

    return { ...state, selectedIds };
  });
}

/**
 * Select multiple nodes
 * @param additive If true, add to existing selection
 */
export function selectNodes(ids: string[], additive: boolean = false): void {
  sceneNodeStore.setState((state) => {
    const selectedIds = additive ? new Set(state.selectedIds) : new Set<string>();

    for (const id of ids) {
      const node = state.nodes.get(id);
      if (node && !node.locked && node.visible) {
        selectedIds.add(id);
      }
    }

    return { ...state, selectedIds };
  });
}

/**
 * Clear all selection
 */
export function clearSelection(): void {
  sceneNodeStore.setState((state) => ({
    ...state,
    selectedIds: new Set(),
  }));
}

/**
 * Select all visible, unlocked nodes
 */
export function selectAll(): void {
  sceneNodeStore.setState((state) => {
    const selectedIds = new Set<string>();

    for (const [id, node] of state.nodes) {
      if (!node.locked && node.visible) {
        selectedIds.add(id);
      }
    }

    return { ...state, selectedIds };
  });
}

/**
 * Get all selected nodes
 */
export function getSelectedNodes(): AnySceneNode[] {
  const state = sceneNodeStore.state;
  return Array.from(state.selectedIds)
    .map((id) => state.nodes.get(id))
    .filter((n): n is AnySceneNode => n !== undefined);
}

/**
 * Get IDs of selected nodes
 */
export function getSelectedIds(): string[] {
  return Array.from(sceneNodeStore.state.selectedIds);
}

/**
 * Check if a node is selected
 */
export function isNodeSelected(id: string): boolean {
  return sceneNodeStore.state.selectedIds.has(id);
}

/**
 * Check if multiple nodes are selected
 */
export function isMultiSelection(): boolean {
  return sceneNodeStore.state.selectedIds.size > 1;
}

/**
 * Compute global bounding box of all selected nodes
 */
export function getSelectionBounds(): Bounds | null {
  const nodes = getSelectedNodes();
  if (nodes.length === 0) return null;

  return getUnionBounds(nodes.map((n) => n.bounds));
}

// =============================================================================
// Hover State
// =============================================================================

/**
 * Set hovered node ID
 */
export function setHoveredNode(id: string | null): void {
  sceneNodeStore.setState((state) => ({
    ...state,
    hoveredId: id,
  }));
}

/**
 * Get hovered node ID
 */
export function getHoveredNode(): string | null {
  return sceneNodeStore.state.hoveredId;
}

// =============================================================================
// Z-Order Operations
// =============================================================================

/**
 * Bring nodes to front
 */
export function bringToFront(ids: string[]): void {
  sceneNodeStore.setState((state) => {
    const idsSet = new Set(ids);
    const remaining = state.zOrder.filter((id) => !idsSet.has(id));
    const toMove = state.zOrder.filter((id) => idsSet.has(id));
    return { ...state, zOrder: [...remaining, ...toMove] };
  });
}

/**
 * Send nodes to back
 */
export function sendToBack(ids: string[]): void {
  sceneNodeStore.setState((state) => {
    const idsSet = new Set(ids);
    const remaining = state.zOrder.filter((id) => !idsSet.has(id));
    const toMove = state.zOrder.filter((id) => idsSet.has(id));
    return { ...state, zOrder: [...toMove, ...remaining] };
  });
}

/**
 * Move node forward one layer
 */
export function bringForward(id: string): void {
  sceneNodeStore.setState((state) => {
    const index = state.zOrder.indexOf(id);
    if (index === -1 || index === state.zOrder.length - 1) return state;

    const zOrder = [...state.zOrder];
    [zOrder[index], zOrder[index + 1]] = [zOrder[index + 1]!, zOrder[index]!];
    return { ...state, zOrder };
  });
}

/**
 * Move node backward one layer
 */
export function sendBackward(id: string): void {
  sceneNodeStore.setState((state) => {
    const index = state.zOrder.indexOf(id);
    if (index <= 0) return state;

    const zOrder = [...state.zOrder];
    [zOrder[index], zOrder[index - 1]] = [zOrder[index - 1]!, zOrder[index]!];
    return { ...state, zOrder };
  });
}

/**
 * Get z-order index (0 = bottom)
 */
export function getZIndex(id: string): number {
  return sceneNodeStore.state.zOrder.indexOf(id);
}

/**
 * Get nodes in z-order (front to back for hit testing)
 */
export function getNodesInZOrder(frontToBack: boolean = false): AnySceneNode[] {
  const state = sceneNodeStore.state;
  const order = frontToBack ? [...state.zOrder].reverse() : state.zOrder;

  return order
    .map((id) => state.nodes.get(id))
    .filter((n): n is AnySceneNode => n !== undefined);
}

// =============================================================================
// Multi-Select Resize (Proportional Scaling)
// =============================================================================

/**
 * Resize all selected nodes proportionally when global bounding box changes
 */
export function resizeSelection(oldBounds: Bounds, newBounds: Bounds): void {
  const selectedNodes = getSelectedNodes();
  if (selectedNodes.length === 0) return;

  sceneNodeStore.setState((state) => {
    const nodes = new Map(state.nodes);

    for (const node of selectedNodes) {
      if (node.locked) continue;

      // Calculate relative position within old selection bounds
      const relX =
        oldBounds.width > 0 ? (node.bounds.x - oldBounds.x) / oldBounds.width : 0;
      const relY =
        oldBounds.height > 0
          ? (node.bounds.y - oldBounds.y) / oldBounds.height
          : 0;
      const relWidth =
        oldBounds.width > 0 ? node.bounds.width / oldBounds.width : 1;
      const relHeight =
        oldBounds.height > 0 ? node.bounds.height / oldBounds.height : 1;

      // Apply to new bounds
      nodes.set(node.id, {
        ...node,
        bounds: {
          x: newBounds.x + relX * newBounds.width,
          y: newBounds.y + relY * newBounds.height,
          width: relWidth * newBounds.width,
          height: relHeight * newBounds.height,
        },
      });
    }

    return { ...state, nodes };
  });
}

// =============================================================================
/**
 * Delete all selected nodes
 */
export function deleteSelectedNodes(): void {
  const selected = getSelectedNodes();
  deleteSceneNodes(selected.map((n) => n.id));
}

// =============================================================================
// Utility Functions
// =============================================================================

/**
 * Generate a unique node ID
 */
export function generateNodeId(): string {
  return crypto.randomUUID();
}

/**
 * Duplicate selected nodes
 */
export function duplicateSelectedNodes(offsetX: number = 20, offsetY: number = 20): void {
  const selected = getSelectedNodes();
  const newIds: string[] = [];

  for (const node of selected) {
    const newId = generateNodeId();
    const newBounds = {
      ...node.bounds,
      x: node.bounds.x + offsetX,
      y: node.bounds.y + offsetY,
    };

    createSceneNode({
      ...node,
      id: newId,
      bounds: newBounds,
      name: `${node.name} copy`,
    });

    newIds.push(newId);
  }

  // Select the new nodes
  selectNodes(newIds, false);
}
