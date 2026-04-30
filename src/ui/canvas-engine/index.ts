// Engine + controllers
export { CanvasEngine } from "./CanvasEngine";
export type {
  CanvasEngineOptions,
  ViewportSnapshot,
  Bounds,
} from "./CanvasEngine";
export { ViewportController } from "./ViewportController";
export { DragController } from "./DragController";

// Scene store + helpers
export {
  sceneNodeStore,
  clearAllNodes,
  createSceneNode,
  importNodes,
  getSceneNode,
  getAllSceneNodes,
  deleteSceneNodes,
  updateNodeBounds,
  updateSceneNode,
  updateNodeScale,
  flipNodeScale,
  updateNodeBoundsMirrored,
  updateNodeRotation,
  updateNodeRotation3D,
  rotateNodes,
  setNodeRotations,
  moveNodes,
  setNodePositions,
  selectNode,
  selectNodes,
  clearSelection,
  selectAll,
  getSelectedNodes,
  getSelectedIds,
  isNodeSelected,
} from "./scene/scene-node-store";

export { designStore } from "./scene/design-store";
export { hitTestPoint, hitTestPointAll, screenDeltaToWorld } from "./scene/hit-testing";
export * from "./scene/types";
export { getProjectedCorners, pointInPolygon } from "./scene/projection";
