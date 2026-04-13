import { useState, useEffect, useRef } from "react";
import { useStore } from "@tanstack/react-store";
import { sendToPlugin, onPluginMessage } from "./plugin-bridge";
import { SlugRenderer } from "./canvas/slug-renderer";
import { processGeometryForGPU } from "./canvas/path-to-quadratic";
import type { GPUShapeData } from "./canvas/path-to-quadratic";
import type { SerializedNode, PluginMessage } from "@/shared/messages";
import type { ShapeInstance, SlugRendererOptions } from "./canvas/slug-renderer";
import {
  sceneNodeStore,
  createSceneNode,
  clearAllNodes,
  selectNode,
  clearSelection,
  getSelectedIds,
} from "./scene/scene-node-store";
import { hitTestPoint, screenDeltaToWorld } from "./scene/hit-testing";
import type { RectangleSceneNode } from "./scene/types";

// ============================================================================
// Types
// ============================================================================

interface SceneShapeData {
  /** Index into the GPU shape array */
  shapeIndex: number;
  /** Fill color [r, g, b, a] in 0-1 range */
  color: [number, number, number, number];
}

interface DragState {
  type: "none" | "pan" | "move";
  startMouse: { x: number; y: number };
  startPositions: Map<string, { x: number; y: number }>;
  hasMoved: boolean;
}

const DRAG_THRESHOLD = 3;
const EMPTY_DRAG: DragState = { type: "none", startMouse: { x: 0, y: 0 }, startPositions: new Map(), hasMoved: false };

// ============================================================================
// Component
// ============================================================================

export function App() {
  const [gpuState, setGpuState] = useState<{ status: string; device?: GPUDevice }>({ status: "loading" });
  const [importing, setImporting] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rendererRef = useRef<SlugRenderer | null>(null);

  // Pan/zoom
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const zoomRef = useRef(zoom);
  const panRef = useRef(pan);
  zoomRef.current = zoom;
  panRef.current = pan;

  // Drag state
  const [dragState, setDragState] = useState<DragState>(EMPTY_DRAG);
  const isSpaceHeld = useRef(false);

  // GPU data: maps scene node IDs to GPU shape indices + colors
  const shapeDataMap = useRef<Map<string, SceneShapeData>>(new Map());
  const gpuDataRef = useRef<GPUShapeData | null>(null);
  const contentBoundsRef = useRef<{ minX: number; minY: number; maxX: number; maxY: number } | null>(null);

  // Scene store subscription for re-rendering
  const sceneState = useStore(sceneNodeStore);
  const nodeCount = sceneState.nodes.size;

  // ---- WebGPU init ----
  useEffect(() => {
    initWebGPU().then(
      (device) => setGpuState({ status: "ready", device }),
      () => setGpuState({ status: "error" })
    );
  }, []);

  useEffect(() => {
    if (gpuState.status !== "ready" || !gpuState.device || !canvasRef.current) return;
    if (rendererRef.current) return;
    rendererRef.current = new SlugRenderer(gpuState.device, canvasRef.current);
  }, [gpuState]);

  // ---- Plugin messages ----
  useEffect(() => {
    let pendingNodes: SerializedNode[] = [];

    return onPluginMessage((msg: PluginMessage) => {
      switch (msg.type) {
        case "selection-node":
          pendingNodes.push(msg.node);
          break;
        case "selection-done":
          setImporting(false);
          processImportedNodes(pendingNodes);
          pendingNodes = [];
          break;
      }
    });
  }, []);

  // ---- Process imported Figma nodes → scene store + GPU data ----
  function processImportedNodes(importedNodes: SerializedNode[]) {
    const renderer = rendererRef.current;
    if (!renderer) return;

    clearAllNodes();
    shapeDataMap.current.clear();

    const shapes: Array<{
      type: "vector-network" | "svg-paths";
      vertices?: Array<{ x: number; y: number }>;
      segments?: Array<{ start: number; end: number; tangentStart: { x: number; y: number }; tangentEnd: { x: number; y: number } }>;
      paths?: Array<{ data: string }>;
    }> = [];
    const nodeIds: string[] = [];
    const nodeColors: Array<[number, number, number, number]> = [];
    const nodePositions: Array<{ x: number; y: number; w: number; h: number }> = [];

    function collectShapes(node: SerializedNode) {
      if (node.kind === "shape") {
        const geom = node.geometry;
        if (geom.type === "vector-network" || geom.type === "svg-paths") {
          shapes.push(
            geom.type === "vector-network"
              ? { type: "vector-network", vertices: geom.vertices, segments: geom.segments }
              : { type: "svg-paths", paths: geom.paths }
          );
          nodeIds.push(node.id);
          nodePositions.push({ x: node.transform.x, y: node.transform.y, w: node.transform.width, h: node.transform.height });

          // Extract fill color
          const fill = node.fills[0];
          if (fill && fill.type === "SOLID" && fill.color) {
            nodeColors.push([fill.color.r, fill.color.g, fill.color.b, fill.opacity ?? 1]);
          } else {
            nodeColors.push([0.8, 0.8, 0.8, 1]); // default gray
          }
        }
      } else if (node.kind === "frame" || node.kind === "group") {
        for (const child of node.children) {
          collectShapes(child);
        }
      }
    }

    for (const node of importedNodes) {
      collectShapes(node);
    }

    if (shapes.length === 0) return;

    const gpuData = processGeometryForGPU(shapes);
    gpuDataRef.current = gpuData;
    renderer.uploadShapes(gpuData);

    // Create scene nodes and map shape indices
    for (let i = 0; i < nodeIds.length; i++) {
      const id = nodeIds[i]!;
      const pos = nodePositions[i]!;
      const color = nodeColors[i]!;

      createSceneNode({
        id,
        type: "RECTANGLE",
        name: `Shape ${i}`,
        bounds: { x: pos.x, y: pos.y, width: pos.w, height: pos.h },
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
        fill: color,
      } satisfies RectangleSceneNode);

      shapeDataMap.current.set(id, { shapeIndex: i, color });
    }

    // Compute content bounds (in world space after shader's bbox Y-negation)
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
    for (let i = 0; i < gpuData.shapeCount; i++) {
      const view = new DataView(gpuData.glyphData.buffer, i * 48);
      const bboxMinX = view.getFloat32(24, true);
      const bboxMinY = view.getFloat32(28, true);
      const bboxMaxX = view.getFloat32(32, true);
      const bboxMaxY = view.getFloat32(36, true);
      const pos = nodePositions[i]!;
      minX = Math.min(minX, pos.x + bboxMinX);
      maxX = Math.max(maxX, pos.x + bboxMaxX);
      // Shader negates bbox Y
      minY = Math.min(minY, pos.y - bboxMaxY);
      maxY = Math.max(maxY, pos.y - bboxMinY);
    }
    contentBoundsRef.current = { minX, minY, maxX, maxY };

    // Reset view
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }

  // ---- Render loop ----
  useEffect(() => {
    const renderer = rendererRef.current;
    const gpuData = gpuDataRef.current;
    if (!renderer || !gpuData || nodeCount === 0) return;

    // Group shapes by color for multi-pass rendering
    const colorGroups = new Map<string, { color: [number, number, number, number]; instances: ShapeInstance[] }>();

    for (const [id, data] of shapeDataMap.current) {
      const node = sceneState.nodes.get(id);
      if (!node) continue;

      const colorKey = data.color.join(",");
      let group = colorGroups.get(colorKey);
      if (!group) {
        group = { color: data.color, instances: [] };
        colorGroups.set(colorKey, group);
      }
      group.instances.push({
        shapeIndex: data.shapeIndex,
        x: node.bounds.x,
        y: node.bounds.y,
      });
    }

    const cb = contentBoundsRef.current;
    const nodeCenterY = cb ? (cb.minY + cb.maxY) / 2 : 0;

    const baseOptions: Omit<SlugRendererOptions, "color"> = {
      zoom: zoomRef.current,
      panX: panRef.current.x,
      panY: panRef.current.y,
      backgroundColor: [0.12, 0.12, 0.12, 1],
      contentBounds: cb ?? undefined,
      nodeScaleY: -1,
      nodeCenterY,
    };

    let isFirst = true;
    for (const group of colorGroups.values()) {
      renderer.render(
        group.instances,
        { ...baseOptions, color: group.color },
        isFirst
      );
      isFirst = false;
    }
  }, [sceneState, zoom, pan, nodeCount]);

  // ---- Wheel: pan + zoom ----
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    function handleWheel(e: WheelEvent) {
      e.preventDefault();
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas!.getBoundingClientRect();
      const mouseX = (e.clientX - rect.left) * dpr;
      const mouseY = (e.clientY - rect.top) * dpr;

      if (e.ctrlKey || e.metaKey) {
        // Zoom toward cursor
        const factor = Math.exp(-e.deltaY * 0.002);
        const oldZoom = zoomRef.current;
        const newZoom = Math.max(0.01, Math.min(256, oldZoom * factor));
        const newPan = {
          x: panRef.current.x + mouseX * (1 / newZoom - 1 / oldZoom),
          y: panRef.current.y + mouseY * (1 / newZoom - 1 / oldZoom),
        };
        setZoom(newZoom);
        setPan(newPan);
      } else {
        // Pan
        const speed = (2.0 * dpr) / zoomRef.current;
        setPan({
          x: panRef.current.x - e.deltaX * speed,
          y: panRef.current.y - e.deltaY * speed,
        });
      }
    }

    canvas.addEventListener("wheel", handleWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", handleWheel);
  }, []);

  // ---- Keyboard: spacebar for pan mode ----
  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      if (e.code === "Space" && !e.repeat) {
        e.preventDefault();
        isSpaceHeld.current = true;
      }
    }
    function onKeyUp(e: KeyboardEvent) {
      if (e.code === "Space") {
        isSpaceHeld.current = false;
      }
    }
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, []);

  // ---- Pointer events: select, drag, pan ----
  function handlePointerDown(e: React.PointerEvent<HTMLCanvasElement>) {
    if (e.button !== 0) return;
    const dpr = window.devicePixelRatio || 1;

    // Pan mode (spacebar held)
    if (isSpaceHeld.current) {
      setDragState({
        type: "pan",
        startMouse: { x: e.clientX, y: e.clientY },
        startPositions: new Map(),
        hasMoved: false,
      });
      canvasRef.current?.setPointerCapture(e.pointerId);
      return;
    }

    // Hit test
    const rect = canvasRef.current!.getBoundingClientRect();
    const screenX = e.clientX - rect.left;
    const screenY = e.clientY - rect.top;

    const hitNode = hitTestPoint(screenX, screenY, zoomRef.current, panRef.current, dpr, 5000);

    if (hitNode) {
      // Select and prepare for drag
      if (!e.shiftKey) {
        const selectedArr = getSelectedIds();
        if (!selectedArr.includes(hitNode.id)) {
          selectNode(hitNode.id, false);
        }
      } else {
        selectNode(hitNode.id, true);
      }

      // Capture start positions for all selected nodes
      const startPositions = new Map<string, { x: number; y: number }>();
      const selectedArr = getSelectedIds();
      for (const id of selectedArr) {
        const node = sceneState.nodes.get(id);
        if (node) {
          startPositions.set(id, { x: node.bounds.x, y: node.bounds.y });
        }
      }

      setDragState({
        type: "move",
        startMouse: { x: e.clientX, y: e.clientY },
        startPositions,
        hasMoved: false,
      });
      canvasRef.current?.setPointerCapture(e.pointerId);
    } else {
      // Clicked empty space
      if (!e.shiftKey) {
        clearSelection();
      }
    }
  }

  function handlePointerMove(e: React.PointerEvent<HTMLCanvasElement>) {
    if (dragState.type === "none") return;

    const dpr = window.devicePixelRatio || 1;
    const dx = e.clientX - dragState.startMouse.x;
    const dy = e.clientY - dragState.startMouse.y;
    const hasMoved = dragState.hasMoved || Math.abs(dx) > DRAG_THRESHOLD || Math.abs(dy) > DRAG_THRESHOLD;

    if (dragState.type === "pan") {
      const panSpeed = (1.25 * dpr) / zoomRef.current;
      setPan({
        x: panRef.current.x + e.movementX * panSpeed,
        y: panRef.current.y + e.movementY * panSpeed,
      });
      setDragState((prev) => ({ ...prev, hasMoved: true }));
      return;
    }

    if (dragState.type === "move" && hasMoved) {
      // Compute world delta from total mouse movement
      const worldDelta = screenDeltaToWorld(dx, dy, zoomRef.current, dpr);

      for (const [id, startPos] of dragState.startPositions) {
        const node = sceneState.nodes.get(id);
        if (!node) continue;

        // Update position directly (avoid moveNodes which uses deltas)
        sceneNodeStore.setState((state) => {
          const nodes = new Map(state.nodes);
          const existing = nodes.get(id);
          if (existing) {
            nodes.set(id, {
              ...existing,
              bounds: {
                ...existing.bounds,
                x: startPos.x + worldDelta.x,
                y: startPos.y + worldDelta.y,
              },
            });
          }
          return { ...state, nodes };
        });
      }

      setDragState((prev) => ({ ...prev, hasMoved: true }));
    }
  }

  function handlePointerUp() {
    setDragState(EMPTY_DRAG);
  }

  // ---- Import handler ----
  function handleImport() {
    setImporting(true);
    sendToPlugin({ type: "import-selection" });
  }

  // ---- Cursor ----
  let cursor = "default";
  if (isSpaceHeld.current || dragState.type === "pan") cursor = dragState.type === "pan" ? "grabbing" : "grab";
  else if (dragState.type === "move" && dragState.hasMoved) cursor = "move";

  const zoomPercent = Math.round(zoom * 100);
  const selectedCount = sceneState.selectedIds.size;

  return (
    <div style={{ width: "100%", height: "100%", display: "flex", flexDirection: "column", background: "#1e1e1e", color: "#fff", fontFamily: "-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif" }}>
      {/* Toolbar */}
      <div style={{ padding: "8px 12px", borderBottom: "1px solid #333", fontSize: 12, display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <span style={{ color: "#999" }}>TypeType</span>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <span style={{ color: gpuState.status === "ready" ? "#4ade80" : "#999", fontSize: 11 }}>
            {gpuState.status === "ready" ? "WebGPU" : gpuState.status === "loading" ? "Loading..." : "Error"}
          </span>
          {nodeCount > 0 && (
            <span style={{ color: "#93c5fd", fontSize: 11 }}>
              {zoomPercent}% · {nodeCount} shape{nodeCount !== 1 ? "s" : ""}
              {selectedCount > 0 ? ` · ${selectedCount} selected` : ""}
            </span>
          )}
          <button
            onClick={handleImport}
            disabled={importing}
            style={{
              background: importing ? "#333" : "#3b82f6",
              color: "#fff",
              border: "none",
              borderRadius: 4,
              padding: "4px 12px",
              fontSize: 12,
              cursor: importing ? "wait" : "pointer",
            }}
          >
            {importing ? "Importing..." : "Import Selection"}
          </button>
        </div>
      </div>

      {/* Canvas */}
      <div style={{ flex: 1, position: "relative", overflow: "hidden", cursor }}>
        <canvas
          ref={canvasRef}
          style={{ width: "100%", height: "100%", display: "block" }}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
        />
        {nodeCount === 0 && !importing && (
          <div style={{ position: "absolute", inset: 0, display: "flex", alignItems: "center", justifyContent: "center", color: "#666", fontSize: 13 }}>
            Select objects in Figma and click "Import Selection"
          </div>
        )}
      </div>
    </div>
  );
}

async function initWebGPU(): Promise<GPUDevice> {
  if (!navigator.gpu) throw new Error("WebGPU not available");
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("No adapter");
  return adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    },
  });
}
