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
  importNodes,
  clearAllNodes,
  selectNode,
  clearSelection,
  getSelectedIds,
  setNodePositions,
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
  /** World-space clip rect from parent frame, or null for no clipping */
  clipRect: [number, number, number, number] | null;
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
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const rendererRef = useRef<SlugRenderer | null>(null);
  const containerRef = useRef<HTMLDivElement>(null);

  // Pan/zoom — refs for performance (no re-render on change)
  // These store TOTAL zoom/pan (including fit-to-content baseline)
  const zoomRef = useRef(1);
  const panRef = useRef({ x: 0, y: 0 });
  const initialFitZoomRef = useRef(1);

  // Drag state as ref (not React state — avoids re-renders during drag)
  const dragRef = useRef<DragState>(EMPTY_DRAG);
  const isSpaceHeld = useRef(false);

  // GPU data: maps scene node IDs to GPU shape indices + colors
  const shapeDataMap = useRef<Map<string, SceneShapeData>>(new Map());
  const gpuDataRef = useRef<GPUShapeData | null>(null);
  const contentBoundsRef = useRef<{ minX: number; minY: number; maxX: number; maxY: number } | null>(null);

  // Scene store subscription — only for toolbar display and triggering renders
  const sceneState = useStore(sceneNodeStore);
  const nodeCount = sceneState.nodes.size;

  // RAF render loop — dirty flag ensures at most one render per display frame
  const dirtyRef = useRef(false);
  const rafRef = useRef<number | null>(null);

  // Compute fit zoom/pan from content bounds and canvas size
  function computeFitZoomPan(): { zoom: number; pan: { x: number; y: number } } | null {
    const cb = contentBoundsRef.current;
    const canvas = canvasRef.current;
    if (!cb || !canvas) return null;
    const dpr = window.devicePixelRatio || 1;
    const canvasW = Math.floor(canvas.clientWidth * dpr);
    const canvasH = Math.floor(canvas.clientHeight * dpr);
    const padding = 40;
    const contentW = cb.maxX - cb.minX;
    const contentH = cb.maxY - cb.minY;
    if (contentW <= 0 || contentH <= 0) return null;
    const fitZoom = Math.min((canvasW - 2 * padding) / contentW, (canvasH - 2 * padding) / contentH);
    const cx = (cb.minX + cb.maxX) / 2;
    const cy = (cb.minY + cb.maxY) / 2;
    return {
      zoom: fitZoom,
      pan: { x: canvasW / 2 / fitZoom - cx, y: canvasH / 2 / fitZoom - cy },
    };
  }

  function updateCursor() {
    const el = containerRef.current;
    if (!el) return;
    const drag = dragRef.current;
    if (drag.type === "pan") el.style.cursor = "grabbing";
    else if (isSpaceHeld.current) el.style.cursor = "grab";
    else if (drag.type === "move" && drag.hasMoved) el.style.cursor = "move";
    else el.style.cursor = "default";
  }

  // Mark scene as dirty whenever store changes
  useEffect(() => {
    dirtyRef.current = true;
  }, [sceneState]);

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

    const cleanup = onPluginMessage((msg: PluginMessage) => {
      switch (msg.type) {
        case "selection-node":
          pendingNodes.push(msg.node);
          break;
        case "selection-done":
          processImportedNodes(pendingNodes);
          pendingNodes = [];
          break;
      }
    });

    // Tell the plugin we're ready to receive data
    sendToPlugin({ type: "ui-ready" });

    return cleanup;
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
      transform?: [[number, number, number], [number, number, number]];
    }> = [];
    const nodeIds: string[] = [];
    const nodeColors: Array<[number, number, number, number]> = [];
    const nodePositions: Array<{ x: number; y: number; w: number; h: number }> = [];
    const nodeClipRects: Array<[number, number, number, number] | null> = [];

    function collectShapes(node: SerializedNode, clipRect: [number, number, number, number] | null = null) {
      if (node.kind === "shape") {
        const geom = node.geometry;
        if (geom.type === "vector-network" || geom.type === "svg-paths") {
          const t = node.transform.absoluteTransform;
          shapes.push(
            geom.type === "vector-network"
              ? { type: "vector-network", vertices: geom.vertices, segments: geom.segments, transform: t }
              : { type: "svg-paths", paths: geom.paths, transform: t }
          );
          nodeIds.push(node.id);
          nodePositions.push({ x: 0, y: 0, w: node.transform.width, h: node.transform.height });
          nodeClipRects.push(clipRect);

          const fill = node.fills[0];
          if (fill && fill.type === "SOLID" && fill.color) {
            nodeColors.push([fill.color.r, fill.color.g, fill.color.b, fill.opacity ?? 1]);
          } else {
            nodeColors.push([0.8, 0.8, 0.8, 1]);
          }
        }
      } else if (node.kind === "frame" || node.kind === "group") {
        let childClip = clipRect;

        // Frame clipsContent
        if (node.kind === "frame" && node.clipsContent) {
          const ft = node.transform.absoluteTransform;
          const fx = ft[0][2];
          const fy = ft[1][2];
          const newClip: [number, number, number, number] = [fx, fy, fx + node.transform.width, fy + node.transform.height];
          childClip = childClip
            ? [Math.max(childClip[0], newClip[0]), Math.max(childClip[1], newClip[1]), Math.min(childClip[2], newClip[2]), Math.min(childClip[3], newClip[3])]
            : newClip;
        }

        // Group with mask child
        if (node.kind === "group" && node.maskBounds) {
          const mb = node.maskBounds;
          const newClip: [number, number, number, number] = [mb.x, mb.y, mb.x + mb.width, mb.y + mb.height];
          childClip = childClip
            ? [Math.max(childClip[0], newClip[0]), Math.max(childClip[1], newClip[1]), Math.min(childClip[2], newClip[2]), Math.min(childClip[3], newClip[3])]
            : newClip;
        }

        for (const child of node.children) {
          collectShapes(child, childClip);
        }
      }
    }

    for (const node of importedNodes) {
      collectShapes(node);
    }

    if (shapes.length === 0) {
      gpuDataRef.current = null;
      contentBoundsRef.current = null;
      dirtyRef.current = true;
      return;
    }

    const gpuData = processGeometryForGPU(shapes);
    gpuDataRef.current = gpuData;
    renderer.uploadShapes(gpuData);

    // Batch create all scene nodes in one atomic store update
    // Use geometry bbox for bounds since transform is baked into geometry
    const sceneNodes: RectangleSceneNode[] = [];
    for (let i = 0; i < nodeIds.length; i++) {
      const id = nodeIds[i]!;
      const color = nodeColors[i]!;
      const view = new DataView(gpuData.glyphData.buffer, i * 48);
      const bboxMinX = view.getFloat32(24, true);
      const bboxMinY = view.getFloat32(28, true);
      const bboxMaxX = view.getFloat32(32, true);
      const bboxMaxY = view.getFloat32(36, true);

      sceneNodes.push({
        id,
        type: "RECTANGLE",
        name: `Shape ${i}`,
        bounds: { x: bboxMinX, y: bboxMinY, width: bboxMaxX - bboxMinX, height: bboxMaxY - bboxMinY },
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
      });

      shapeDataMap.current.set(id, { shapeIndex: i, color, clipRect: nodeClipRects[i] ?? null });
    }
    importNodes(sceneNodes);

    // Compute content bounds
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
      minY = Math.min(minY, pos.y + bboxMinY);
      maxY = Math.max(maxY, pos.y + bboxMaxY);
    }
    contentBoundsRef.current = { minX, minY, maxX, maxY };

    // Fit content to canvas
    const fit = computeFitZoomPan();
    if (fit) {
      zoomRef.current = fit.zoom;
      panRef.current = fit.pan;
      initialFitZoomRef.current = fit.zoom;
    }
    dirtyRef.current = true;
  }

  // ---- RAF render loop ----
  function renderScene() {
    const renderer = rendererRef.current;
    const gpuData = gpuDataRef.current;
    const state = sceneNodeStore.state;

    if (!renderer) return;
    if (!gpuData || state.nodes.size === 0) {
      renderer.clear();
      return;
    }

    // Build flat instances array with per-instance color (single draw call)
    const instances: ShapeInstance[] = [];
    for (const [id, data] of shapeDataMap.current) {
      const node = state.nodes.get(id);
      if (!node) continue;
      instances.push({
        shapeIndex: data.shapeIndex,
        x: 0,
        y: 0,
        color: data.color,
        clipRect: data.clipRect ?? undefined,
      });
    }

    if (instances.length === 0) return;

    const options: SlugRendererOptions = {
      zoom: zoomRef.current,
      panX: panRef.current.x,
      panY: panRef.current.y,
      backgroundColor: [0.12, 0.12, 0.12, 1],
      nodeScaleY: 1,
      nodeCenterY: 0,
    };

    renderer.render(instances, options);
  }

  // Start RAF loop
  useEffect(() => {
    function tick() {
      if (dirtyRef.current) {
        dirtyRef.current = false;
        renderScene();
      }
      rafRef.current = requestAnimationFrame(tick);
    }
    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
      }
    };
  }, []);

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
        // Zoom (trackpad pinch or Ctrl+scroll)
        const factor = Math.exp(-e.deltaY * 0.002);
        const oldZoom = zoomRef.current;
        const minZoom = 0.02 * initialFitZoomRef.current;
        const maxZoom = 256 * initialFitZoomRef.current;
        const newZoom = Math.max(minZoom, Math.min(maxZoom, oldZoom * factor));
        // Pin world point under cursor
        panRef.current = {
          x: panRef.current.x + mouseX * (1 / newZoom - 1 / oldZoom),
          y: panRef.current.y + mouseY * (1 / newZoom - 1 / oldZoom),
        };
        zoomRef.current = newZoom;
      } else {
        // Pan (trackpad two-finger or mouse scroll) — 1:1 visual movement
        panRef.current = {
          x: panRef.current.x - e.deltaX * dpr / zoomRef.current,
          y: panRef.current.y - e.deltaY * dpr / zoomRef.current,
        };
      }
      dirtyRef.current = true;
    }

    canvas.addEventListener("wheel", handleWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", handleWheel);
  }, []);

  // ---- Keyboard: spacebar for pan mode, Ctrl+1 zoom-to-fit ----
  useEffect(() => {
    function onKeyDown(e: KeyboardEvent) {
      if (e.code === "Space" && !e.repeat) {
        e.preventDefault();
        isSpaceHeld.current = true;
        updateCursor();
      }
      // Ctrl+1 / Cmd+1: Zoom to fit
      if ((e.ctrlKey || e.metaKey) && e.code === "Digit1") {
        e.preventDefault();
        const fit = computeFitZoomPan();
        if (fit) {
          zoomRef.current = fit.zoom;
          panRef.current = fit.pan;
          initialFitZoomRef.current = fit.zoom;
          dirtyRef.current = true;
        }
      }
    }
    function onKeyUp(e: KeyboardEvent) {
      if (e.code === "Space") {
        isSpaceHeld.current = false;
        updateCursor();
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
    // Middle mouse button → pan
    if (e.button === 1) {
      e.preventDefault();
      dragRef.current = {
        type: "pan",
        startMouse: { x: e.clientX, y: e.clientY },
        startPositions: new Map(),
        hasMoved: false,
      };
      canvasRef.current?.setPointerCapture(e.pointerId);
      updateCursor();
      return;
    }
    if (e.button !== 0) return;
    const dpr = window.devicePixelRatio || 1;

    // Pan mode (spacebar held)
    if (isSpaceHeld.current) {
      dragRef.current = {
        type: "pan",
        startMouse: { x: e.clientX, y: e.clientY },
        startPositions: new Map(),
        hasMoved: false,
      };
      canvasRef.current?.setPointerCapture(e.pointerId);
      updateCursor();
      return;
    }

    // Hit test
    const rect = canvasRef.current!.getBoundingClientRect();
    const screenX = e.clientX - rect.left;
    const screenY = e.clientY - rect.top;

    const hitNode = hitTestPoint(screenX, screenY, zoomRef.current, panRef.current, dpr, 5000);

    if (hitNode) {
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
      const state = sceneNodeStore.state;
      for (const id of selectedArr) {
        const node = state.nodes.get(id);
        if (node) {
          startPositions.set(id, { x: node.bounds.x, y: node.bounds.y });
        }
      }

      dragRef.current = {
        type: "move",
        startMouse: { x: e.clientX, y: e.clientY },
        startPositions,
        hasMoved: false,
      };
      canvasRef.current?.setPointerCapture(e.pointerId);
    } else {
      if (!e.shiftKey) {
        clearSelection();
      }
    }
  }

  function handlePointerMove(e: React.PointerEvent<HTMLCanvasElement>) {
    const drag = dragRef.current;
    if (drag.type === "none") return;

    const dpr = window.devicePixelRatio || 1;
    const dx = e.clientX - drag.startMouse.x;
    const dy = e.clientY - drag.startMouse.y;
    const hasMoved = drag.hasMoved || Math.abs(dx) > DRAG_THRESHOLD || Math.abs(dy) > DRAG_THRESHOLD;

    if (drag.type === "pan") {
      panRef.current = {
        x: panRef.current.x + e.movementX * dpr / zoomRef.current,
        y: panRef.current.y + e.movementY * dpr / zoomRef.current,
      };
      dragRef.current = { ...drag, hasMoved: true };
      dirtyRef.current = true;
      updateCursor();
      return;
    }

    if (drag.type === "move" && hasMoved) {
      // Compute world delta from total mouse movement
      const worldDelta = screenDeltaToWorld(dx, dy, zoomRef.current, dpr);

      // Batch update all selected node positions in a single store update
      const positions = new Map<string, { x: number; y: number }>();
      for (const [id, startPos] of drag.startPositions) {
        positions.set(id, {
          x: startPos.x + worldDelta.x,
          y: startPos.y + worldDelta.y,
        });
      }
      setNodePositions(positions);

      dragRef.current = { ...drag, hasMoved: true };
      updateCursor();
    }
  }

  function handlePointerUp() {
    dragRef.current = EMPTY_DRAG;
    updateCursor();
  }

  return (
    <div style={{ width: "100%", height: "100%", display: "flex", flexDirection: "column", background: "#1e1e1e", color: "#fff", fontFamily: "-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif" }}>
      {/* Canvas */}
      <div ref={containerRef} style={{ flex: 1, position: "relative", overflow: "hidden" }}>
        <canvas
          ref={canvasRef}
          style={{ width: "100%", height: "100%", display: "block" }}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onMouseDown={(e) => { if (e.button === 1) e.preventDefault(); }}
        />
        {nodeCount === 0 && (
          <div style={{ position: "absolute", inset: 0, display: "flex", alignItems: "center", justifyContent: "center", color: "#555", fontSize: 13, pointerEvents: "none" }}>
            Nothing selected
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
