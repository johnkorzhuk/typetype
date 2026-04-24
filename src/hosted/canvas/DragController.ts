import type { ViewportController } from "./ViewportController";
import {
  sceneNodeStore,
  selectNode,
  clearSelection,
  getSelectedIds,
  setNodePositions,
} from "../scene/scene-node-store";
import { hitTestPoint, screenDeltaToWorld } from "../scene/hit-testing";

const DRAG_THRESHOLD = 3;
const PERSPECTIVE_DISTANCE = 5000;

interface DragState {
  type: "none" | "pan" | "move";
  startMouse: { x: number; y: number };
  startPositions: Map<string, { x: number; y: number }>;
  hasMoved: boolean;
}

const EMPTY_DRAG: DragState = {
  type: "none",
  startMouse: { x: 0, y: 0 },
  startPositions: new Map(),
  hasMoved: false,
};

/**
 * Owns pointer input on the canvas: click-to-select, drag-to-move,
 * middle-mouse pan, space+LMB pan. Mutations go through the scene store
 * (triggering the engine's dirty flag via its store subscription) or via
 * viewport.applyPan for camera moves.
 */
export class DragController {
  private canvas: HTMLCanvasElement;
  private viewport: ViewportController;

  private drag: DragState = EMPTY_DRAG;

  private onPointerDown = this.handlePointerDown.bind(this);
  private onPointerMove = this.handlePointerMove.bind(this);
  private onPointerUp = this.handlePointerUp.bind(this);
  private onMouseDown = this.handleMouseDown.bind(this);

  // Store mutations (select/move) flow through sceneNodeStore, which the
  // engine subscribes to — so we don't need an engine handle here. Camera
  // pans go through viewport.applyPan which marks the engine dirty.
  constructor(canvas: HTMLCanvasElement, viewport: ViewportController) {
    this.canvas = canvas;
    this.viewport = viewport;
  }

  attach(): void {
    this.canvas.addEventListener("pointerdown", this.onPointerDown);
    this.canvas.addEventListener("pointermove", this.onPointerMove);
    this.canvas.addEventListener("pointerup", this.onPointerUp);
    // Prevent middle-click autoscroll on some browsers.
    this.canvas.addEventListener("mousedown", this.onMouseDown);
  }

  detach(): void {
    this.canvas.removeEventListener("pointerdown", this.onPointerDown);
    this.canvas.removeEventListener("pointermove", this.onPointerMove);
    this.canvas.removeEventListener("pointerup", this.onPointerUp);
    this.canvas.removeEventListener("mousedown", this.onMouseDown);
  }

  private handleMouseDown(e: MouseEvent): void {
    if (e.button === 1) e.preventDefault();
  }

  private handlePointerDown(e: PointerEvent): void {
    // Middle mouse button → pan
    if (e.button === 1) {
      e.preventDefault();
      this.beginPan(e);
      return;
    }
    if (e.button !== 0) return;

    // Space + LMB → pan
    if (this.viewport.isSpaceHeld()) {
      this.beginPan(e);
      return;
    }

    // Hit test
    const rect = this.canvas.getBoundingClientRect();
    const screenX = e.clientX - rect.left;
    const screenY = e.clientY - rect.top;
    const dpr = window.devicePixelRatio || 1;
    const vp = this.viewport.snapshot();
    const hitNode = hitTestPoint(
      screenX, screenY,
      vp.zoom, { x: vp.panX, y: vp.panY },
      dpr, PERSPECTIVE_DISTANCE,
    );

    if (hitNode) {
      if (!e.shiftKey) {
        const selectedArr = getSelectedIds();
        if (!selectedArr.includes(hitNode.id)) {
          selectNode(hitNode.id, false);
        }
      } else {
        selectNode(hitNode.id, true);
      }

      const startPositions = new Map<string, { x: number; y: number }>();
      const selectedArr = getSelectedIds();
      const state = sceneNodeStore.state;
      for (const id of selectedArr) {
        const node = state.nodes.get(id);
        if (node) startPositions.set(id, { x: node.bounds.x, y: node.bounds.y });
      }

      this.drag = {
        type: "move",
        startMouse: { x: e.clientX, y: e.clientY },
        startPositions,
        hasMoved: false,
      };
      this.canvas.setPointerCapture(e.pointerId);
    } else if (!e.shiftKey) {
      clearSelection();
    }
  }

  private beginPan(e: PointerEvent): void {
    this.drag = {
      type: "pan",
      startMouse: { x: e.clientX, y: e.clientY },
      startPositions: new Map(),
      hasMoved: false,
    };
    this.canvas.setPointerCapture(e.pointerId);
    this.viewport.setDragCursor("pan");
  }

  private handlePointerMove(e: PointerEvent): void {
    const drag = this.drag;
    if (drag.type === "none") return;

    const dpr = window.devicePixelRatio || 1;
    const dx = e.clientX - drag.startMouse.x;
    const dy = e.clientY - drag.startMouse.y;
    const hasMoved = drag.hasMoved || Math.abs(dx) > DRAG_THRESHOLD || Math.abs(dy) > DRAG_THRESHOLD;

    if (drag.type === "pan") {
      const vp = this.viewport.snapshot();
      this.viewport.applyPan(
        (e.movementX * dpr) / vp.zoom,
        (e.movementY * dpr) / vp.zoom,
      );
      this.drag = { ...drag, hasMoved: true };
      return;
    }

    if (drag.type === "move" && hasMoved) {
      const vp = this.viewport.snapshot();
      const worldDelta = screenDeltaToWorld(dx, dy, vp.zoom, dpr);
      const positions = new Map<string, { x: number; y: number }>();
      for (const [id, startPos] of drag.startPositions) {
        positions.set(id, {
          x: startPos.x + worldDelta.x,
          y: startPos.y + worldDelta.y,
        });
      }
      setNodePositions(positions);

      this.drag = { ...drag, hasMoved: true };
      this.viewport.setDragCursor("move");
    }
  }

  private handlePointerUp(): void {
    this.drag = EMPTY_DRAG;
    this.viewport.setDragCursor(null);
  }
}
