import type { CanvasEngine, ViewportSnapshot } from "./CanvasEngine";

type DragCursor = "pan" | "move" | null;

/**
 * Owns zoom/pan state, the wheel/key listeners, and cursor styling.
 * Every mutation calls engine.markDirty() so the engine's RAF loop
 * repaints on the next frame.
 */
export class ViewportController {
  private canvas: HTMLCanvasElement;
  private container: HTMLDivElement;
  private engine: CanvasEngine;

  private zoom = 1;
  private panX = 0;
  private panY = 0;
  /** Zoom applied the last time we fit-to-content; used to scale min/max zoom. */
  private initialFitZoom = 1;

  private spaceHeld = false;
  /** Latest drag cursor requested by DragController; null => use default/grab. */
  private dragCursor: DragCursor = null;

  private onWheel = this.handleWheel.bind(this);
  private onKeyDown = this.handleKeyDown.bind(this);
  private onKeyUp = this.handleKeyUp.bind(this);

  constructor(canvas: HTMLCanvasElement, container: HTMLDivElement, engine: CanvasEngine) {
    this.canvas = canvas;
    this.container = container;
    this.engine = engine;
  }

  attach(): void {
    this.canvas.addEventListener("wheel", this.onWheel, { passive: false });
    window.addEventListener("keydown", this.onKeyDown);
    window.addEventListener("keyup", this.onKeyUp);
  }

  detach(): void {
    this.canvas.removeEventListener("wheel", this.onWheel);
    window.removeEventListener("keydown", this.onKeyDown);
    window.removeEventListener("keyup", this.onKeyUp);
  }

  snapshot(): ViewportSnapshot {
    return { zoom: this.zoom, panX: this.panX, panY: this.panY };
  }

  isSpaceHeld(): boolean {
    return this.spaceHeld;
  }

  /**
   * Apply a world-space pan delta computed in screen units. The caller already
   * accounts for DPR and current zoom.
   */
  applyPan(dx: number, dy: number): void {
    this.panX += dx;
    this.panY += dy;
    this.engine.markDirty();
  }

  /**
   * Set the cursor for an active drag. Pass null when the drag ends; the
   * resolver picks grabbing > grab > move > default in priority order.
   */
  setDragCursor(cursor: DragCursor): void {
    this.dragCursor = cursor;
    this.updateCursor();
  }

  /** Fit content to viewport; called on import and on Cmd/Ctrl+1. */
  fit(): void {
    const fit = this.computeFit();
    if (!fit) return;
    this.zoom = fit.zoom;
    this.panX = fit.pan.x;
    this.panY = fit.pan.y;
    this.initialFitZoom = fit.zoom;
    this.engine.markDirty();
  }

  private computeFit(): { zoom: number; pan: { x: number; y: number } } | null {
    const cb = this.engine.getContentBounds();
    if (!cb) return null;
    const dpr = window.devicePixelRatio || 1;
    const canvasW = Math.floor(this.canvas.clientWidth * dpr);
    const canvasH = Math.floor(this.canvas.clientHeight * dpr);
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

  private handleWheel(e: WheelEvent): void {
    e.preventDefault();
    const dpr = window.devicePixelRatio || 1;
    const rect = this.canvas.getBoundingClientRect();
    const mouseX = (e.clientX - rect.left) * dpr;
    const mouseY = (e.clientY - rect.top) * dpr;

    if (e.ctrlKey || e.metaKey) {
      // Zoom (trackpad pinch or Ctrl+scroll)
      const factor = Math.exp(-e.deltaY * 0.002);
      const oldZoom = this.zoom;
      const minZoom = 0.02 * this.initialFitZoom;
      const maxZoom = 256 * this.initialFitZoom;
      const newZoom = Math.max(minZoom, Math.min(maxZoom, oldZoom * factor));
      // Pin world point under cursor
      this.panX += mouseX * (1 / newZoom - 1 / oldZoom);
      this.panY += mouseY * (1 / newZoom - 1 / oldZoom);
      this.zoom = newZoom;
    } else {
      // Pan (trackpad two-finger or mouse scroll) — 1:1 visual movement
      this.panX -= (e.deltaX * dpr) / this.zoom;
      this.panY -= (e.deltaY * dpr) / this.zoom;
    }
    this.engine.markDirty();
  }

  private handleKeyDown(e: KeyboardEvent): void {
    if (e.code === "Space" && !e.repeat) {
      e.preventDefault();
      this.spaceHeld = true;
      this.updateCursor();
    }
    if ((e.ctrlKey || e.metaKey) && e.code === "Digit1") {
      e.preventDefault();
      this.fit();
    }
  }

  private handleKeyUp(e: KeyboardEvent): void {
    if (e.code === "Space") {
      this.spaceHeld = false;
      this.updateCursor();
    }
  }

  private updateCursor(): void {
    if (this.dragCursor === "pan") this.container.style.cursor = "grabbing";
    else if (this.spaceHeld) this.container.style.cursor = "grab";
    else if (this.dragCursor === "move") this.container.style.cursor = "move";
    else this.container.style.cursor = "default";
  }
}
