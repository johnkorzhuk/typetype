import { SlugRenderer } from "./slug-renderer";
import type { ShapeInstance, SlugRendererOptions } from "./slug-renderer";
import { RasterRenderer, pngToTexture } from "./raster-renderer";
import type { RasterInstance } from "./raster-renderer";
import { processGeometryForGPU } from "./path-to-quadratic";
import type { GPUShapeData } from "./path-to-quadratic";
import type { SerializedNode } from "@/shared/messages";
import {
  sceneNodeStore,
  importNodes as storeImportNodes,
  clearAllNodes,
} from "../scene/scene-node-store";
import type { RectangleSceneNode } from "../scene/types";

export type ViewportSnapshot = { zoom: number; panX: number; panY: number };
export type Bounds = { minX: number; minY: number; maxX: number; maxY: number };

interface SceneShapeData {
  shapeIndex: number;
  color: [number, number, number, number];
  clipRect: [number, number, number, number] | null;
  offsetX: number;
  offsetY: number;
}

interface SceneRasterData {
  x: number;
  y: number;
  width: number;
  height: number;
  texture: GPUTexture;
  clipRect: [number, number, number, number] | null;
}

interface DrawBatch {
  kind: "shape" | "raster";
  firstInstance: number;
  count: number;
}

export interface CanvasEngineOptions {
  /** Called after importNodes finishes successfully (use for fit-to-content). */
  onContentChanged?: () => void;
}

/**
 * Owns the GPU renderers, imported scene data, and the RAF loop. The engine
 * reads a viewport snapshot on each dirty tick from the getViewport callback
 * — the ViewportController stays the source of truth for zoom/pan without any
 * cross-wiring or stale closures.
 */
export class CanvasEngine {
  private canvas: HTMLCanvasElement;
  private getViewport: () => ViewportSnapshot;
  private options: CanvasEngineOptions;

  private device: GPUDevice | null = null;
  private slug: SlugRenderer | null = null;
  private raster: RasterRenderer | null = null;

  private shapeDataMap = new Map<string, SceneShapeData>();
  private rasterDataMap = new Map<string, SceneRasterData>();
  private gpuData: GPUShapeData | null = null;
  private drawOrder: Array<{ kind: "shape" | "raster"; id: string }> = [];
  private contentBounds: Bounds | null = null;

  private dirty = false;
  private rafId: number | null = null;
  private unsubscribeStore: (() => void) | null = null;
  private destroyed = false;

  constructor(
    canvas: HTMLCanvasElement,
    getViewport: () => ViewportSnapshot,
    options: CanvasEngineOptions = {},
  ) {
    this.canvas = canvas;
    this.getViewport = getViewport;
    this.options = options;
  }

  async init(): Promise<void> {
    const device = await initWebGPU();
    if (this.destroyed) {
      device.destroy();
      return;
    }
    this.device = device;
    this.slug = new SlugRenderer(device, this.canvas);
    this.raster = new RasterRenderer(
      device,
      this.canvas,
      navigator.gpu.getPreferredCanvasFormat(),
    );

    // Any scene-store mutation (import, drag, selection) marks a redraw.
    // Replaces the old useEffect-on-useStore round-trip through React.
    this.unsubscribeStore = sceneNodeStore.subscribe(() => this.markDirty());

    const tick = () => {
      if (this.destroyed) return;
      if (this.dirty) {
        this.dirty = false;
        this.render();
      }
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  isReady(): boolean {
    return this.slug !== null && this.device !== null;
  }

  markDirty(): void {
    this.dirty = true;
  }

  getContentBounds(): Bounds | null {
    return this.contentBounds;
  }

  destroy(): void {
    this.destroyed = true;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.unsubscribeStore?.();
    this.unsubscribeStore = null;

    for (const r of this.rasterDataMap.values()) r.texture.destroy();
    this.rasterDataMap.clear();
    this.shapeDataMap.clear();
    this.drawOrder = [];
    this.gpuData = null;

    this.slug?.destroy();
    this.raster?.destroy();
    this.slug = null;
    this.raster = null;

    this.device?.destroy();
    this.device = null;
  }

  async importNodes(nodes: SerializedNode[]): Promise<void> {
    if (!this.slug || !this.device) return;

    // Free old textures before clearing maps.
    for (const r of this.rasterDataMap.values()) r.texture.destroy();
    clearAllNodes();
    this.shapeDataMap.clear();
    this.rasterDataMap.clear();
    this.drawOrder = [];

    const shapes: Array<{
      type: "vector-network" | "svg-paths";
      vertices?: Array<{ x: number; y: number }>;
      segments?: Array<{ start: number; end: number; tangentStart: { x: number; y: number }; tangentEnd: { x: number; y: number } }>;
      paths?: Array<{ data: string }>;
      transform?: [[number, number, number], [number, number, number]];
    }> = [];
    const shapeIds: string[] = [];
    const shapeColors: Array<[number, number, number, number]> = [];
    const shapeClipRects: Array<[number, number, number, number] | null> = [];

    const rasterPending: Array<{
      id: string;
      png: Uint8Array;
      x: number;
      y: number;
      width: number;
      height: number;
      clipRect: [number, number, number, number] | null;
    }> = [];

    const collect = (
      node: SerializedNode,
      clipRect: [number, number, number, number] | null = null,
    ) => {
      if (node.kind === "shape") {
        const geom = node.geometry;
        if (geom.type === "vector-network" || geom.type === "svg-paths") {
          const t = node.transform.absoluteTransform;
          shapes.push(
            geom.type === "vector-network"
              ? { type: "vector-network", vertices: geom.vertices, segments: geom.segments, transform: t }
              : { type: "svg-paths", paths: geom.paths, transform: t },
          );
          shapeIds.push(node.id);
          shapeClipRects.push(clipRect);

          const fill = node.fills[0];
          if (fill && fill.type === "SOLID" && fill.color) {
            shapeColors.push([fill.color.r, fill.color.g, fill.color.b, fill.opacity ?? 1]);
          } else {
            shapeColors.push([0.8, 0.8, 0.8, 1]);
          }
          this.drawOrder.push({ kind: "shape", id: node.id });
        }
      } else if (node.kind === "raster-fallback") {
        const wb = node.worldBounds;
        rasterPending.push({
          id: node.id, png: node.png,
          x: wb.x, y: wb.y, width: wb.width, height: wb.height,
          clipRect,
        });
        this.drawOrder.push({ kind: "raster", id: node.id });
      } else if (node.kind === "frame" || node.kind === "group") {
        let childClip = clipRect;

        if (node.kind === "frame" && node.clipsContent) {
          const ft = node.transform.absoluteTransform;
          const fx = ft[0][2];
          const fy = ft[1][2];
          const newClip: [number, number, number, number] = [fx, fy, fx + node.transform.width, fy + node.transform.height];
          childClip = childClip
            ? [Math.max(childClip[0], newClip[0]), Math.max(childClip[1], newClip[1]), Math.min(childClip[2], newClip[2]), Math.min(childClip[3], newClip[3])]
            : newClip;
        }

        if (node.kind === "group" && node.maskBounds) {
          const mb = node.maskBounds;
          const newClip: [number, number, number, number] = [mb.x, mb.y, mb.x + mb.width, mb.y + mb.height];
          childClip = childClip
            ? [Math.max(childClip[0], newClip[0]), Math.max(childClip[1], newClip[1]), Math.min(childClip[2], newClip[2]), Math.min(childClip[3], newClip[3])]
            : newClip;
        }

        for (const child of node.children) collect(child, childClip);
      }
    };

    for (const node of nodes) collect(node);

    const sceneNodes: RectangleSceneNode[] = [];
    let bounds: Bounds | null = null;
    const expand = (x: number, y: number, x2: number, y2: number) => {
      bounds = bounds
        ? { minX: Math.min(bounds.minX, x), minY: Math.min(bounds.minY, y), maxX: Math.max(bounds.maxX, x2), maxY: Math.max(bounds.maxY, y2) }
        : { minX: x, minY: y, maxX: x2, maxY: y2 };
    };

    const droppedShapeIds = new Set<string>();
    if (shapes.length > 0) {
      const gpuData = processGeometryForGPU(shapes);
      this.gpuData = gpuData;
      this.slug.uploadShapes(gpuData);

      for (let i = 0; i < shapeIds.length; i++) {
        const id = shapeIds[i]!;
        const color = shapeColors[i]!;
        const view = new DataView(gpuData.glyphData.buffer, i * 48);
        const curveCount = view.getUint32(4, true);
        const bboxMinX = view.getFloat32(24, true);
        const bboxMinY = view.getFloat32(28, true);
        const bboxMaxX = view.getFloat32(32, true);
        const bboxMaxY = view.getFloat32(36, true);

        if (curveCount === 0) {
          droppedShapeIds.add(id);
          continue;
        }

        const ox = gpuData.offsets[i * 2]!;
        const oy = gpuData.offsets[i * 2 + 1]!;
        const worldMinX = bboxMinX + ox;
        const worldMinY = bboxMinY + oy;
        const worldMaxX = bboxMaxX + ox;
        const worldMaxY = bboxMaxY + oy;

        sceneNodes.push({
          id, type: "RECTANGLE", name: `Shape ${i}`,
          bounds: { x: worldMinX, y: worldMinY, width: worldMaxX - worldMinX, height: worldMaxY - worldMinY },
          scaleX: 1, scaleY: 1,
          boundsMirroredX: false, boundsMirroredY: false,
          rotation: 0, rotationX: 0, rotationY: 0,
          visible: true, locked: false, parentId: null,
          fill: color,
        });

        this.shapeDataMap.set(id, {
          shapeIndex: i, color,
          clipRect: shapeClipRects[i] ?? null,
          offsetX: ox, offsetY: oy,
        });
        expand(worldMinX, worldMinY, worldMaxX, worldMaxY);
      }
    } else {
      this.gpuData = null;
    }

    // Decode each PNG independently so one bad image doesn't kill the whole import.
    const decoded = await Promise.all(
      rasterPending.map((r) =>
        pngToTexture(this.device!, r.png).catch((e) => {
          console.error(`[typetype] Failed to decode raster "${r.id}":`, e);
          return null;
        }),
      ),
    );
    if (this.destroyed) return;

    const failedRasterIds = new Set<string>();
    for (let i = 0; i < rasterPending.length; i++) {
      const r = rasterPending[i]!;
      const tex = decoded[i];
      if (!tex) { failedRasterIds.add(r.id); continue; }
      this.rasterDataMap.set(r.id, {
        x: r.x, y: r.y, width: r.width, height: r.height,
        texture: tex, clipRect: r.clipRect,
      });
      sceneNodes.push({
        id: r.id, type: "RECTANGLE", name: "Image",
        bounds: { x: r.x, y: r.y, width: r.width, height: r.height },
        scaleX: 1, scaleY: 1,
        boundsMirroredX: false, boundsMirroredY: false,
        rotation: 0, rotationX: 0, rotationY: 0,
        visible: true, locked: false, parentId: null,
        fill: [0.5, 0.5, 0.5, 1],
      });
      expand(r.x, r.y, r.x + r.width, r.y + r.height);
    }

    if (failedRasterIds.size > 0 || droppedShapeIds.size > 0) {
      this.drawOrder = this.drawOrder.filter(
        (e) =>
          !(e.kind === "raster" && failedRasterIds.has(e.id)) &&
          !(e.kind === "shape" && droppedShapeIds.has(e.id)),
      );
    }

    if (sceneNodes.length === 0) {
      this.contentBounds = null;
      this.markDirty();
      return;
    }

    storeImportNodes(sceneNodes);
    this.contentBounds = bounds;
    this.options.onContentChanged?.();
    this.markDirty();
  }

  private render(): void {
    const slug = this.slug;
    const raster = this.raster;
    const device = this.device;
    const state = sceneNodeStore.state;

    if (!slug || !device) return;
    if (state.nodes.size === 0 || this.drawOrder.length === 0) {
      slug.clear();
      return;
    }

    const vp = this.getViewport();
    const options: SlugRendererOptions = {
      zoom: vp.zoom,
      panX: vp.panX,
      panY: vp.panY,
      backgroundColor: [0.12, 0.12, 0.12, 1],
      nodeScaleY: 1,
      nodeCenterY: 0,
    };

    const shapeInstances: ShapeInstance[] = [];
    const rasterInstances: RasterInstance[] = [];
    const batches: DrawBatch[] = [];

    for (const entry of this.drawOrder) {
      const node = state.nodes.get(entry.id);
      if (!node) continue;

      if (entry.kind === "shape") {
        const data = this.shapeDataMap.get(entry.id);
        if (!data) continue;
        const idx = shapeInstances.length;
        shapeInstances.push({
          shapeIndex: data.shapeIndex,
          x: data.offsetX, y: data.offsetY,
          color: data.color,
          clipRect: data.clipRect ?? undefined,
        });
        const last = batches[batches.length - 1];
        if (last && last.kind === "shape") last.count++;
        else batches.push({ kind: "shape", firstInstance: idx, count: 1 });
      } else {
        const data = this.rasterDataMap.get(entry.id);
        if (!data) continue;
        const idx = rasterInstances.length;
        rasterInstances.push({
          x: data.x, y: data.y,
          width: data.width, height: data.height,
          texture: data.texture,
          clipRect: data.clipRect ?? undefined,
        });
        const last = batches[batches.length - 1];
        if (last && last.kind === "raster") last.count++;
        else batches.push({ kind: "raster", firstInstance: idx, count: 1 });
      }
    }

    if (batches.length === 0) {
      slug.clear();
      return;
    }

    slug.ensureSize();
    slug.prepareFrame(options);
    if (this.gpuData && shapeInstances.length > 0) {
      slug.uploadInstances(shapeInstances);
    }
    if (raster) {
      raster.prepareFrame({ zoom: vp.zoom, panX: vp.panX, panY: vp.panY });
      raster.uploadInstances(rasterInstances);
    }

    const encoder = device.createCommandEncoder();
    const view = slug.getCanvasContext().getCurrentTexture().createView();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view,
        clearValue: {
          r: options.backgroundColor[0],
          g: options.backgroundColor[1],
          b: options.backgroundColor[2],
          a: options.backgroundColor[3],
        },
        loadOp: "clear",
        storeOp: "store",
      }],
    });

    for (const batch of batches) {
      if (batch.kind === "shape") {
        slug.recordDraws(pass, batch.firstInstance, batch.count);
      } else if (raster) {
        raster.recordDraws(pass, batch.firstInstance, batch.count);
      }
    }
    pass.end();
    device.queue.submit([encoder.finish()]);
  }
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
