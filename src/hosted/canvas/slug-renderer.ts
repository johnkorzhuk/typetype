/**
 * Standalone Slug renderer for arbitrary vector shapes.
 *
 * Performance-focused design:
 * - Single draw call per frame (per-instance color, no multi-pass)
 * - Pre-allocated staging buffers (no per-frame allocations)
 * - Band-accelerated fragment shader (O(√n) per pixel)
 * - ResizeObserver for canvas resize (not polled every frame)
 */

import { SLUG_SHADER_CODE } from "./slug-shader";
import type { GPUShapeData } from "./path-to-quadratic";

export interface SlugRendererOptions {
  zoom: number;
  panX: number;
  panY: number;
  backgroundColor: [number, number, number, number];
  /** If provided, auto-fit zoom to show this bounding box */
  contentBounds?: { minX: number; minY: number; maxX: number; maxY: number };
  /** Y-axis scale: 1 for font data (Y-up), -1 for screen data (Y-down, Figma) */
  nodeScaleY?: number;
  /** Center point for the Y-flip */
  nodeCenterY?: number;
}

export interface ShapeInstance {
  /** Index into the glyph data array (which shape to render) */
  shapeIndex: number;
  /** Position in canvas coordinates */
  x: number;
  y: number;
  /** Per-instance color [r, g, b, a] in 0-1 range */
  color: [number, number, number, number];
  /** World-space clip rect [minX, minY, maxX, maxY]. Pixels outside are discarded. */
  clipRect?: [number, number, number, number];
}

// Instance stride: 48 bytes (glyph_id u32, x f32, y f32, _pad f32, color vec4<f32>, clip_rect vec4<f32>)
const INSTANCE_STRIDE_BYTES = 48;
const INSTANCE_STRIDE_F32 = 12;

export class SlugRenderer {
  private device: GPUDevice;
  private context: GPUCanvasContext;
  private canvas: HTMLCanvasElement;
  private pipeline: GPURenderPipeline | null = null;
  private uniformBuffer: GPUBuffer | null = null;
  private instanceBuffer: GPUBuffer | null = null;
  private curveBuffer: GPUBuffer | null = null;
  private glyphDataBuffer: GPUBuffer | null = null;
  private bandBuffer: GPUBuffer | null = null;
  private bandIndicesBuffer: GPUBuffer | null = null;
  private bindGroup: GPUBindGroup | null = null;
  private depthTexture: GPUTexture | null = null;
  private msaaTexture: GPUTexture | null = null;
  private canvasFormat: GPUTextureFormat;
  private shapeData: GPUShapeData | null = null;
  private maxInstances = 4096;

  // Pre-allocated staging buffers (reused every frame)
  private uniformStaging = new Float32Array(40);
  private instanceStaging: ArrayBuffer;
  private instanceStagingF32: Float32Array;
  private instanceStagingU32: Uint32Array;

  // ResizeObserver for efficient canvas resize detection
  private resizeObserver: ResizeObserver | null = null;
  private needsResize = true;

  constructor(device: GPUDevice, canvas: HTMLCanvasElement) {
    this.device = device;
    this.canvas = canvas;
    this.canvasFormat = navigator.gpu.getPreferredCanvasFormat();

    // Pre-allocate instance staging buffer
    this.instanceStaging = new ArrayBuffer(this.maxInstances * INSTANCE_STRIDE_BYTES);
    this.instanceStagingF32 = new Float32Array(this.instanceStaging);
    this.instanceStagingU32 = new Uint32Array(this.instanceStaging);

    this.context = canvas.getContext("webgpu")!;
    this.context.configure({
      device,
      format: this.canvasFormat,
      alphaMode: "premultiplied",
    });

    this.createPipeline();
    this.createStaticBuffers();
    this.createDepthAndMSAA();

    // Use ResizeObserver instead of polling every frame
    this.resizeObserver = new ResizeObserver(() => {
      this.needsResize = true;
    });
    this.resizeObserver.observe(canvas);
  }

  private createPipeline(): void {
    const shaderModule = this.device.createShaderModule({
      code: SLUG_SHADER_CODE,
    });

    this.pipeline = this.device.createRenderPipeline({
      layout: "auto",
      vertex: {
        module: shaderModule,
        entryPoint: "vs_main",
      },
      fragment: {
        module: shaderModule,
        entryPoint: "fs_main",
        targets: [{
          format: this.canvasFormat,
          blend: {
            color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha" },
            alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
          },
        }],
      },
      primitive: {
        topology: "triangle-list",
      },
      depthStencil: {
        format: "depth24plus",
        depthWriteEnabled: true,
        depthCompare: "less-equal",
      },
      multisample: {
        count: 4,
      },
    });
  }

  private createStaticBuffers(): void {
    this.uniformBuffer = this.device.createBuffer({
      size: 160, // 40 floats * 4 bytes
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.instanceBuffer = this.device.createBuffer({
      size: this.maxInstances * INSTANCE_STRIDE_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
  }

  private createDepthAndMSAA(): void {
    const w = Math.max(1, this.canvas.width);
    const h = Math.max(1, this.canvas.height);

    this.depthTexture?.destroy();
    this.depthTexture = this.device.createTexture({
      size: [w, h],
      format: "depth24plus",
      sampleCount: 4,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });

    this.msaaTexture?.destroy();
    this.msaaTexture = this.device.createTexture({
      size: [w, h],
      format: this.canvasFormat,
      sampleCount: 4,
      usage: GPUTextureUsage.RENDER_ATTACHMENT,
    });
  }

  /**
   * Upload shape data to GPU buffers.
   */
  uploadShapes(data: GPUShapeData): void {
    this.shapeData = data;

    // Recreate buffers with correct sizes
    this.curveBuffer?.destroy();
    this.curveBuffer = this.device.createBuffer({
      size: Math.max(64, data.curveData.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.curveBuffer, 0, new Float32Array(data.curveData));

    this.glyphDataBuffer?.destroy();
    this.glyphDataBuffer = this.device.createBuffer({
      size: Math.max(64, data.glyphData.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.glyphDataBuffer, 0, new Float32Array(data.glyphData));

    this.bandBuffer?.destroy();
    this.bandBuffer = this.device.createBuffer({
      size: Math.max(64, data.bandData.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.bandBuffer, 0, new Float32Array(data.bandData));

    this.bandIndicesBuffer?.destroy();
    this.bandIndicesBuffer = this.device.createBuffer({
      size: Math.max(64, data.bandIndices.byteLength),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this.bandIndicesBuffer, 0, new Uint32Array(data.bandIndices));

    // Bind ALL 6 buffers including bands for O(√n) fragment shader
    this.bindGroup = this.device.createBindGroup({
      layout: this.pipeline!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer! } },
        { binding: 1, resource: { buffer: this.instanceBuffer! } },
        { binding: 2, resource: { buffer: this.glyphDataBuffer } },
        { binding: 3, resource: { buffer: this.curveBuffer } },
        { binding: 4, resource: { buffer: this.bandBuffer } },
        { binding: 5, resource: { buffer: this.bandIndicesBuffer } },
      ],
    });
  }

  /**
   * Render all shape instances in a single draw call.
   * Instances carry their own color — no multi-pass needed.
   */
  render(instances: ShapeInstance[], options: SlugRendererOptions): void {
    if (!this.pipeline || !this.bindGroup || !this.shapeData) return;
    if (instances.length === 0) return;

    // Handle canvas resize (only when ResizeObserver fires)
    if (this.needsResize) {
      this.needsResize = false;
      const dpr = window.devicePixelRatio || 1;
      const displayW = Math.floor(this.canvas.clientWidth * dpr);
      const displayH = Math.floor(this.canvas.clientHeight * dpr);
      if (this.canvas.width !== displayW || this.canvas.height !== displayH) {
        this.canvas.width = displayW;
        this.canvas.height = displayH;
        this.createDepthAndMSAA();
      }
    }

    // Fill uniform staging buffer (reused, no allocation)
    const u = this.uniformStaging;
    u.fill(0);

    // Compute base zoom/pan from content bounds (auto-fit), then apply user zoom/pan on top
    let baseZoom = 1;
    let basePanX = 0;
    let basePanY = 0;

    if (options.contentBounds) {
      const cb = options.contentBounds;
      const contentW = cb.maxX - cb.minX;
      const contentH = cb.maxY - cb.minY;
      const padding = 40;
      const availW = this.canvas.width - 2 * padding;
      const availH = this.canvas.height - 2 * padding;

      if (contentW > 0 && contentH > 0) {
        baseZoom = Math.min(availW / contentW, availH / contentH);
        const contentCenterX = (cb.minX + cb.maxX) / 2;
        const contentCenterY = (cb.minY + cb.maxY) / 2;
        basePanX = (this.canvas.width / 2) / baseZoom - contentCenterX;
        basePanY = (this.canvas.height / 2) / baseZoom - contentCenterY;
      }
    }

    const totalZoom = baseZoom * options.zoom;
    const totalPanX = basePanX + options.panX;
    const totalPanY = basePanY + options.panY;

    // View transform matrix
    u[0] = totalZoom; u[5] = totalZoom; u[10] = 1; u[15] = 1;
    u[12] = totalPanX * totalZoom;
    u[13] = totalPanY * totalZoom;
    // Canvas dimensions
    u[16] = this.canvas.width;
    u[17] = this.canvas.height;
    // Font size / units per em — for shapes we use 1:1
    u[18] = 1.0;  // fontSize
    u[19] = 1.0;  // unitsPerEm
    // Color (fallback, overridden by per-instance color)
    u[20] = 1; u[21] = 1; u[22] = 1; u[23] = 1;
    // Background
    u[24] = options.backgroundColor[0]; u[25] = options.backgroundColor[1];
    u[26] = options.backgroundColor[2]; u[27] = options.backgroundColor[3];
    // Scale
    u[28] = 1;
    u[29] = options.nodeScaleY ?? 1;
    u[30] = 0;
    u[31] = options.nodeCenterY ?? 0;
    // Perspective
    u[35] = 5000;

    this.device.queue.writeBuffer(this.uniformBuffer!, 0, u);

    // Fill instance staging buffer (reused, no allocation)
    const count = Math.min(instances.length, this.maxInstances);
    const iU32 = this.instanceStagingU32;
    const iF32 = this.instanceStagingF32;

    for (let i = 0; i < count; i++) {
      const inst = instances[i]!;
      const offset = i * INSTANCE_STRIDE_F32;
      iU32[offset] = inst.shapeIndex;        // glyph_id (u32)
      iF32[offset + 1] = inst.x;             // x
      iF32[offset + 2] = inst.y;             // y
      iF32[offset + 3] = 0;                  // _pad
      iF32[offset + 4] = inst.color[0];      // color.r
      iF32[offset + 5] = inst.color[1];      // color.g
      iF32[offset + 6] = inst.color[2];      // color.b
      iF32[offset + 7] = inst.color[3];      // color.a
      const cr = inst.clipRect ?? [-1e9, -1e9, 1e9, 1e9];
      iF32[offset + 8] = cr[0];             // clip_rect.min_x
      iF32[offset + 9] = cr[1];             // clip_rect.min_y
      iF32[offset + 10] = cr[2];            // clip_rect.max_x
      iF32[offset + 11] = cr[3];            // clip_rect.max_y
    }
    this.device.queue.writeBuffer(
      this.instanceBuffer!, 0,
      this.instanceStaging, 0,
      count * INSTANCE_STRIDE_BYTES
    );

    // Single render pass, single submit
    const encoder = this.device.createCommandEncoder();
    const textureView = this.context.getCurrentTexture().createView();

    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: this.msaaTexture!.createView(),
        resolveTarget: textureView,
        clearValue: {
          r: options.backgroundColor[0],
          g: options.backgroundColor[1],
          b: options.backgroundColor[2],
          a: options.backgroundColor[3],
        },
        loadOp: "clear",
        storeOp: "store",
      }],
      depthStencilAttachment: {
        view: this.depthTexture!.createView(),
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "discard",
      },
    });

    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.draw(6, count);
    pass.end();

    this.device.queue.submit([encoder.finish()]);
  }

  clear(): void {
    const encoder = this.device.createCommandEncoder();
    const textureView = this.context.getCurrentTexture().createView();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: this.msaaTexture!.createView(),
        resolveTarget: textureView,
        clearValue: { r: 0.12, g: 0.12, b: 0.12, a: 1 },
        loadOp: "clear",
        storeOp: "store",
      }],
    });
    pass.end();
    this.device.queue.submit([encoder.finish()]);
  }

  destroy(): void {
    this.resizeObserver?.disconnect();
    this.uniformBuffer?.destroy();
    this.instanceBuffer?.destroy();
    this.curveBuffer?.destroy();
    this.glyphDataBuffer?.destroy();
    this.bandBuffer?.destroy();
    this.bandIndicesBuffer?.destroy();
    this.depthTexture?.destroy();
    this.msaaTexture?.destroy();
  }
}
