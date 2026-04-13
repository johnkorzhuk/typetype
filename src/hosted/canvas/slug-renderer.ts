/**
 * Standalone Slug renderer for arbitrary vector shapes.
 *
 * Takes processed GPU shape data and renders it using the Slug fragment shader.
 * Simpler than use-gpu-font-renderer (no font concepts, no variable fonts).
 */

import { SLUG_SHADER_CODE } from "./slug-shader";
import type { GPUShapeData } from "./path-to-quadratic";

export interface SlugRendererOptions {
  zoom: number;
  panX: number;
  panY: number;
  color: [number, number, number, number];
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
}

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

  constructor(device: GPUDevice, canvas: HTMLCanvasElement) {
    this.device = device;
    this.canvas = canvas;
    this.canvasFormat = navigator.gpu.getPreferredCanvasFormat();

    this.context = canvas.getContext("webgpu")!;
    this.context.configure({
      device,
      format: this.canvasFormat,
      alphaMode: "premultiplied",
    });

    this.createPipeline();
    this.createStaticBuffers();
    this.createDepthAndMSAA();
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
        targets: [{ format: this.canvasFormat }],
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
      size: 160, // 40 floats * 4 bytes = 160 (shader expects at least 144)
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.instanceBuffer = this.device.createBuffer({
      size: this.maxInstances * 16,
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

    // Auto layout only includes bindings 0-3 (shader compiler optimizes out
    // band bindings 4 & 5 since vs_main/fs_main iterate all curves directly)
    this.bindGroup = this.device.createBindGroup({
      layout: this.pipeline!.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer! } },
        { binding: 1, resource: { buffer: this.instanceBuffer! } },
        { binding: 2, resource: { buffer: this.glyphDataBuffer } },
        { binding: 3, resource: { buffer: this.curveBuffer } },
      ],
    });
  }

  /**
   * Render shapes to the canvas.
   * When clear=false, the render pass loads existing content (for multi-pass per-color rendering).
   */
  render(instances: ShapeInstance[], options: SlugRendererOptions, clear: boolean = true): void {
    if (!this.pipeline || !this.bindGroup || !this.shapeData) return;

    // Handle canvas resize
    const dpr = window.devicePixelRatio || 1;
    const displayW = Math.floor(this.canvas.clientWidth * dpr);
    const displayH = Math.floor(this.canvas.clientHeight * dpr);
    if (this.canvas.width !== displayW || this.canvas.height !== displayH) {
      this.canvas.width = displayW;
      this.canvas.height = displayH;
      this.createDepthAndMSAA();
    }

    // Update uniforms
    const uniformData = new Float32Array(40);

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

    // Combine: user zoom multiplies base zoom, user pan adds to base pan
    const totalZoom = baseZoom * options.zoom;
    const totalPanX = basePanX + options.panX;
    const totalPanY = basePanY + options.panY;

    // View transform matrix
    uniformData[0] = totalZoom; uniformData[5] = totalZoom; uniformData[10] = 1; uniformData[15] = 1;
    uniformData[12] = totalPanX * totalZoom;
    uniformData[13] = totalPanY * totalZoom;
    // Canvas dimensions
    uniformData[16] = this.canvas.width;
    uniformData[17] = this.canvas.height;
    // Font size / units per em — for shapes we use 1:1 (coords are already in pixels)
    uniformData[18] = 1.0;  // fontSize
    uniformData[19] = 1.0;  // unitsPerEm
    // Color
    uniformData[20] = options.color[0]; uniformData[21] = options.color[1];
    uniformData[22] = options.color[2]; uniformData[23] = options.color[3];
    // Background
    uniformData[24] = options.backgroundColor[0]; uniformData[25] = options.backgroundColor[1];
    uniformData[26] = options.backgroundColor[2]; uniformData[27] = options.backgroundColor[3];
    // Scale: node_scale_x, node_scale_y
    // For Figma data (Y-down), use nodeScaleY=-1 to flip the already-negated bbox Y back
    uniformData[28] = 1;
    uniformData[29] = options.nodeScaleY ?? 1;
    // Center for the flip transform — must be in world space (after view transform)
    // The flip formula: y' = center + (y - center) * scaleY = y * scaleY + center * (1 - scaleY)
    // For scaleY=-1: y' = -y + 2*center → flips around center
    uniformData[30] = 0; // node_center_x
    uniformData[31] = options.nodeCenterY ?? 0;
    // Rotation, perspective — defaults
    uniformData[35] = 5000;

    this.device.queue.writeBuffer(this.uniformBuffer!, 0, uniformData);

    // Update instances
    const count = Math.min(instances.length, this.maxInstances);
    const instanceBuf = new ArrayBuffer(count * 16);
    const instanceU32 = new Uint32Array(instanceBuf);
    const instanceF32 = new Float32Array(instanceBuf);

    for (let i = 0; i < count; i++) {
      const inst = instances[i]!;
      instanceU32[i * 4] = inst.shapeIndex;
      instanceF32[i * 4 + 1] = inst.x;
      instanceF32[i * 4 + 2] = inst.y;
      instanceF32[i * 4 + 3] = 0;
    }
    this.device.queue.writeBuffer(this.instanceBuffer!, 0, new Float32Array(instanceBuf));

    // Encode render pass
    const encoder = this.device.createCommandEncoder();
    const textureView = this.context.getCurrentTexture().createView();

    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: this.msaaTexture!.createView(),
        resolveTarget: textureView,
        ...(clear ? {
          clearValue: {
            r: options.backgroundColor[0],
            g: options.backgroundColor[1],
            b: options.backgroundColor[2],
            a: options.backgroundColor[3],
          },
          loadOp: "clear" as const,
        } : {
          loadOp: "load" as const,
        }),
        storeOp: "store",
      }],
      depthStencilAttachment: {
        view: this.depthTexture!.createView(),
        depthClearValue: 1.0,
        depthLoadOp: clear ? "clear" as const : "load" as const,
        depthStoreOp: "discard",
      },
    });

    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.bindGroup);
    pass.draw(6, count);
    pass.end();

    this.device.queue.submit([encoder.finish()]);
  }

  destroy(): void {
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
