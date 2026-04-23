/**
 * Textured-quad WebGPU pipeline for raster-fallback nodes.
 *
 * Each instance is a single axis-aligned world-space quad sampling its own
 * texture. Uses the same view-transform layout as SlugRenderer so pan/zoom
 * matches exactly. Instances live in a storage buffer indexed by
 * @builtin(instance_index); textures vary per draw via per-instance bind groups.
 */

export interface RasterInstance {
  /** Visual AABB in world space */
  x: number;
  y: number;
  width: number;
  height: number;
  /** Texture to sample */
  texture: GPUTexture;
  /** World-space clip rect [minX, minY, maxX, maxY], defaults to no clip */
  clipRect?: [number, number, number, number];
}

export interface RasterRendererOptions {
  zoom: number;
  panX: number;
  panY: number;
  contentBounds?: { minX: number; minY: number; maxX: number; maxY: number };
}

const RASTER_SHADER = /* wgsl */ `
struct Uniforms {
  view_transform: mat4x4<f32>,
  canvas_width: f32,
  canvas_height: f32,
  _pad0: f32,
  _pad1: f32,
}

struct InstanceData {
  rect: vec4<f32>,
  clip_rect: vec4<f32>,
}

struct VertexOutput {
  @builtin(position) position: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) world_pos: vec2<f32>,
  @location(2) @interpolate(flat) clip_rect: vec4<f32>,
}

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> instances: array<InstanceData>;
@group(0) @binding(2) var img_tex: texture_2d<f32>;
@group(0) @binding(3) var img_smp: sampler;

@vertex
fn vs_main(
  @builtin(vertex_index) vertex_index: u32,
  @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
  let inst = instances[instance_index];
  let r = inst.rect;
  var local_pos: vec2<f32>;
  var uv: vec2<f32>;
  let q = vertex_index % 6u;
  switch q {
    case 0u: { local_pos = vec2<f32>(r.x, r.y); uv = vec2<f32>(0.0, 0.0); }
    case 1u: { local_pos = vec2<f32>(r.z, r.y); uv = vec2<f32>(1.0, 0.0); }
    case 2u: { local_pos = vec2<f32>(r.x, r.w); uv = vec2<f32>(0.0, 1.0); }
    case 3u: { local_pos = vec2<f32>(r.x, r.w); uv = vec2<f32>(0.0, 1.0); }
    case 4u: { local_pos = vec2<f32>(r.z, r.y); uv = vec2<f32>(1.0, 0.0); }
    case 5u: { local_pos = vec2<f32>(r.z, r.w); uv = vec2<f32>(1.0, 1.0); }
    default: { local_pos = vec2<f32>(0.0, 0.0); uv = vec2<f32>(0.0, 0.0); }
  }

  let transformed = uniforms.view_transform * vec4<f32>(local_pos, 0.0, 1.0);
  let clip_pos = vec4<f32>(
    (transformed.x / uniforms.canvas_width) * 2.0 - 1.0,
    1.0 - (transformed.y / uniforms.canvas_height) * 2.0,
    0.5,
    1.0
  );

  var out: VertexOutput;
  out.position = clip_pos;
  out.uv = uv;
  out.world_pos = local_pos;
  out.clip_rect = inst.clip_rect;
  return out;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
  let wp = input.world_pos;
  let cr = input.clip_rect;
  if wp.x < cr.x || wp.x > cr.z || wp.y < cr.y || wp.y > cr.w {
    discard;
  }
  let c = textureSample(img_tex, img_smp, input.uv);
  // PNGs decode unpremultiplied; convert to premultiplied to match the canvas
  // alphaMode and the slug shader's blend equation.
  return vec4<f32>(c.rgb * c.a, c.a);
}
`;

const INSTANCE_STRIDE_BYTES = 32; // 8 floats per instance
const INSTANCE_STRIDE_F32 = 8;

export class RasterRenderer {
  private device: GPUDevice;
  private canvas: HTMLCanvasElement;
  private pipeline: GPURenderPipeline;
  private uniformBuffer: GPUBuffer;
  private instanceBuffer: GPUBuffer;
  private instanceCapacity = 64;
  private sampler: GPUSampler;
  private bindGroupLayout: GPUBindGroupLayout;
  private uniformStaging = new Float32Array(20);
  private instanceStaging: Float32Array;
  private uploadedInstances: RasterInstance[] = [];

  constructor(device: GPUDevice, canvas: HTMLCanvasElement, canvasFormat: GPUTextureFormat) {
    this.device = device;
    this.canvas = canvas;

    const shader = device.createShaderModule({ code: RASTER_SHADER });

    this.bindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
      ],
    });

    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [this.bindGroupLayout] });

    this.pipeline = device.createRenderPipeline({
      layout: pipelineLayout,
      vertex: { module: shader, entryPoint: "vs_main" },
      fragment: {
        module: shader,
        entryPoint: "fs_main",
        targets: [{
          format: canvasFormat,
          blend: {
            color: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
            alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
          },
        }],
      },
      primitive: { topology: "triangle-list" },
    });

    this.uniformBuffer = device.createBuffer({
      size: 80, // 20 floats
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.instanceBuffer = device.createBuffer({
      size: this.instanceCapacity * INSTANCE_STRIDE_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.instanceStaging = new Float32Array(this.instanceCapacity * INSTANCE_STRIDE_F32);

    this.sampler = device.createSampler({
      magFilter: "linear",
      minFilter: "linear",
      mipmapFilter: "linear",
    });
  }

  private growIfNeeded(count: number): void {
    if (count <= this.instanceCapacity) return;
    let newCap = this.instanceCapacity;
    while (newCap < count) newCap *= 2;
    this.instanceCapacity = newCap;
    this.instanceBuffer.destroy();
    this.instanceBuffer = this.device.createBuffer({
      size: newCap * INSTANCE_STRIDE_BYTES,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.instanceStaging = new Float32Array(newCap * INSTANCE_STRIDE_F32);
  }

  private writeUniforms(options: RasterRendererOptions): void {
    const u = this.uniformStaging;
    u.fill(0);

    let baseZoom = 1, basePanX = 0, basePanY = 0;
    if (options.contentBounds) {
      const cb = options.contentBounds;
      const contentW = cb.maxX - cb.minX;
      const contentH = cb.maxY - cb.minY;
      const padding = 40;
      const availW = this.canvas.width - 2 * padding;
      const availH = this.canvas.height - 2 * padding;
      if (contentW > 0 && contentH > 0) {
        baseZoom = Math.min(availW / contentW, availH / contentH);
        const cx = (cb.minX + cb.maxX) / 2;
        const cy = (cb.minY + cb.maxY) / 2;
        basePanX = (this.canvas.width / 2) / baseZoom - cx;
        basePanY = (this.canvas.height / 2) / baseZoom - cy;
      }
    }

    const totalZoom = baseZoom * options.zoom;
    const totalPanX = basePanX + options.panX;
    const totalPanY = basePanY + options.panY;

    u[0] = totalZoom; u[5] = totalZoom; u[10] = 1; u[15] = 1;
    u[12] = totalPanX * totalZoom;
    u[13] = totalPanY * totalZoom;
    u[16] = this.canvas.width;
    u[17] = this.canvas.height;

    this.device.queue.writeBuffer(this.uniformBuffer, 0, u);
  }

  private writeInstances(instances: RasterInstance[]): void {
    const i = this.instanceStaging;
    for (let n = 0; n < instances.length; n++) {
      const inst = instances[n]!;
      const o = n * INSTANCE_STRIDE_F32;
      i[o + 0] = inst.x;
      i[o + 1] = inst.y;
      i[o + 2] = inst.x + inst.width;
      i[o + 3] = inst.y + inst.height;
      const cr = inst.clipRect ?? [-1e9, -1e9, 1e9, 1e9];
      i[o + 4] = cr[0]; i[o + 5] = cr[1]; i[o + 6] = cr[2]; i[o + 7] = cr[3];
    }
    this.device.queue.writeBuffer(
      this.instanceBuffer, 0, i.buffer, i.byteOffset,
      instances.length * INSTANCE_STRIDE_BYTES
    );
  }

  /**
   * Write per-frame uniforms. Call once per frame before recordDraws.
   */
  prepareFrame(options: RasterRendererOptions): void {
    this.writeUniforms(options);
  }

  /** Upload all raster instances in document order; call once per frame. */
  uploadInstances(instances: RasterInstance[]): void {
    this.uploadedInstances = instances;
    this.growIfNeeded(instances.length);
    if (instances.length > 0) this.writeInstances(instances);
  }

  /** Record draws into an existing pass for instances [first, first+count). */
  recordDraws(pass: GPURenderPassEncoder, firstInstance: number, count: number): void {
    if (count <= 0) return;
    pass.setPipeline(this.pipeline);
    for (let i = 0; i < count; i++) {
      const idx = firstInstance + i;
      const inst = this.uploadedInstances[idx];
      if (!inst) continue;
      const bindGroup = this.device.createBindGroup({
        layout: this.bindGroupLayout,
        entries: [
          { binding: 0, resource: { buffer: this.uniformBuffer } },
          { binding: 1, resource: { buffer: this.instanceBuffer } },
          { binding: 2, resource: inst.texture.createView() },
          { binding: 3, resource: this.sampler },
        ],
      });
      pass.setBindGroup(0, bindGroup);
      pass.draw(6, 1, 0, idx);
    }
  }

  destroy(): void {
    this.uniformBuffer.destroy();
    this.instanceBuffer.destroy();
  }
}

/**
 * Decode a PNG byte array into a GPUTexture ready for sampling.
 */
export async function pngToTexture(device: GPUDevice, png: Uint8Array): Promise<GPUTexture> {
  // Copy into a fresh ArrayBuffer-backed view to satisfy BlobPart's typing
  // (Figma's structured-clone may give a SharedArrayBuffer-typed view).
  const bytes = new Uint8Array(png.byteLength);
  bytes.set(png);
  const blob = new Blob([bytes.buffer], { type: "image/png" });
  const bitmap = await createImageBitmap(blob, { premultiplyAlpha: "none", colorSpaceConversion: "none" });

  const texture = device.createTexture({
    size: [bitmap.width, bitmap.height, 1],
    format: "rgba8unorm",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });

  device.queue.copyExternalImageToTexture(
    { source: bitmap },
    { texture },
    [bitmap.width, bitmap.height, 1]
  );

  bitmap.close();
  return texture;
}
