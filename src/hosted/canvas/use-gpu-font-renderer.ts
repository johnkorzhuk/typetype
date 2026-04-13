/**
 * GPU Font Renderer Hook using WebGPU
 *
 * Manages WebGPU resources for font rendering:
 * - GPU buffers for curves, bands, glyphs
 * - Render pipeline with Slug shader
 * - Uniform buffer for transforms
 *
 * Variable Font Support:
 * - Uses band-free shader for variable fonts (bands are invalid after curve changes)
 * - Efficiently updates only curve/glyph buffers when axis values change
 * - Avoids full pipeline recreation for axis updates
 */

import { useRef, useEffect, useState } from "react";
import { parseGpufont, type ParsedGpufont, type ParsedGlyph, type VariationData } from "./gpufont-parser";
import { SLUG_SHADER_CODE, GRID_SHADER_CODE, VARIABLE_FONT_SHADER_CODE, VARIATION_COMPUTE_SHADER_CODE } from "./slug-shader";
import { BAND_GENERATE_SHADER_CODE, MAX_BANDS, MAX_CURVES_PER_GLYPH } from "./band-compute-shader";
/** A glyph positioned for rendering on the GPU canvas */
export interface PositionedGlyph {
  glyphId: number;
  x: number;
  y: number;
  fontSize: number;
  color?: [number, number, number, number];
}
import { getGPUDevice } from "@/hosted/wasm/loader";

interface AxisDef {
  tag: string;
  min_value: number;
  default_value: number;
  max_value: number;
}

// Fast curve extraction result from WASM
interface FastCurveResult {
  curves: Float32Array;
  curve_counts: Uint32Array;
  bboxes: Float32Array;  // [minX, minY, maxX, maxY] per glyph
  total_curves: number;
}

export interface GPURendererState {
  isInitialized: boolean;
  error: string | null;
  isWebGPUSupported: boolean;
  isVariableFont: boolean;
  bufferUpdateTimeMs: number;
}

export interface RenderOptions {
  zoom: number;
  panX: number;
  panY: number;
  fontSize: number;
  color: [number, number, number, number];
  backgroundColor: [number, number, number, number];
  // Node flip scale (-1 = flipped, 1 = normal)
  nodeScaleX?: number;
  nodeScaleY?: number;
  // Node center for transformations (world coordinates)
  nodeCenterX?: number;
  nodeCenterY?: number;
  // Node rotation in radians (clockwise) - Z axis
  nodeRotation?: number;
  // 3D rotation (pitch and yaw for perspective effect)
  nodeRotationX?: number;  // X axis rotation (pitch) in radians
  nodeRotationY?: number;  // Y axis rotation (yaw) in radians
  // Perspective distance for foreshortening (larger = weaker effect, default: 1000)
  perspectiveDistance?: number;
}

interface GPUResources {
  device: GPUDevice;
  context: GPUCanvasContext;
  pipeline: GPURenderPipeline;
  uniformBuffer: GPUBuffer;
  glyphInstanceBuffer: GPUBuffer;
  glyphDataBuffer: GPUBuffer;
  curveBuffer: GPUBuffer;
  bandBuffer: GPUBuffer;
  bandIndicesBuffer: GPUBuffer;
  bindGroup: GPUBindGroup;
  maxInstances: number;
  // Grid resources
  gridPipeline: GPURenderPipeline;
  gridUniformBuffer: GPUBuffer;
  gridBindGroup: GPUBindGroup;
  // Variable font resources (optional, used for simplified pipeline)
  variablePipeline?: GPURenderPipeline;
  variableBindGroup?: GPUBindGroup;
  isVariableFont: boolean;
  // GPU compute interpolation resources (for V4 variable fonts)
  computePipeline?: GPUComputePipeline;
  computeBindGroup?: GPUBindGroup;
  variationUniformBuffer?: GPUBuffer;
  baseCurveBuffer?: GPUBuffer;
  regionPeaksBuffer?: GPUBuffer;
  glyphInfoBuffer?: GPUBuffer;
  deltasBuffer?: GPUBuffer;
  interpolatedCurveBuffer?: GPUBuffer;
  variationData?: VariationData;
  hasGpuVariation: boolean;
  // Full pipeline bind group that uses interpolated curves (for variable fonts with bands)
  fullPipelineWithInterpolatedCurves?: GPUBindGroup;
  // Band generation compute resources (for variable fonts with dynamic bands)
  bandComputePipeline?: GPUComputePipeline;
  bandComputeBindGroup?: GPUBindGroup;
  bandComputeParamsBuffer?: GPUBuffer;
  bandComputeGlyphInputBuffer?: GPUBuffer;
  bandComputeGlyphOutputBuffer?: GPUBuffer;
  bandComputeHeadersBuffer?: GPUBuffer;
  bandComputeIndicesBuffer?: GPUBuffer;
  hasBandCompute: boolean;
  bandsValid: boolean;  // Whether bands are up-to-date after curve changes
  // Depth buffer for correct overlap under perspective
  depthTexture: GPUTexture;
  // MSAA render target for antialiasing small text under perspective
  msaaTexture: GPUTexture;
  canvasFormat: GPUTextureFormat;
}

const MAX_GLYPH_INSTANCES = 4096;

export function useGPUFontRenderer(
  canvasRef: React.RefObject<HTMLCanvasElement | null>,
  gpuFontData: Uint8Array | null,
  isVariableFont: boolean = false,
  axisValues?: Record<string, number>,
  axes?: AxisDef[],
  extractCurvesFast?: (variations: Record<string, number>) => FastCurveResult | null,
) {
  const [state, setState] = useState<GPURendererState>({
    isInitialized: false,
    error: null,
    isWebGPUSupported: typeof navigator !== "undefined" && "gpu" in navigator,
    isVariableFont: false,
    bufferUpdateTimeMs: 0,
  });

  const resourcesRef = useRef<GPUResources | null>(null);
  const parsedFontRef = useRef<ParsedGpufont | null>(null);
  const animationFrameRef = useRef<number | null>(null);
  // Track the font family to detect if it's a new font vs axis value change
  const fontFamilyRef = useRef<string | null>(null);
  const isInitializedRef = useRef(false);
  // Track last axis values to detect changes
  const lastAxisValuesRef = useRef<Record<string, number> | null>(null);

  // Normalize axis value to -1.0 to 1.0 range
  function normalizeAxisValue(value: number, axis: AxisDef): number {
    if (value < axis.default_value) {
      if (axis.default_value === axis.min_value) return 0;
      return (value - axis.default_value) / (axis.default_value - axis.min_value);
    } else if (value > axis.default_value) {
      if (axis.default_value === axis.max_value) return 0;
      return (value - axis.default_value) / (axis.max_value - axis.default_value);
    }
    return 0;
  }

  // Run GPU compute shader to interpolate curves
  function runVariationCompute(axisVals: Record<string, number>, axisDefs: AxisDef[]): void {
    const resources = resourcesRef.current;
    if (!resources || !resources.hasGpuVariation) {
      console.log('[GPU Variation] Skipping compute - hasGpuVariation:', resources?.hasGpuVariation);
      return;
    }
    console.log('[GPU Variation] Running compute shader for axis values:', axisVals);

    const {
      device,
      computePipeline,
      computeBindGroup,
      variationUniformBuffer,
      variationData,
    } = resources;

    if (!computePipeline || !computeBindGroup || !variationUniformBuffer || !variationData) return;

    // Normalize axis values
    const normalizedCoords = new Float32Array(8);
    for (let i = 0; i < axisDefs.length && i < 8; i++) {
      const axis = axisDefs[i];
      if (axis) {
        const value = axisVals[axis.tag] ?? axis.default_value;
        normalizedCoords[i] = normalizeAxisValue(value, axis);
      }
    }

    // Update variation uniforms
    // Layout: axis_count(u32), region_count(u32), glyph_count(u32), total_curves(u32), axis_coords[8](f32)
    const uniformData = new ArrayBuffer(48); // 4 u32s + 8 f32s = 48 bytes
    const uniformU32 = new Uint32Array(uniformData);
    const uniformF32 = new Float32Array(uniformData);

    uniformU32[0] = variationData.axes.length;
    uniformU32[1] = variationData.regions.length;
    uniformU32[2] = variationData.glyphDeltas.length;

    const parsedFont = parsedFontRef.current;
    uniformU32[3] = parsedFont?.curves.length ?? 0;

    // Axis coords start at offset 16 (byte 16 / 4 = float index 4)
    for (let i = 0; i < 8; i++) {
      uniformF32[4 + i] = normalizedCoords[i] ?? 0;
    }

    device.queue.writeBuffer(variationUniformBuffer, 0, new Uint8Array(uniformData));

    // Run compute shader
    const commandEncoder = device.createCommandEncoder();
    const computePass = commandEncoder.beginComputePass();
    computePass.setPipeline(computePipeline);
    computePass.setBindGroup(0, computeBindGroup);

    const totalCurves = parsedFont?.curves.length ?? 0;
    const workgroupCount = Math.ceil(totalCurves / 64);
    computePass.dispatchWorkgroups(workgroupCount);
    computePass.end();

    device.queue.submit([commandEncoder.finish()]);
  }

  // Run GPU compute shader to regenerate bands after curve changes
  function runBandGeneration(curveCounts: Uint32Array, bboxes: Float32Array): void {
    const resources = resourcesRef.current;
    const parsedFont = parsedFontRef.current;
    if (!resources || !parsedFont || !resources.hasBandCompute) {
      return;
    }

    const {
      device,
      bandComputePipeline,
      bandComputeBindGroup,
      bandComputeParamsBuffer,
      bandComputeGlyphInputBuffer,
    } = resources;

    if (!bandComputePipeline || !bandComputeBindGroup || !bandComputeParamsBuffer || !bandComputeGlyphInputBuffer) {
      return;
    }

    const startTime = performance.now();
    const glyphCount = parsedFont.glyphs.length;
    const maxIndicesPerGlyph = MAX_CURVES_PER_GLYPH * 2;

    // Calculate total curves
    let totalCurves = 0;
    for (let i = 0; i < curveCounts.length; i++) {
      totalCurves += curveCounts[i] ?? 0;
    }

    // Update params buffer
    const paramsData = new Uint32Array([
      glyphCount,
      MAX_BANDS,
      totalCurves,
      maxIndicesPerGlyph,
    ]);
    device.queue.writeBuffer(bandComputeParamsBuffer, 0, paramsData);

    // CRITICAL: curveCounts and bboxes are indexed by glyph_id, not array index!
    // Pre-compute curve offsets per glyph_id (same as in the axis change effect)
    const numGlyphIds = curveCounts.length;
    const curveOffsetsByGlyphId = new Uint32Array(numGlyphIds);
    let runningOffset = 0;
    for (let gid = 0; gid < numGlyphIds; gid++) {
      curveOffsetsByGlyphId[gid] = runningOffset;
      runningOffset += curveCounts[gid] ?? 0;
    }

    // Update glyph input buffer (curve_offset, curve_count, pad, pad, bbox)
    const glyphInputData = new ArrayBuffer(glyphCount * 32);
    const glyphInputU32 = new Uint32Array(glyphInputData);
    const glyphInputF32 = new Float32Array(glyphInputData);

    for (let i = 0; i < glyphCount; i++) {
      const glyph = parsedFont.glyphs[i];
      if (!glyph) continue;

      // Use glyph.glyphId to look up curve data, not array index i!
      const glyphId = glyph.glyphId;
      const offset = i * 8;
      const curveCount = curveCounts[glyphId] ?? 0;
      const curveOffset = curveOffsetsByGlyphId[glyphId] ?? 0;

      glyphInputU32[offset + 0] = curveOffset;
      glyphInputU32[offset + 1] = curveCount;
      glyphInputU32[offset + 2] = 0; // pad
      glyphInputU32[offset + 3] = 0; // pad

      // Bbox from extracted data using glyphId, not i!
      const bboxIdx = glyphId * 4;
      glyphInputF32[offset + 4] = bboxes[bboxIdx + 0] ?? 0;
      glyphInputF32[offset + 5] = bboxes[bboxIdx + 1] ?? 0;
      glyphInputF32[offset + 6] = bboxes[bboxIdx + 2] ?? 0;
      glyphInputF32[offset + 7] = bboxes[bboxIdx + 3] ?? 0;
    }
    device.queue.writeBuffer(bandComputeGlyphInputBuffer, 0, new Uint8Array(glyphInputData));

    // Run compute shader (one workgroup per glyph)
    const commandEncoder = device.createCommandEncoder();
    const computePass = commandEncoder.beginComputePass();
    computePass.setPipeline(bandComputePipeline);
    computePass.setBindGroup(0, bandComputeBindGroup);
    computePass.dispatchWorkgroups(glyphCount);
    computePass.end();

    // Copy computed bands to render buffers
    // Note: The compute shader uses per-glyph fixed allocation while render uses packed format
    // For now we copy the headers; a full implementation would pack the data
    const {
      bandBuffer,
      bandIndicesBuffer,
      bandComputeHeadersBuffer,
      bandComputeIndicesBuffer,
    } = resources;

    if (bandComputeHeadersBuffer && bandComputeIndicesBuffer && bandBuffer && bandIndicesBuffer) {
      // Copy band headers (each glyph gets MAX_BANDS worth of headers)
      const bandHeadersSize = glyphCount * MAX_BANDS * 16;
      commandEncoder.copyBufferToBuffer(
        bandComputeHeadersBuffer, 0,
        bandBuffer, 0,
        Math.min(bandHeadersSize, bandBuffer.size)
      );

      // Copy band indices
      const bandIndicesSize = glyphCount * maxIndicesPerGlyph * 4;
      commandEncoder.copyBufferToBuffer(
        bandComputeIndicesBuffer, 0,
        bandIndicesBuffer, 0,
        Math.min(bandIndicesSize, bandIndicesBuffer.size)
      );
    }

    device.queue.submit([commandEncoder.finish()]);

    // Mark bands as valid
    resources.bandsValid = true;

    const endTime = performance.now();
    console.log(`[Band Compute] Regenerated bands for ${glyphCount} glyphs in ${(endTime - startTime).toFixed(2)}ms`);
  }

  // Helper function to update buffers efficiently for variable fonts
  async function updateBuffersForVariableFont(newGpuFontData: Uint8Array): Promise<void> {
    const resources = resourcesRef.current;
    if (!resources) return;

    const startTime = performance.now();

    try {
      const parsedFont = await parseGpufont(newGpuFontData);
      parsedFontRef.current = parsedFont;

      const { device, glyphDataBuffer, curveBuffer } = resources;

      // Update glyph data buffer
      const glyphDataArrayBuffer = new ArrayBuffer(parsedFont.glyphs.length * 48);
      const glyphDataU32 = new Uint32Array(glyphDataArrayBuffer);
      const glyphDataF32 = new Float32Array(glyphDataArrayBuffer);
      parsedFont.glyphs.forEach((glyph, i) => {
        const offset = i * 12;
        glyphDataU32[offset + 0] = glyph.curveOffset;
        glyphDataU32[offset + 1] = glyph.curveCount;
        glyphDataU32[offset + 2] = glyph.hBandOffset;
        glyphDataU32[offset + 3] = glyph.vBandOffset;
        glyphDataU32[offset + 4] = glyph.hBandCount;
        glyphDataU32[offset + 5] = glyph.vBandCount;
        glyphDataF32[offset + 6] = glyph.bbox.minX;
        glyphDataF32[offset + 7] = glyph.bbox.minY;
        glyphDataF32[offset + 8] = glyph.bbox.maxX;
        glyphDataF32[offset + 9] = glyph.bbox.maxY;
        glyphDataF32[offset + 10] = glyph.advanceWidth;
        glyphDataF32[offset + 11] = glyph.leftSideBearing;
      });
      device.queue.writeBuffer(glyphDataBuffer, 0, new Float32Array(glyphDataArrayBuffer));

      // Update curve data buffer
      const curveDataArray = new Float32Array(parsedFont.curves.length * 6);
      parsedFont.curves.forEach((curve, i) => {
        const offset = i * 6;
        curveDataArray[offset + 0] = curve.p1.x;
        curveDataArray[offset + 1] = curve.p1.y;
        curveDataArray[offset + 2] = curve.p2.x;
        curveDataArray[offset + 3] = curve.p2.y;
        curveDataArray[offset + 4] = curve.p3.x;
        curveDataArray[offset + 5] = curve.p3.y;
      });
      device.queue.writeBuffer(curveBuffer, 0, curveDataArray);

      const endTime = performance.now();
      setState(prev => ({
        ...prev,
        bufferUpdateTimeMs: endTime - startTime,
      }));
    } catch (err) {
      console.error("Failed to update buffers for variable font:", err);
    }
  }

  // Initialize WebGPU when canvas is available
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !gpuFontData) return;

    let cancelled = false;

    async function initialize() {
      try {
        // Check WebGPU support
        if (!navigator.gpu) {
          throw new Error("WebGPU is not supported in this browser");
        }

        // Parse the .gpufont data AND get pre-initialized GPU device in parallel
        const [parsedFont, device] = await Promise.all([
          parseGpufont(gpuFontData!),
          getGPUDevice(),
        ]);
        if (cancelled) return;

        if (!device) {
          throw new Error("Failed to get WebGPU device");
        }

        // Check if this is an axis value update for the same font
        // We use glyph count as a proxy for font identity (family name not in gpufont format)
        const fontSignature = `${parsedFont.header.glyphCount}-${parsedFont.header.unitsPerEm}`;
        const isSameFont = fontFamilyRef.current === fontSignature;

        // If same font and already initialized, just update buffers
        if (isSameFont && isInitializedRef.current && resourcesRef.current) {
          await updateBuffersForVariableFont(gpuFontData!);
          return;
        }

        // Store font signature for future comparisons
        fontFamilyRef.current = fontSignature;
        parsedFontRef.current = parsedFont;

        // Configure canvas context (canvas is guaranteed non-null by the outer check)
        const context = canvas!.getContext("webgpu");
        if (!context) {
          throw new Error("Failed to get WebGPU context");
        }

        const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
        context.configure({
          device,
          format: canvasFormat,
          alphaMode: "premultiplied",
        });

        // Create depth texture for correct glyph overlap under perspective
        let depthTexture = device.createTexture({
          size: [canvas!.width || 1, canvas!.height || 1],
          format: "depth24plus",
          sampleCount: 4,
          usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });

        // Create MSAA render target (4× multisampling for antialiasing small text)
        let msaaTexture = device.createTexture({
          size: [canvas!.width || 1, canvas!.height || 1],
          format: canvasFormat,
          sampleCount: 4,
          usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });

        // Create shader module
        const shaderModule = device.createShaderModule({
          code: SLUG_SHADER_CODE,
        });

        // Create buffers
        const uniformBuffer = device.createBuffer({
          size: 160, // mat4x4 + 8 floats + vec4 color + vec4 bg_color + 4 floats (scale/center) + 4 floats (rotation + padding)
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        const glyphInstanceBuffer = device.createBuffer({
          size: MAX_GLYPH_INSTANCES * 16, // 4 floats per instance
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });

        // Create glyph data buffer
        const glyphDataSize = parsedFont.glyphs.length * 48; // 12 floats per glyph
        const glyphDataBuffer = device.createBuffer({
          size: Math.max(glyphDataSize, 64),
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });

        // Upload glyph data - first 6 fields are u32, remaining 6 are f32
        const glyphDataBuffer2 = new ArrayBuffer(parsedFont.glyphs.length * 48);
        const glyphDataU32 = new Uint32Array(glyphDataBuffer2);
        const glyphDataF32 = new Float32Array(glyphDataBuffer2);

        // DEBUG: Check if glyph IDs match array indices
        console.log('[DEBUG INIT] Checking glyph ID vs array index mapping:');
        let mismatchCount = 0;
        for (let i = 0; i < Math.min(10, parsedFont.glyphs.length); i++) {
          const glyph = parsedFont.glyphs[i];
          if (glyph) {
            console.log(`  [${i}] glyphId=${glyph.glyphId}, curveOffset=${glyph.curveOffset}, curveCount=${glyph.curveCount}`);
            if (glyph.glyphId !== i) mismatchCount++;
          }
        }
        if (mismatchCount === 0) {
          console.log('[DEBUG INIT] All checked glyphs have glyphId === arrayIndex (no mismatch)');
        } else {
          console.log(`[DEBUG INIT] Found ${mismatchCount} mismatches in first 10 glyphs`);
        }

        parsedFont.glyphs.forEach((glyph, i) => {
          const offset = i * 12;
          // u32 fields
          glyphDataU32[offset + 0] = glyph.curveOffset;
          glyphDataU32[offset + 1] = glyph.curveCount;
          glyphDataU32[offset + 2] = glyph.hBandOffset;
          glyphDataU32[offset + 3] = glyph.vBandOffset;
          glyphDataU32[offset + 4] = glyph.hBandCount;
          glyphDataU32[offset + 5] = glyph.vBandCount;
          // f32 fields
          glyphDataF32[offset + 6] = glyph.bbox.minX;
          glyphDataF32[offset + 7] = glyph.bbox.minY;
          glyphDataF32[offset + 8] = glyph.bbox.maxX;
          glyphDataF32[offset + 9] = glyph.bbox.maxY;
          glyphDataF32[offset + 10] = glyph.advanceWidth;
          glyphDataF32[offset + 11] = glyph.leftSideBearing;
        });
        device.queue.writeBuffer(glyphDataBuffer, 0, new Float32Array(glyphDataBuffer2));

        // Create curve buffer
        const curveDataSize = parsedFont.curves.length * 24; // 6 floats per curve
        const curveBuffer = device.createBuffer({
          size: Math.max(curveDataSize, 64),
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });

        // Upload curve data
        const curveDataArray = new Float32Array(parsedFont.curves.length * 6);
        parsedFont.curves.forEach((curve, i) => {
          const offset = i * 6;
          curveDataArray[offset + 0] = curve.p1.x;
          curveDataArray[offset + 1] = curve.p1.y;
          curveDataArray[offset + 2] = curve.p2.x;
          curveDataArray[offset + 3] = curve.p2.y;
          curveDataArray[offset + 4] = curve.p3.x;
          curveDataArray[offset + 5] = curve.p3.y;
        });
        device.queue.writeBuffer(curveBuffer, 0, curveDataArray);

        // Create band buffer
        const bandDataSize = parsedFont.bands.length * 16; // 4 values per band
        const bandBuffer = device.createBuffer({
          size: Math.max(bandDataSize, 64),
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });

        // Upload band data - mixed u32/f32: curve_count(u32), split_location(f32), data_offset(u32), pad(u32)
        const bandDataBuffer = new ArrayBuffer(parsedFont.bands.length * 16);
        const bandDataU32 = new Uint32Array(bandDataBuffer);
        const bandDataF32 = new Float32Array(bandDataBuffer);
        parsedFont.bands.forEach((band, i) => {
          const offset = i * 4;
          bandDataU32[offset + 0] = band.curveCount;
          bandDataF32[offset + 1] = band.splitLocation;
          bandDataU32[offset + 2] = band.dataOffset;
          bandDataU32[offset + 3] = 0; // padding
        });
        device.queue.writeBuffer(bandBuffer, 0, new Float32Array(bandDataBuffer));

        // Create band indices buffer - shader expects u32, but parser provides u16
        // Convert Uint16Array to Uint32Array
        const bandIndicesU32 = new Uint32Array(parsedFont.bandIndices.length);
        for (let i = 0; i < parsedFont.bandIndices.length; i++) {
          bandIndicesU32[i] = parsedFont.bandIndices[i] ?? 0;
        }
        const bandIndicesBuffer = device.createBuffer({
          size: Math.max(bandIndicesU32.byteLength, 64),
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        device.queue.writeBuffer(bandIndicesBuffer, 0, bandIndicesU32);

        // Create bind group layout
        const bindGroupLayout = device.createBindGroupLayout({
          entries: [
            {
              binding: 0,
              visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
              buffer: { type: "uniform" },
            },
            {
              binding: 1,
              visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
              buffer: { type: "read-only-storage" },
            },
            {
              binding: 2,
              visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
              buffer: { type: "read-only-storage" },
            },
            {
              binding: 3,
              visibility: GPUShaderStage.FRAGMENT,
              buffer: { type: "read-only-storage" },
            },
            {
              binding: 4,
              visibility: GPUShaderStage.FRAGMENT,
              buffer: { type: "read-only-storage" },
            },
            {
              binding: 5,
              visibility: GPUShaderStage.FRAGMENT,
              buffer: { type: "read-only-storage" },
            },
          ],
        });

        // Create bind group
        const bindGroup = device.createBindGroup({
          layout: bindGroupLayout,
          entries: [
            { binding: 0, resource: { buffer: uniformBuffer } },
            { binding: 1, resource: { buffer: glyphInstanceBuffer } },
            { binding: 2, resource: { buffer: glyphDataBuffer } },
            { binding: 3, resource: { buffer: curveBuffer } },
            { binding: 4, resource: { buffer: bandBuffer } },
            { binding: 5, resource: { buffer: bandIndicesBuffer } },
          ],
        });

        // Create pipeline layout
        const pipelineLayout = device.createPipelineLayout({
          bindGroupLayouts: [bindGroupLayout],
        });

        // Create render pipeline
        const pipeline = device.createRenderPipeline({
          layout: pipelineLayout,
          vertex: {
            module: shaderModule,
            entryPoint: "vs_main",
          },
          fragment: {
            module: shaderModule,
            entryPoint: "fs_main",
            targets: [
              {
                format: canvasFormat,
                blend: {
                  color: {
                    srcFactor: "src-alpha",
                    dstFactor: "one-minus-src-alpha",
                  },
                  alpha: {
                    srcFactor: "one",
                    dstFactor: "one-minus-src-alpha",
                  },
                },
              },
            ],
          },
          primitive: {
            topology: "triangle-list",
          },
          depthStencil: {
            format: "depth24plus",
            depthWriteEnabled: true,
            depthCompare: "less",
          },
          multisample: {
            count: 4,
          },
        });

        // Create grid shader and pipeline
        const gridShaderModule = device.createShaderModule({
          code: GRID_SHADER_CODE,
        });

        // Grid uniform buffer with proper WGSL alignment (vec4 needs 16-byte alignment)
        // Layout: 5 f32s + 3 padding + 2 vec4s + 1 f32 = 68 bytes, round to 80 for alignment
        const gridUniformBuffer = device.createBuffer({
          size: 80, // 20 floats * 4 bytes
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });

        const gridBindGroupLayout = device.createBindGroupLayout({
          entries: [
            {
              binding: 0,
              visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
              buffer: { type: "uniform" },
            },
          ],
        });

        const gridBindGroup = device.createBindGroup({
          layout: gridBindGroupLayout,
          entries: [
            { binding: 0, resource: { buffer: gridUniformBuffer } },
          ],
        });

        const gridPipelineLayout = device.createPipelineLayout({
          bindGroupLayouts: [gridBindGroupLayout],
        });

        const gridPipeline = device.createRenderPipeline({
          layout: gridPipelineLayout,
          vertex: {
            module: gridShaderModule,
            entryPoint: "vs_main",
          },
          fragment: {
            module: gridShaderModule,
            entryPoint: "fs_main",
            targets: [
              {
                format: canvasFormat,
                blend: {
                  color: {
                    srcFactor: "src-alpha",
                    dstFactor: "one-minus-src-alpha",
                  },
                  alpha: {
                    srcFactor: "one",
                    dstFactor: "one-minus-src-alpha",
                  },
                },
              },
            ],
          },
          primitive: {
            topology: "triangle-list",
          },
          multisample: {
            count: 4,
          },
        });

        // Create variable font pipeline (simplified, no bands)
        let variablePipeline: GPURenderPipeline | undefined;
        let variableBindGroup: GPUBindGroup | undefined;
        let variableBindGroupLayout: GPUBindGroupLayout | undefined;

        if (isVariableFont) {
          const variableShaderModule = device.createShaderModule({
            code: VARIABLE_FONT_SHADER_CODE,
          });

          variableBindGroupLayout = device.createBindGroupLayout({
            entries: [
              { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
              { binding: 1, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
              { binding: 2, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
              { binding: 3, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
            ],
          });

          variableBindGroup = device.createBindGroup({
            layout: variableBindGroupLayout,
            entries: [
              { binding: 0, resource: { buffer: uniformBuffer } },
              { binding: 1, resource: { buffer: glyphInstanceBuffer } },
              { binding: 2, resource: { buffer: glyphDataBuffer } },
              { binding: 3, resource: { buffer: curveBuffer } },
            ],
          });

          const variablePipelineLayout = device.createPipelineLayout({
            bindGroupLayouts: [variableBindGroupLayout],
          });

          variablePipeline = device.createRenderPipeline({
            layout: variablePipelineLayout,
            vertex: { module: variableShaderModule, entryPoint: "vs_main" },
            fragment: {
              module: variableShaderModule,
              entryPoint: "fs_main",
              targets: [{
                format: canvasFormat,
                blend: {
                  color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha" },
                  alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha" },
                },
              }],
            },
            primitive: { topology: "triangle-list" },
            depthStencil: {
              format: "depth24plus",
              depthWriteEnabled: true,
              depthCompare: "less",
            },
            multisample: {
              count: 4,
            },
          });
        }

        // Create GPU compute pipeline for variation interpolation (V4 fonts with variation data)
        let computePipeline: GPUComputePipeline | undefined;
        let computeBindGroup: GPUBindGroup | undefined;
        let variationUniformBuffer: GPUBuffer | undefined;
        let baseCurveBuffer: GPUBuffer | undefined;
        let regionPeaksBuffer: GPUBuffer | undefined;
        let glyphInfoBuffer: GPUBuffer | undefined;
        let deltasBuffer: GPUBuffer | undefined;
        let interpolatedCurveBuffer: GPUBuffer | undefined;
        let variationBindGroupForRender: GPUBindGroup | undefined;
        let fullPipelineWithInterpolatedCurves: GPUBindGroup | undefined;  // For variable fonts with bands
        const hasGpuVariation = isVariableFont && parsedFont.variation !== null;

        console.log('[GPU Variation] Checking for V4 variation data:', {
          isVariableFont,
          hasVariation: parsedFont.variation !== null,
          hasGpuVariation,
          axisCount: parsedFont.variation?.axes.length ?? 0,
          regionCount: parsedFont.variation?.regions.length ?? 0,
        });

        if (hasGpuVariation && parsedFont.variation) {
          const variation = parsedFont.variation;

          // Create compute shader
          const computeShaderModule = device.createShaderModule({
            code: VARIATION_COMPUTE_SHADER_CODE,
          });

          // Create variation uniform buffer (48 bytes: 4 u32s + 8 f32s)
          variationUniformBuffer = device.createBuffer({
            size: 48,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
          });

          // Create base curve buffer (copy of curves for compute input)
          baseCurveBuffer = device.createBuffer({
            size: Math.max(curveDataSize, 64),
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          });
          device.queue.writeBuffer(baseCurveBuffer, 0, curveDataArray);

          // Create region peaks buffer
          const axisCount = variation.axes.length;
          const regionCount = variation.regions.length;
          const regionPeaksData = new Float32Array(regionCount * axisCount);
          for (let r = 0; r < regionCount; r++) {
            const region = variation.regions[r];
            if (region) {
              for (let a = 0; a < axisCount; a++) {
                regionPeaksData[r * axisCount + a] = region.peakCoords[a] ?? 0;
              }
            }
          }
          regionPeaksBuffer = device.createBuffer({
            size: Math.max(regionPeaksData.byteLength, 64),
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          });
          device.queue.writeBuffer(regionPeaksBuffer, 0, regionPeaksData);

          // Create glyph info buffer (curve_offset, curve_count, delta_offset, point_count per glyph)
          const glyphInfoData = new Uint32Array(parsedFont.glyphs.length * 4);
          let deltaOffset = 0;
          for (let g = 0; g < parsedFont.glyphs.length; g++) {
            const glyph = parsedFont.glyphs[g];
            const glyphDeltas = variation.glyphDeltas[g];
            if (glyph) {
              glyphInfoData[g * 4 + 0] = glyph.curveOffset;
              glyphInfoData[g * 4 + 1] = glyph.curveCount;
              glyphInfoData[g * 4 + 2] = deltaOffset;
              glyphInfoData[g * 4 + 3] = glyphDeltas?.pointCount ?? 0;
              if (glyphDeltas) {
                // Each delta is dx, dy packed into i32
                deltaOffset += glyphDeltas.pointCount * regionCount;
              }
            }
          }
          glyphInfoBuffer = device.createBuffer({
            size: Math.max(glyphInfoData.byteLength, 64),
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          });
          device.queue.writeBuffer(glyphInfoBuffer, 0, glyphInfoData);

          // Create deltas buffer (packed i16 pairs as i32)
          const totalDeltas = deltaOffset;
          const deltasData = new Int32Array(Math.max(totalDeltas, 16));
          let deltaIdx = 0;
          for (const glyphDeltas of variation.glyphDeltas) {
            if (glyphDeltas) {
              const pointCount = glyphDeltas.pointCount;
              for (let p = 0; p < pointCount; p++) {
                for (let r = 0; r < regionCount; r++) {
                  const idx = p * regionCount * 2 + r * 2;
                  const dx = glyphDeltas.deltas[idx] ?? 0;
                  const dy = glyphDeltas.deltas[idx + 1] ?? 0;
                  // Pack dx and dy as i16 pair into i32 (little-endian)
                  deltasData[deltaIdx++] = (dx & 0xFFFF) | ((dy & 0xFFFF) << 16);
                }
              }
            }
          }
          deltasBuffer = device.createBuffer({
            size: Math.max(deltasData.byteLength, 64),
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          });
          device.queue.writeBuffer(deltasBuffer, 0, deltasData);

          // Create interpolated curve buffer (output)
          // Needs COPY_DST so we can initialize it with base curves
          interpolatedCurveBuffer = device.createBuffer({
            size: Math.max(curveDataSize, 64),
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
          });
          // Initialize with base curves (so first render works before compute runs)
          device.queue.writeBuffer(interpolatedCurveBuffer, 0, curveDataArray);

          // Create compute bind group layout
          const computeBindGroupLayout = device.createBindGroupLayout({
            entries: [
              { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
              { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
            ],
          });

          computeBindGroup = device.createBindGroup({
            layout: computeBindGroupLayout,
            entries: [
              { binding: 0, resource: { buffer: variationUniformBuffer } },
              { binding: 1, resource: { buffer: regionPeaksBuffer } },
              { binding: 2, resource: { buffer: glyphInfoBuffer } },
              { binding: 3, resource: { buffer: baseCurveBuffer } },
              { binding: 4, resource: { buffer: deltasBuffer } },
              { binding: 5, resource: { buffer: interpolatedCurveBuffer } },
            ],
          });

          const computePipelineLayout = device.createPipelineLayout({
            bindGroupLayouts: [computeBindGroupLayout],
          });

          computePipeline = device.createComputePipeline({
            layout: computePipelineLayout,
            compute: {
              module: computeShaderModule,
              entryPoint: "main",
            },
          });

          // Create a bind group for rendering that uses interpolated curves
          if (variableBindGroupLayout) {
            variationBindGroupForRender = device.createBindGroup({
              layout: variableBindGroupLayout,
              entries: [
                { binding: 0, resource: { buffer: uniformBuffer } },
                { binding: 1, resource: { buffer: glyphInstanceBuffer } },
                { binding: 2, resource: { buffer: glyphDataBuffer } },
                { binding: 3, resource: { buffer: interpolatedCurveBuffer } },
              ],
            });
          }

          // Create a bind group for the FULL pipeline (with bands) that uses interpolated curves
          // This is needed when variable fonts have valid bands after GPU compute
          fullPipelineWithInterpolatedCurves = device.createBindGroup({
            layout: bindGroupLayout,
            entries: [
              { binding: 0, resource: { buffer: uniformBuffer } },
              { binding: 1, resource: { buffer: glyphInstanceBuffer } },
              { binding: 2, resource: { buffer: glyphDataBuffer } },
              { binding: 3, resource: { buffer: interpolatedCurveBuffer } },
              { binding: 4, resource: { buffer: bandBuffer } },
              { binding: 5, resource: { buffer: bandIndicesBuffer } },
            ],
          });
        }

        // Create band generation compute pipeline for variable fonts
        let bandComputePipeline: GPUComputePipeline | undefined;
        let bandComputeBindGroup: GPUBindGroup | undefined;
        let bandComputeParamsBuffer: GPUBuffer | undefined;
        let bandComputeGlyphInputBuffer: GPUBuffer | undefined;
        let bandComputeGlyphOutputBuffer: GPUBuffer | undefined;
        let bandComputeHeadersBuffer: GPUBuffer | undefined;
        let bandComputeIndicesBuffer: GPUBuffer | undefined;
        const hasBandCompute = isVariableFont;

        if (hasBandCompute) {
          const glyphCount = parsedFont.glyphs.length;
          const maxBandHeadersPerGlyph = MAX_BANDS;
          const maxIndicesPerGlyph = MAX_CURVES_PER_GLYPH * 2; // forward + reverse

          // Band params uniform buffer
          bandComputeParamsBuffer = device.createBuffer({
            size: 16, // 4 u32s
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
          });

          // Glyph input buffer (curve_offset, curve_count, bbox)
          bandComputeGlyphInputBuffer = device.createBuffer({
            size: glyphCount * 32, // 8 floats per glyph
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
          });

          // Glyph output buffer (band offsets and counts)
          bandComputeGlyphOutputBuffer = device.createBuffer({
            size: glyphCount * 16, // 4 u32s per glyph
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
          });

          // Band headers buffer
          bandComputeHeadersBuffer = device.createBuffer({
            size: glyphCount * maxBandHeadersPerGlyph * 16, // 4 values per band header
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
          });

          // Band indices buffer
          bandComputeIndicesBuffer = device.createBuffer({
            size: glyphCount * maxIndicesPerGlyph * 4, // u32 per index
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
          });

          // Create band compute shader module
          const bandComputeShaderModule = device.createShaderModule({
            code: BAND_GENERATE_SHADER_CODE,
          });

          // Create bind group layout for band compute
          const bandComputeBindGroupLayout = device.createBindGroupLayout({
            entries: [
              { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
              { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
              { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
              { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
              { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
            ],
          });

          // Use the appropriate curve buffer (interpolated for V4 fonts, regular for others)
          const curvesForBandCompute = hasGpuVariation && interpolatedCurveBuffer
            ? interpolatedCurveBuffer
            : curveBuffer;

          bandComputeBindGroup = device.createBindGroup({
            layout: bandComputeBindGroupLayout,
            entries: [
              { binding: 0, resource: { buffer: bandComputeParamsBuffer } },
              { binding: 1, resource: { buffer: bandComputeGlyphInputBuffer } },
              { binding: 2, resource: { buffer: curvesForBandCompute } },
              { binding: 3, resource: { buffer: bandComputeGlyphOutputBuffer } },
              { binding: 4, resource: { buffer: bandComputeHeadersBuffer } },
              { binding: 5, resource: { buffer: bandComputeIndicesBuffer } },
            ],
          });

          const bandComputePipelineLayout = device.createPipelineLayout({
            bindGroupLayouts: [bandComputeBindGroupLayout],
          });

          bandComputePipeline = device.createComputePipeline({
            layout: bandComputePipelineLayout,
            compute: {
              module: bandComputeShaderModule,
              entryPoint: "main",
            },
          });

          console.log('[Band Compute] Created band generation compute pipeline for', glyphCount, 'glyphs');
        }

        resourcesRef.current = {
          device,
          context,
          pipeline,
          uniformBuffer,
          glyphInstanceBuffer,
          glyphDataBuffer,
          curveBuffer,
          bandBuffer,
          bandIndicesBuffer,
          bindGroup,
          maxInstances: MAX_GLYPH_INSTANCES,
          gridPipeline,
          gridUniformBuffer,
          gridBindGroup,
          variablePipeline,
          variableBindGroup: hasGpuVariation ? variationBindGroupForRender : variableBindGroup,
          isVariableFont,
          // GPU compute interpolation resources
          computePipeline,
          computeBindGroup,
          variationUniformBuffer,
          baseCurveBuffer,
          regionPeaksBuffer,
          glyphInfoBuffer,
          deltasBuffer,
          interpolatedCurveBuffer,
          variationData: parsedFont.variation ?? undefined,
          hasGpuVariation,
          fullPipelineWithInterpolatedCurves,
          // Band generation compute resources
          bandComputePipeline,
          bandComputeBindGroup,
          bandComputeParamsBuffer,
          bandComputeGlyphInputBuffer,
          bandComputeGlyphOutputBuffer,
          bandComputeHeadersBuffer,
          bandComputeIndicesBuffer,
          hasBandCompute,
          bandsValid: false, // Bands need to be generated initially
          depthTexture,
          msaaTexture,
          canvasFormat,
        };

        isInitializedRef.current = true;

        // DEBUG: Log initial parsed font data
        console.log('[DEBUG INIT] First glyph from parsed font:', {
          glyphId: parsedFont.glyphs[0]?.glyphId,
          curveOffset: parsedFont.glyphs[0]?.curveOffset,
          curveCount: parsedFont.glyphs[0]?.curveCount,
          bbox: parsedFont.glyphs[0]?.bbox,
        });
        if (parsedFont.curves[0]) {
          console.log('[DEBUG INIT] First curve from parsed font:', parsedFont.curves[0]);
        }

        setState({
          isInitialized: true,
          error: null,
          isWebGPUSupported: true,
          isVariableFont,
          bufferUpdateTimeMs: 0,
        });
      } catch (err) {
        setState({
          isInitialized: false,
          error: err instanceof Error ? err.message : "Unknown error",
          isWebGPUSupported: true,
          isVariableFont: false,
          bufferUpdateTimeMs: 0,
        });
      }
    }

    initialize();

    return () => {
      cancelled = true;
      if (animationFrameRef.current) {
        cancelAnimationFrame(animationFrameRef.current);
      }
      // Cleanup GPU resources
      if (resourcesRef.current) {
        resourcesRef.current.uniformBuffer.destroy();
        resourcesRef.current.glyphInstanceBuffer.destroy();
        resourcesRef.current.glyphDataBuffer.destroy();
        resourcesRef.current.curveBuffer.destroy();
        resourcesRef.current.bandBuffer.destroy();
        resourcesRef.current.bandIndicesBuffer.destroy();
        resourcesRef.current.gridUniformBuffer.destroy();
        // Cleanup compute resources
        resourcesRef.current.variationUniformBuffer?.destroy();
        resourcesRef.current.baseCurveBuffer?.destroy();
        resourcesRef.current.regionPeaksBuffer?.destroy();
        resourcesRef.current.glyphInfoBuffer?.destroy();
        resourcesRef.current.deltasBuffer?.destroy();
        resourcesRef.current.interpolatedCurveBuffer?.destroy();
        // Cleanup band compute resources
        resourcesRef.current.bandComputeParamsBuffer?.destroy();
        resourcesRef.current.bandComputeGlyphInputBuffer?.destroy();
        resourcesRef.current.bandComputeGlyphOutputBuffer?.destroy();
        resourcesRef.current.bandComputeHeadersBuffer?.destroy();
        resourcesRef.current.bandComputeIndicesBuffer?.destroy();
        resourcesRef.current = null;
      }
    };
  }, [canvasRef, gpuFontData, isVariableFont]);

  // Effect: Update curves when axis values change using fast WASM extraction
  // DEBUG: Set to true to skip extractCurvesFast and use original gpufont curves
  const DEBUG_SKIP_EXTRACT_CURVES = false;

  useEffect(() => {
    // VERY AGGRESSIVE DEBUG: Log EVERYTHING to find where we're failing
    console.log('🔴🔴🔴 [AXIS EFFECT] Running effect - checking conditions...');
    console.log('  - DEBUG_SKIP_EXTRACT_CURVES:', DEBUG_SKIP_EXTRACT_CURVES);
    console.log('  - axisValues:', axisValues);
    console.log('  - axes:', axes);
    console.log('  - extractCurvesFast:', typeof extractCurvesFast);
    console.log('  - isVariableFont:', isVariableFont);
    console.log('  - resourcesRef.current:', !!resourcesRef.current);
    console.log('  - parsedFontRef.current:', !!parsedFontRef.current);
    console.log('  - state.isInitialized:', state.isInitialized);

    if (DEBUG_SKIP_EXTRACT_CURVES) {
      console.log('[DEBUG] Skipping extractCurvesFast - using original gpufont curves');
      return;
    }
    if (!axisValues || !axes || axes.length === 0) {
      console.log('🔴 [AXIS EFFECT] Returning early: no axisValues or axes');
      return;
    }
    if (!extractCurvesFast || !isVariableFont) {
      console.log('🔴 [AXIS EFFECT] Returning early: no extractCurvesFast or not variable font');
      return;
    }

    const resources = resourcesRef.current;
    const parsedFont = parsedFontRef.current;
    if (!resources || !parsedFont) {
      console.log('🔴 [AXIS EFFECT] Returning early: no resources or parsedFont');
      return;
    }

    // Check if axis values actually changed
    const lastValues = lastAxisValuesRef.current;
    let changed = !lastValues;
    if (lastValues) {
      for (const axis of axes) {
        const oldVal = lastValues[axis.tag];
        const newVal = axisValues[axis.tag];
        if (oldVal !== newVal) {
          changed = true;
          break;
        }
      }
    }

    if (!changed) return;

    // Store new values
    lastAxisValuesRef.current = { ...axisValues };

    // Extract curves fast - returns curves, per-glyph curve counts, AND updated bboxes
    const startTime = performance.now();
    const result = extractCurvesFast(axisValues);
    if (result && result.curves.length > 0) {
      const { curves, curve_counts, bboxes } = result;

      // CRITICAL: curve_counts and bboxes are indexed by glyph_id (0, 1, 2, ...),
      // NOT by parsedFont.glyphs array index! We must use glyph.glyphId to look up
      // the correct data, and pre-compute curve offsets per glyph_id.

      // Pre-compute curve offsets per glyph_id
      // curve_counts[gid] = number of curves for glyph_id gid
      // curveOffsetsByGlyphId[gid] = starting offset in curve buffer for glyph_id gid
      const numGlyphIds = curve_counts.length;
      const curveOffsetsByGlyphId = new Uint32Array(numGlyphIds);
      let runningOffset = 0;
      for (let gid = 0; gid < numGlyphIds; gid++) {
        curveOffsetsByGlyphId[gid] = runningOffset;
        runningOffset += curve_counts[gid] ?? 0;
      }

      // DEBUG: Compare extractCurvesFast output with original gpufont data
      const firstGlyph = parsedFont.glyphs[0];
      if (firstGlyph) {
        const firstGlyphId = firstGlyph.glyphId;
        const firstGlyphCurves = curve_counts[firstGlyphId] ?? 0;
        const firstCurveOffset = curveOffsetsByGlyphId[firstGlyphId] ?? 0;

        // ORIGINAL curves from gpufont (from parsedFont)
        const origCurves = parsedFont.curves.slice(firstGlyph.curveOffset, firstGlyph.curveOffset + firstGlyph.curveCount);
        const origFirstCurve = origCurves[0];

        // NEW curves from extractCurvesFast
        const newFirstCurve = curves.slice(firstCurveOffset * 6, firstCurveOffset * 6 + 6);

        console.log('[DEBUG COMPARE] Glyph 0 (id=%d):', firstGlyphId);
        console.log('  GPUFONT: curveOffset=%d, curveCount=%d', firstGlyph.curveOffset, firstGlyph.curveCount);
        console.log('  EXTRACT: curveOffset=%d, curveCount=%d', firstCurveOffset, firstGlyphCurves);
        console.log('  GPUFONT first curve:', origFirstCurve ? [origFirstCurve.p1.x, origFirstCurve.p1.y, origFirstCurve.p2.x, origFirstCurve.p2.y, origFirstCurve.p3.x, origFirstCurve.p3.y] : 'none');
        console.log('  EXTRACT first curve:', Array.from(newFirstCurve));
        console.log('  GPUFONT bbox:', firstGlyph.bbox);
        console.log('  EXTRACT bbox:', Array.from(bboxes.slice(firstGlyphId * 4, firstGlyphId * 4 + 4)));

        // Check if curve counts match
        if (firstGlyph.curveCount !== firstGlyphCurves) {
          console.warn('[DEBUG] CURVE COUNT MISMATCH! gpufont=%d, extract=%d', firstGlyph.curveCount, firstGlyphCurves);
        }
      }
      console.log('[DEBUG] Total: gpufont curves=%d, extract curves=%d', parsedFont.curves.length, result.total_curves);

      // Update the correct curve buffer based on whether GPU variation is enabled
      // When hasGpuVariation is true, rendering uses interpolatedCurveBuffer, not curveBuffer!
      const curveDataBuffer = new Float32Array(curves.length);
      curveDataBuffer.set(curves);

      const targetCurveBuffer = resources.hasGpuVariation && resources.interpolatedCurveBuffer
        ? resources.interpolatedCurveBuffer
        : resources.curveBuffer;

      // CRITICAL: Check if the buffer is large enough!
      const requiredSize = curves.length * 4; // Float32 = 4 bytes
      if (requiredSize > targetCurveBuffer.size) {
        console.error('[BUFFER OVERFLOW] Curve buffer too small!', {
          required: requiredSize,
          available: targetCurveBuffer.size,
          initialCurves: parsedFont.curves.length,
          newCurves: result.total_curves,
        });
        // Can't proceed - buffer is too small
        return;
      }

      console.log('[DEBUG] Buffer size check:', {
        required: requiredSize,
        available: targetCurveBuffer.size,
        ok: requiredSize <= targetCurveBuffer.size,
      });

      resources.device.queue.writeBuffer(targetCurveBuffer, 0, curveDataBuffer);

      // Update glyph data buffer with new curve offsets AND bboxes
      // Glyph data layout: 12 floats per glyph (first 6 are u32, remaining 6 are f32)
      const glyphDataArrayBuffer = new ArrayBuffer(parsedFont.glyphs.length * 48);
      const glyphDataU32 = new Uint32Array(glyphDataArrayBuffer);
      const glyphDataF32 = new Float32Array(glyphDataArrayBuffer);

      for (let i = 0; i < parsedFont.glyphs.length; i++) {
        const glyph = parsedFont.glyphs[i];
        if (!glyph) continue;

        // CRITICAL: Use glyph.glyphId to look up curve data, NOT array index i!
        const glyphId = glyph.glyphId;
        const offset = i * 12;
        const curveCount = curve_counts[glyphId] ?? 0;
        const curveOffset = curveOffsetsByGlyphId[glyphId] ?? 0;

        // Update curve offset and count from the new extraction
        glyphDataU32[offset + 0] = curveOffset;
        glyphDataU32[offset + 1] = curveCount;

        // Update band offsets for dynamic band generation
        // Each glyph gets bands starting at glyph_idx * MAX_BANDS
        if (resources.hasBandCompute) {
          const bandCount = Math.min(
            Math.max(1, Math.ceil(Math.sqrt(curveCount))),
            MAX_BANDS
          );
          glyphDataU32[offset + 2] = i * MAX_BANDS; // h_band_offset
          glyphDataU32[offset + 3] = 0; // v_band_offset (unused for now)
          glyphDataU32[offset + 4] = curveCount >= 2 ? bandCount : 0; // h_band_count
          glyphDataU32[offset + 5] = 0; // v_band_count (unused for now)
        } else {
          // Keep original band offsets for non-compute path
          glyphDataU32[offset + 2] = glyph.hBandOffset;
          glyphDataU32[offset + 3] = glyph.vBandOffset;
          glyphDataU32[offset + 4] = glyph.hBandCount;
          glyphDataU32[offset + 5] = glyph.vBandCount;
        }

        // UPDATE BBOXES from the new extraction using glyphId, not i!
        const bboxIdx = glyphId * 4;
        glyphDataF32[offset + 6] = bboxes[bboxIdx + 0] ?? glyph.bbox.minX;  // minX
        glyphDataF32[offset + 7] = bboxes[bboxIdx + 1] ?? glyph.bbox.minY;  // minY
        glyphDataF32[offset + 8] = bboxes[bboxIdx + 2] ?? glyph.bbox.maxX;  // maxX
        glyphDataF32[offset + 9] = bboxes[bboxIdx + 3] ?? glyph.bbox.maxY;  // maxY

        // Keep metrics the same
        glyphDataF32[offset + 10] = glyph.advanceWidth;
        glyphDataF32[offset + 11] = glyph.leftSideBearing;
      }

      resources.device.queue.writeBuffer(resources.glyphDataBuffer, 0, new Float32Array(glyphDataArrayBuffer));

      // Mark bands as invalid since curves changed
      resources.bandsValid = false;

      // Regenerate bands on GPU for full Slug acceleration
      if (resources.hasBandCompute) {
        runBandGeneration(curve_counts, bboxes);
      }

      const endTime = performance.now();
      console.log(`[Fast Curves] Updated ${result.total_curves} curves + glyph data (offsets + bboxes) in ${(endTime - startTime).toFixed(1)}ms`);
    }
  // Note: state.isInitialized is included so this effect re-runs after async initialization completes.
  // Without it, the effect would only run when axisValues change, but the initial axis values
  // need to be processed after resourcesRef.current is set.
  }, [axisValues, axes, extractCurvesFast, isVariableFont, state.isInitialized]);

  // Render function
  function render(
    glyphs: PositionedGlyph[],
    options: RenderOptions,
  ): void {
    const resources = resourcesRef.current;
    const canvas = canvasRef.current;
    const parsedFont = parsedFontRef.current;

    if (!resources || !canvas || !parsedFont) return;

    const { device, context, pipeline, uniformBuffer, glyphInstanceBuffer, bindGroup,
            gridPipeline, gridUniformBuffer, gridBindGroup } = resources;

    // View transform values
    const zoom = options.zoom;
    const panX = options.panX;
    const panY = options.panY;

    // Update grid uniform buffer
    // WGSL struct alignment: vec4 needs 16-byte alignment
    // Layout: canvas_w(0), canvas_h(4), zoom(8), pan_x(12), pan_y(16), pad(20,24,28), grid_color(32-44), bg_color(48-60), threshold(64)
    const gridUniformData = new Float32Array(20); // 80 bytes / 4 = 20 floats
    gridUniformData[0] = canvas.width;
    gridUniformData[1] = canvas.height;
    gridUniformData[2] = zoom;
    gridUniformData[3] = panX * zoom; // Pre-multiply pan by zoom for screen space
    gridUniformData[4] = panY * zoom;
    // Padding to align vec4 (indices 5, 6, 7)
    gridUniformData[5] = 0;
    gridUniformData[6] = 0;
    gridUniformData[7] = 0;
    // Grid color - subtle gray (offset 32 = index 8)
    gridUniformData[8] = 0.5;   // grid_color.r
    gridUniformData[9] = 0.5;   // grid_color.g
    gridUniformData[10] = 0.5;  // grid_color.b
    gridUniformData[11] = 0.2;  // grid_color.a (subtle)
    // Background color (offset 48 = index 12)
    gridUniformData[12] = options.backgroundColor[0];
    gridUniformData[13] = options.backgroundColor[1];
    gridUniformData[14] = options.backgroundColor[2];
    gridUniformData[15] = options.backgroundColor[3];
    // Zoom threshold for grid visibility (show grid at 500% zoom and above, like Figma)
    gridUniformData[16] = 5.0;

    device.queue.writeBuffer(gridUniformBuffer, 0, gridUniformData);

    // Update main uniform buffer
    const uniformData = new Float32Array(40);

    // Row-major 4x4 identity matrix with scale
    uniformData[0] = zoom;
    uniformData[1] = 0;
    uniformData[2] = 0;
    uniformData[3] = 0;
    uniformData[4] = 0;
    uniformData[5] = zoom;
    uniformData[6] = 0;
    uniformData[7] = 0;
    uniformData[8] = 0;
    uniformData[9] = 0;
    uniformData[10] = 1;
    uniformData[11] = 0;
    uniformData[12] = panX * zoom;
    uniformData[13] = panY * zoom;
    uniformData[14] = 0;
    uniformData[15] = 1;

    // Canvas dimensions
    uniformData[16] = canvas.width;
    uniformData[17] = canvas.height;

    // Font size and units per em
    uniformData[18] = options.fontSize;
    uniformData[19] = parsedFont.header.unitsPerEm;

    // Text color
    uniformData[20] = options.color[0];
    uniformData[21] = options.color[1];
    uniformData[22] = options.color[2];
    uniformData[23] = options.color[3];

    // Background color
    uniformData[24] = options.backgroundColor[0];
    uniformData[25] = options.backgroundColor[1];
    uniformData[26] = options.backgroundColor[2];
    uniformData[27] = options.backgroundColor[3];

    // Node flip scale and center
    uniformData[28] = options.nodeScaleX ?? 1;
    uniformData[29] = options.nodeScaleY ?? 1;
    uniformData[30] = options.nodeCenterX ?? 0;
    uniformData[31] = options.nodeCenterY ?? 0;

    // Node rotation (radians) - Z axis
    uniformData[32] = options.nodeRotation ?? 0;
    // 3D rotation: X axis (pitch) and Y axis (yaw)
    uniformData[33] = options.nodeRotationX ?? 0;
    uniformData[34] = options.nodeRotationY ?? 0;
    // Perspective distance for foreshortening
    uniformData[35] = options.perspectiveDistance ?? 5000;

    device.queue.writeBuffer(uniformBuffer, 0, uniformData);

    // Update glyph instances
    const instanceCount = Math.min(glyphs.length, resources.maxInstances);
    // Use ArrayBuffer with both Uint32 and Float32 views for proper data types
    const instanceBuffer = new ArrayBuffer(instanceCount * 16); // 4 floats * 4 bytes
    const instanceDataU32 = new Uint32Array(instanceBuffer);
    const instanceDataF32 = new Float32Array(instanceBuffer);

    for (let i = 0; i < instanceCount; i++) {
      const glyph = glyphs[i];
      if (!glyph) continue;

      // Find glyph data index
      let glyphDataIndex = 0;
      for (let j = 0; j < parsedFont.glyphs.length; j++) {
        const glyphData = parsedFont.glyphs[j];
        if (glyphData && glyphData.glyphId === glyph.glyphId) {
          glyphDataIndex = j;
          break;
        }
      }

      // glyph_id is u32, x/y/_pad are f32
      instanceDataU32[i * 4 + 0] = glyphDataIndex;
      instanceDataF32[i * 4 + 1] = glyph.x;
      instanceDataF32[i * 4 + 2] = glyph.y;
      instanceDataF32[i * 4 + 3] = 0; // padding
    }

    const instanceData = new Float32Array(instanceBuffer);

    device.queue.writeBuffer(glyphInstanceBuffer, 0, instanceData);

    // Create command encoder
    const commandEncoder = device.createCommandEncoder();

    // Get current texture
    const textureView = context.getCurrentTexture().createView();

    // Recreate MSAA and depth textures if canvas size changed
    if (resources.depthTexture.width !== canvas.width || resources.depthTexture.height !== canvas.height) {
      resources.depthTexture.destroy();
      resources.depthTexture = device.createTexture({
        size: [canvas.width || 1, canvas.height || 1],
        format: "depth24plus",
        sampleCount: 4,
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
      resources.msaaTexture.destroy();
      resources.msaaTexture = device.createTexture({
        size: [canvas.width || 1, canvas.height || 1],
        format: resources.canvasFormat,
        sampleCount: 4,
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
    }
    const depthView = resources.depthTexture.createView();
    const msaaView = resources.msaaTexture.createView();

    // First render pass: Draw glyphs (MSAA + depth testing)
    // MSAA: render to multisampled texture, resolve to canvas texture
    const glyphRenderPass = commandEncoder.beginRenderPass({
      colorAttachments: [
        {
          view: msaaView,
          resolveTarget: textureView,
          clearValue: {
            r: options.backgroundColor[0],
            g: options.backgroundColor[1],
            b: options.backgroundColor[2],
            a: options.backgroundColor[3],
          },
          loadOp: "clear",
          storeOp: "store", // keep MSAA data for grid pass
        },
      ],
      depthStencilAttachment: {
        view: depthView,
        depthClearValue: 1.0,
        depthLoadOp: "clear",
        depthStoreOp: "discard",
      },
    });

    // Pipeline selection:
    // - Static fonts: use full pipeline with pre-computed bands (bindGroup -> curveBuffer)
    // - Variable fonts with valid bands: use full pipeline with interpolated curves
    // - Variable fonts without valid bands: use simplified pipeline (no bands)
    // DEBUG: Force variable pipeline to see debug strokes
    const DEBUG_FORCE_VARIABLE_PIPELINE = true;
    const useFullPipeline = !DEBUG_FORCE_VARIABLE_PIPELINE && (
      !resources.isVariableFont ||
      (resources.hasBandCompute && resources.bandsValid)
    );

    // DEBUG: Log pipeline selection
    console.log('[Render] Pipeline:', {
      useFullPipeline,
      isVar: resources.isVariableFont,
      hasVarPipe: !!resources.variablePipeline,
      hasVarBG: !!resources.variableBindGroup,
    });

    if (useFullPipeline) {
      // Full pipeline with band acceleration
      glyphRenderPass.setPipeline(pipeline);
      // For variable fonts, use bind group with interpolated curves
      if (resources.isVariableFont && resources.hasGpuVariation && resources.fullPipelineWithInterpolatedCurves) {
        glyphRenderPass.setBindGroup(0, resources.fullPipelineWithInterpolatedCurves);
      } else {
        glyphRenderPass.setBindGroup(0, bindGroup);
      }
    } else if (resources.variablePipeline && resources.variableBindGroup) {
      // Variable font without valid bands - use simplified pipeline (has debug strokes)
      glyphRenderPass.setPipeline(resources.variablePipeline);
      glyphRenderPass.setBindGroup(0, resources.variableBindGroup);
    } else {
      // Fallback to full pipeline
      glyphRenderPass.setPipeline(pipeline);
      glyphRenderPass.setBindGroup(0, bindGroup);
    }

    // Draw glyphs (6 vertices per glyph for the quad)
    if (instanceCount > 0) {
      glyphRenderPass.draw(6, instanceCount);
    }

    glyphRenderPass.end();

    // Second render pass: Draw grid on top (only visible at high zoom)
    const gridRenderPass = commandEncoder.beginRenderPass({
      colorAttachments: [
        {
          view: msaaView,
          resolveTarget: textureView,
          loadOp: "load", // Preserve glyphs from previous pass
          storeOp: "discard",
        },
      ],
    });

    gridRenderPass.setPipeline(gridPipeline);
    gridRenderPass.setBindGroup(0, gridBindGroup);
    gridRenderPass.draw(3); // Fullscreen triangle
    gridRenderPass.end();

    // Submit commands
    device.queue.submit([commandEncoder.finish()]);
  }

  // Get glyph data for a glyph ID
  function getGlyphData(glyphId: number): ParsedGlyph | null {
    const parsedFont = parsedFontRef.current;
    if (!parsedFont) return null;
    return parsedFont.glyphById.get(glyphId) || null;
  }

  // Get font metrics
  function getFontMetrics() {
    const parsedFont = parsedFontRef.current;
    if (!parsedFont) return null;
    return {
      unitsPerEm: parsedFont.header.unitsPerEm,
      ascender: parsedFont.header.ascender,
      descender: parsedFont.header.descender,
      lineGap: parsedFont.header.lineGap,
    };
  }

  return {
    ...state,
    render,
    runVariationCompute,
    getGlyphData,
    getFontMetrics,
    parsedFont: parsedFontRef.current,
  };
}
