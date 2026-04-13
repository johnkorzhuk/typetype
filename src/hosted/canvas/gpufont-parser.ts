/**
 * Parser for .gpufont binary format (V4)
 *
 * Binary format based on Lengyel 2017 "GPU-Centered Font Rendering"
 * V4 adds variation data for GPU-side variable font interpolation
 */

// Magic number: "GPUF" in little-endian
const MAGIC = 0x46555047;
const FLAG_COMPRESSED = 0x01;
const FLAG_HAS_VARIATION = 0x02;

export interface GpufontHeader {
  version: number;
  flags: number;
  glyphCount: number;
  unitsPerEm: number;
  ascender: number;
  descender: number;
  lineGap: number;
  glyphTableOffset: number;
  curveDataOffset: number;
  bandDataOffset: number;
  cmapOffset: number;
  variationOffset: number;
}

export interface ParsedGlyph {
  glyphId: number;
  curveOffset: number;
  curveCount: number;
  hBandOffset: number;
  vBandOffset: number;
  hBandCount: number;
  vBandCount: number;
  bbox: { minX: number; minY: number; maxX: number; maxY: number };
  advanceWidth: number;
  leftSideBearing: number;
}

export interface QuadraticCurve {
  p1: { x: number; y: number };
  p2: { x: number; y: number };
  p3: { x: number; y: number };
}

export interface Band {
  curveCount: number;
  splitLocation: number;
  dataOffset: number;
}

export interface CmapEntry {
  unicode: number;
  glyphId: number;
}

// Variation data types for GPU-side interpolation
export interface VariationAxis {
  tag: string;
  minValue: number;
  defaultValue: number;
  maxValue: number;
}

export interface VariationRegion {
  peakCoords: Float32Array;
}

export interface GlyphDeltas {
  pointCount: number;
  // Deltas are stored as [point0_region0_dx, point0_region0_dy, point0_region1_dx, ...]
  deltas: Int16Array;
}

export interface VariationData {
  axes: VariationAxis[];
  regions: VariationRegion[];
  glyphDeltas: (GlyphDeltas | null)[];
}

export interface ParsedGpufont {
  header: GpufontHeader;
  glyphs: ParsedGlyph[];
  curves: QuadraticCurve[];
  bands: Band[];
  bandIndices: Uint16Array; // Interleaved forward/reverse indices
  cmap: CmapEntry[];
  // Map for quick unicode -> glyph lookup
  unicodeToGlyph: Map<number, number>;
  // Map for quick glyphId -> glyph data lookup
  glyphById: Map<number, ParsedGlyph>;
  // Variation data for GPU-side interpolation (null if not a variable font)
  variation: VariationData | null;
}

/**
 * Convert float16 to float32
 */
function f16ToF32(uint16: number): number {
  const sign = (uint16 >> 15) & 0x1;
  const exponent = (uint16 >> 10) & 0x1f;
  const mantissa = uint16 & 0x3ff;

  if (exponent === 0) {
    if (mantissa === 0) {
      return sign ? -0 : 0;
    }
    // Denormalized
    const val = mantissa / 1024 * Math.pow(2, -14);
    return sign ? -val : val;
  } else if (exponent === 31) {
    if (mantissa === 0) {
      return sign ? -Infinity : Infinity;
    }
    return NaN;
  }

  const val = Math.pow(2, exponent - 15) * (1 + mantissa / 1024);
  return sign ? -val : val;
}

/**
 * Decompress gzipped data using DecompressionStream API
 */
async function decompressGzip(data: Uint8Array): Promise<Uint8Array> {
  const ds = new DecompressionStream("gzip");
  const writer = ds.writable.getWriter();
  // Create a new ArrayBuffer copy to avoid SharedArrayBuffer type issues
  const buffer = new ArrayBuffer(data.byteLength);
  new Uint8Array(buffer).set(data);
  writer.write(buffer);
  writer.close();

  const reader = ds.readable.getReader();
  const chunks: Uint8Array[] = [];

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
  }

  const totalLength = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
  const result = new Uint8Array(totalLength);
  let offset = 0;
  for (const chunk of chunks) {
    result.set(chunk, offset);
    offset += chunk.length;
  }

  return result;
}

/**
 * Parse the .gpufont binary format
 */
export async function parseGpufont(data: Uint8Array): Promise<ParsedGpufont> {
  if (data.length < 64) {
    throw new Error("Invalid .gpufont: file too small");
  }

  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);

  // Read header
  const magic = view.getUint32(0, true);
  if (magic !== MAGIC) {
    throw new Error(`Invalid .gpufont: bad magic number 0x${magic.toString(16)}`);
  }

  const header: GpufontHeader = {
    version: view.getUint32(4, true),
    flags: view.getUint32(8, true),
    glyphCount: view.getUint32(12, true),
    unitsPerEm: view.getUint16(16, true),
    ascender: view.getInt16(18, true),
    descender: view.getInt16(20, true),
    lineGap: view.getInt16(22, true),
    glyphTableOffset: view.getUint32(24, true),
    curveDataOffset: view.getUint32(28, true),
    bandDataOffset: view.getUint32(32, true),
    cmapOffset: view.getUint32(36, true),
    variationOffset: view.getUint32(40, true),
  };

  // Decompress if needed
  let bodyData: Uint8Array;
  if (header.flags & FLAG_COMPRESSED) {
    const compressedBody = data.slice(64);
    bodyData = await decompressGzip(compressedBody);
    // Prepend header to decompressed body for correct offsets
    const fullData = new Uint8Array(64 + bodyData.length);
    fullData.set(data.slice(0, 64), 0);
    fullData.set(bodyData, 64);
    data = fullData;
  }

  const fullView = new DataView(data.buffer, data.byteOffset, data.byteLength);

  // Parse glyph table
  const glyphs: ParsedGlyph[] = [];
  let offset = header.glyphTableOffset;

  for (let i = 0; i < header.glyphCount; i++) {
    const glyph: ParsedGlyph = {
      glyphId: fullView.getUint16(offset, true),
      curveOffset: fullView.getUint32(offset + 2, true),
      curveCount: fullView.getUint16(offset + 6, true),
      hBandOffset: fullView.getUint16(offset + 8, true),
      vBandOffset: fullView.getUint16(offset + 10, true),
      hBandCount: fullView.getUint8(offset + 12),
      vBandCount: fullView.getUint8(offset + 13),
      bbox: {
        minX: f16ToF32(fullView.getUint16(offset + 14, true)),
        minY: f16ToF32(fullView.getUint16(offset + 16, true)),
        maxX: f16ToF32(fullView.getUint16(offset + 18, true)),
        maxY: f16ToF32(fullView.getUint16(offset + 20, true)),
      },
      advanceWidth: f16ToF32(fullView.getUint16(offset + 22, true)),
      leftSideBearing: f16ToF32(fullView.getUint16(offset + 24, true)),
    };
    glyphs.push(glyph);
    offset += 26;
  }

  // Parse curves
  const curves: QuadraticCurve[] = [];
  offset = header.curveDataOffset;
  const totalCurves = glyphs.reduce((sum, g) => sum + g.curveCount, 0);

  for (let i = 0; i < totalCurves; i++) {
    curves.push({
      p1: {
        x: f16ToF32(fullView.getUint16(offset, true)),
        y: f16ToF32(fullView.getUint16(offset + 2, true)),
      },
      p2: {
        x: f16ToF32(fullView.getUint16(offset + 4, true)),
        y: f16ToF32(fullView.getUint16(offset + 6, true)),
      },
      p3: {
        x: f16ToF32(fullView.getUint16(offset + 8, true)),
        y: f16ToF32(fullView.getUint16(offset + 10, true)),
      },
    });
    offset += 12;
  }

  // Parse band data
  const bands: Band[] = [];
  offset = header.bandDataOffset;

  // Count total bands from glyph data
  const totalBands = glyphs.reduce((sum, g) => sum + g.hBandCount + g.vBandCount, 0);

  // Read band headers
  for (let i = 0; i < totalBands; i++) {
    bands.push({
      curveCount: fullView.getUint16(offset, true),
      splitLocation: f16ToF32(fullView.getUint16(offset + 2, true)),
      dataOffset: fullView.getUint16(offset + 4, true),
    });
    offset += 6;
  }

  // Read interleaved band indices
  const totalBandIndices = bands.reduce((sum, b) => sum + b.curveCount, 0);
  const bandIndices = new Uint16Array(totalBandIndices * 2); // forward + reverse

  for (let i = 0; i < totalBandIndices; i++) {
    bandIndices[i * 2] = fullView.getUint16(offset, true); // forward
    bandIndices[i * 2 + 1] = fullView.getUint16(offset + 2, true); // reverse
    offset += 4;
  }

  // Parse cmap
  offset = header.cmapOffset;
  const cmapCount = fullView.getUint32(offset, true);
  offset += 4;

  const cmap: CmapEntry[] = [];
  const unicodeToGlyph = new Map<number, number>();

  for (let i = 0; i < cmapCount; i++) {
    const unicode = fullView.getUint32(offset, true);
    const glyphId = fullView.getUint16(offset + 4, true);
    cmap.push({ unicode, glyphId });
    unicodeToGlyph.set(unicode, glyphId);
    offset += 8;
  }

  // Build glyphId -> glyph lookup
  const glyphById = new Map<number, ParsedGlyph>();
  for (const glyph of glyphs) {
    glyphById.set(glyph.glyphId, glyph);
  }

  // Parse variation data (V4)
  let variation: VariationData | null = null;
  if (header.flags & FLAG_HAS_VARIATION) {
    offset = header.variationOffset;
    const axisCount = fullView.getUint32(offset, true);
    const regionCount = fullView.getUint32(offset + 4, true);
    offset += 8;

    // Read axis definitions
    const axes: VariationAxis[] = [];
    for (let i = 0; i < axisCount; i++) {
      const tagBytes = new Uint8Array(data.buffer, data.byteOffset + offset, 4);
      const tag = String.fromCharCode(...tagBytes);
      const minValue = fullView.getFloat32(offset + 4, true);
      const defaultValue = fullView.getFloat32(offset + 8, true);
      const maxValue = fullView.getFloat32(offset + 12, true);
      axes.push({ tag, minValue, defaultValue, maxValue });
      offset += 16;
    }

    // Read region peak coordinates
    const regions: VariationRegion[] = [];
    for (let i = 0; i < regionCount; i++) {
      const peakCoords = new Float32Array(axisCount);
      for (let j = 0; j < axisCount; j++) {
        peakCoords[j] = fullView.getFloat32(offset, true);
        offset += 4;
      }
      regions.push({ peakCoords });
    }

    // Read glyph delta offsets
    const glyphDeltaOffsets: number[] = [];
    for (let i = 0; i <= header.glyphCount; i++) {
      glyphDeltaOffsets.push(fullView.getUint32(offset, true));
      offset += 4;
    }

    // Read glyph deltas
    const deltaDataStart = offset;
    const glyphDeltas: (GlyphDeltas | null)[] = [];
    for (let i = 0; i < header.glyphCount; i++) {
      const deltaOffset = glyphDeltaOffsets[i] ?? 0;
      const nextOffset = glyphDeltaOffsets[i + 1] ?? deltaOffset;

      if (deltaOffset === nextOffset) {
        // No delta data for this glyph
        glyphDeltas.push(null);
      } else {
        const dataOffset = deltaDataStart + deltaOffset;
        const pointCount = fullView.getUint16(dataOffset, true);
        const glyphRegionCount = fullView.getUint16(dataOffset + 2, true);
        // Each point has dx, dy for each region
        const deltaCount = pointCount * glyphRegionCount * 2;
        const deltas = new Int16Array(deltaCount);
        for (let j = 0; j < deltaCount; j++) {
          deltas[j] = fullView.getInt16(dataOffset + 4 + j * 2, true);
        }
        glyphDeltas.push({ pointCount, deltas });
      }
    }

    variation = { axes, regions, glyphDeltas };
  }

  return {
    header,
    glyphs,
    curves,
    bands,
    bandIndices,
    cmap,
    unicodeToGlyph,
    glyphById,
    variation,
  };
}

/**
 * Get the glyph data for a given glyph ID
 */
export function getGlyphCurves(
  font: ParsedGpufont,
  glyphId: number
): QuadraticCurve[] {
  const glyph = font.glyphById.get(glyphId);
  if (!glyph) return [];

  return font.curves.slice(glyph.curveOffset, glyph.curveOffset + glyph.curveCount);
}

/**
 * Get horizontal bands for a glyph
 */
export function getHorizontalBands(
  font: ParsedGpufont,
  glyph: ParsedGlyph
): Band[] {
  return font.bands.slice(glyph.hBandOffset, glyph.hBandOffset + glyph.hBandCount);
}

/**
 * Get vertical bands for a glyph
 */
export function getVerticalBands(
  font: ParsedGpufont,
  glyph: ParsedGlyph
): Band[] {
  return font.bands.slice(glyph.vBandOffset, glyph.vBandOffset + glyph.vBandCount);
}
