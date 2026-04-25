// Slug glyph renderer
export { SlugRenderer } from "./slug-renderer";
export type { SlugRendererOptions, ShapeInstance } from "./slug-renderer";

// Raster (image-fill) renderer
export { RasterRenderer, pngToTexture } from "./raster-renderer";
export type { RasterInstance, RasterRendererOptions } from "./raster-renderer";

// Geometry pipeline (SVG paths / vector networks → GPU buffers)
export { processGeometryForGPU, parseSvgPath, vectorNetworkToCubics } from "./path-to-quadratic";
export type {
  Point,
  QuadraticCurve,
  CubicCurve,
  BBox,
  Band,
  ProcessedShape,
  GPUShapeData,
  AffineTransform,
} from "./path-to-quadratic";

// GPU font binary parser
export { parseGpufont, getGlyphCurves } from "./gpufont-parser";
export type {
  GpufontHeader,
  ParsedGlyph,
  ParsedGpufont,
  CmapEntry,
  VariationAxis,
  VariationRegion,
  GlyphDeltas,
  VariationData,
} from "./gpufont-parser";

// Shader strings (consumers may need raw WGSL for advanced workflows)
export {
  SLUG_SHADER_CODE,
  GRID_SHADER_CODE,
  VARIABLE_FONT_SHADER_CODE,
  VARIATION_COMPUTE_SHADER_CODE,
} from "./slug-shader";
export {
  BAND_GENERATE_SHADER_CODE,
  MAX_BANDS,
  MAX_CURVES_PER_GLYPH,
} from "./band-compute-shader";
