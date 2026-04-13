/**
 * WASM Module Loader for TypeType
 *
 * Loads WASM modules lazily with caching. In the Figma plugin hosted iframe,
 * WASM files are served from the same CDN origin.
 *
 * Modules:
 * - gpufont-preprocessor: Cubic → quadratic Bézier conversion, band computation, binary serialization
 */

// ============================================================================
// Types
// ============================================================================

export interface WasmBindgenModule {
  default: (input?: WebAssembly.Module | RequestInfo | URL) => Promise<unknown>;
  [key: string]: unknown;
}

// ============================================================================
// WebGPU Device
// ============================================================================

let gpuDevicePromise: Promise<GPUDevice | null> | null = null;

export function getGPUDevice(): Promise<GPUDevice | null> {
  if (!navigator.gpu) return Promise.resolve(null);

  if (!gpuDevicePromise) {
    gpuDevicePromise = (async () => {
      try {
        const adapter = await navigator.gpu.requestAdapter({
          powerPreference: "high-performance",
        });
        if (!adapter) return null;
        const device = await adapter.requestDevice({
          requiredLimits: {
            maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
            maxBufferSize: adapter.limits.maxBufferSize,
          },
        });
        return device;
      } catch {
        return null;
      }
    })();
  }

  return gpuDevicePromise;
}

// ============================================================================
// GPU Font Preprocessor
// ============================================================================

let gpuFontModule: WasmBindgenModule | null = null;
let gpuFontPromise: Promise<WasmBindgenModule> | null = null;

export async function loadGpuFontModule(): Promise<WasmBindgenModule> {
  if (gpuFontModule) return gpuFontModule;
  if (gpuFontPromise) return gpuFontPromise;

  gpuFontPromise = (async () => {
    const mod = await import("../../../packages/gpufont-preprocessor/pkg/gpufont_preprocessor.js");
    await mod.default();
    gpuFontModule = mod;
    return mod;
  })();

  return gpuFontPromise;
}

// ============================================================================
// Parallel initialization
// ============================================================================

let initPromise: Promise<void> | null = null;

export function initAllModules(): Promise<void> {
  if (!initPromise) {
    initPromise = Promise.all([
      loadGpuFontModule(),
      getGPUDevice(),
    ]).then(() => {});
  }
  return initPromise;
}
