import { defineConfig } from "vite";
import path from "path";

/**
 * Builds the Figma plugin sandbox code (code.js).
 * This runs in Figma's QuickJS sandbox — no DOM, no browser APIs.
 * Output: dist/code.js (single IIFE bundle)
 */
export default defineConfig({
  build: {
    outDir: "dist",
    emptyOutDir: false,
    target: "es2017",
    lib: {
      entry: path.resolve(__dirname, "src/plugin/code.ts"),
      name: "code",
      fileName: () => "code.js",
      formats: ["iife"],
    },
    rollupOptions: {
      output: {
        extend: true,
      },
    },
    sourcemap: false,
    minify: false,
  },
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "src"),
    },
  },
});
