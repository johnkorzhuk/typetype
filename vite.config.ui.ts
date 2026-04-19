import { defineConfig } from "vite";
import { viteSingleFile } from "vite-plugin-singlefile";
import path from "path";

/**
 * Builds the minimal UI HTML that Figma loads.
 * In dev mode this redirects to localhost:5173.
 * In production this redirects to the CDN-hosted app.
 * Output: dist/ui.html (single inlined file)
 */
export default defineConfig({
  root: "src/ui",
  build: {
    outDir: path.resolve(__dirname, "dist"),
    emptyOutDir: false,
    rollupOptions: {
      input: path.resolve(__dirname, "src/ui/ui.html"),
      output: {
        entryFileNames: "ui.js",
      },
    },
  },
  plugins: [viteSingleFile()],
});
