import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import wasm from "vite-plugin-wasm";
import topLevelAwait from "vite-plugin-top-level-await";
import path from "path";

/**
 * Builds the hosted UI app (React + WebGPU + WASM).
 * This is served from a CDN and loaded in Figma's plugin iframe via redirect.
 * Needs a real HTTPS origin for WebGPU and WASM support.
 */

function wasmCachePlugin(): Plugin {
  return {
    name: "wasm-cache",
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        if (req.url?.endsWith(".wasm")) {
          res.setHeader("Cache-Control", "public, max-age=31536000, immutable");
        }
        next();
      });
    },
  };
}

export default defineConfig({
  root: "src/hosted",
  server: {
    port: 5173,
    headers: {
      "Cross-Origin-Embedder-Policy": "require-corp",
      "Cross-Origin-Opener-Policy": "same-origin",
    },
  },
  build: {
    outDir: path.resolve(__dirname, "dist/hosted"),
    emptyDir: true,
  },
  optimizeDeps: {},
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "src"),
    },
  },
  plugins: [
    wasmCachePlugin(),
    wasm(),
    topLevelAwait(),
    react({
      babel: {
        plugins: [["babel-plugin-react-compiler", {}]],
      },
    }),
  ],
});
