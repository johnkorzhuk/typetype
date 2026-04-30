import { defineConfig, type Plugin } from "vite";
import react from "@vitejs/plugin-react";
import wasm from "vite-plugin-wasm";
import topLevelAwait from "vite-plugin-top-level-await";

/**
 * Hosted UI for the Yaw plugin (React + WebGPU + WASM).
 * Served on a real origin (localhost in dev, CDN in prod) so WebGPU and WASM
 * work — Figma's plugin iframe redirects here on load.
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
  root: "src/ui",
  server: {
    port: 5173,
    headers: {
      "Cross-Origin-Embedder-Policy": "require-corp",
      "Cross-Origin-Opener-Policy": "same-origin",
    },
  },
  build: {
    outDir: "../../dist-ui",
    emptyOutDir: true,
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
