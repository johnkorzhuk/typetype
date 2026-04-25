import { defineConfig } from "vite";

export default defineConfig({
  root: "src",
  server: {
    port: 5174,
    headers: {
      "Cross-Origin-Embedder-Policy": "require-corp",
      "Cross-Origin-Opener-Policy": "same-origin",
    },
  },
  build: {
    outDir: "../dist",
    emptyOutDir: true,
  },
});
