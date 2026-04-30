# Yaw

Single Figma plugin: serializes the current selection from the Figma sandbox
and renders it in a hosted UI iframe (React + WebGPU).

## Layout

```
manifest.json            # plugma reads this — name "Yaw", main src/plugin/main.ts
vite.config.ts           # plugma's sandbox config (kept empty)
vite.ui.config.ts        # hosted UI config (port 5173, COEP/COOP, wasm)
tsconfig.{base,plugin,ui}.json
src/
  plugin/                # Figma sandbox bundle
    main.ts              # showUI + selectionchange → serializeSelection
    figma-export/        # selection ↔ wire-format conversion
  protocol/              # shared wire-format types + iframe bridge
  ui/                    # hosted React UI (Vite root)
    index.html, main.tsx, App.tsx, plugin-wiring.ts
    canvas-engine/       # engine, viewport, drag, scene store
    renderer/            # WebGPU Slug glyph + raster pipeline
packages/
  gpufont-preprocessor/  # Rust crate (wasm-pack), standalone
```

## Develop

```bash
pnpm install
pnpm dev                 # plugma watcher + hosted UI on :5173
```

`dev:plugin` and `dev:ui` are also available individually.

## Build

```bash
pnpm build               # writes dist/ (plugma) and dist-ui/ (hosted UI)
pnpm typecheck
```

The plugin's `dist/manifest.json` and `dist/main.js` go into Figma; `dist-ui/`
is what you deploy to a CDN as the hosted UI.

## Loading in Figma

1. `pnpm build:plugin` (or `pnpm dev` to watch).
2. Figma desktop → Plugins → Development → Import plugin from manifest…
3. Pick `dist/manifest.json`.
4. Run **Yaw** from the Plugins menu. The iframe redirects to
   `http://localhost:5173` in dev (or your hosted URL in prod). Selecting
   anything on the canvas triggers an auto-import that renders in the WebGPU
   canvas.
