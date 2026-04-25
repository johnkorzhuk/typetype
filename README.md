# typetype monorepo

Two Figma plugins (typetype, fontmatch) sharing a WebGPU renderer pipeline
and Figma-export packages.

## Layout

```
apps/
  typetype/        # typetype Plugma plugin (manifest.json + src/main.ts)
  fontmatch/       # fontmatch Plugma plugin (skeleton)
hosted/
  typetype/        # React + WebGPU UI loaded into the typetype iframe
  fontmatch/       # placeholder hosted UI for fontmatch
packages/
  plugin-protocol/   # @typetype/plugin-protocol — wire format + bridge
  renderer/          # @typetype/renderer — Slug glyph + raster pipeline
  canvas-engine/     # @typetype/canvas-engine — engine, viewport, drag, scene store
  figma-export/      # @typetype/figma-export — selection serialize + reify
  gpufont-preprocessor/  # Rust crate (wasm-pack)
```

## Develop

Both plugins run their plugin-sandbox watcher via Plugma and their hosted UI
via Vite. They use different ports (5173 / 5174) so you can run them
concurrently.

```bash
pnpm install
pnpm dev:typetype    # plugma dev (sandbox watch) + hosted UI on :5173
pnpm dev:fontmatch   # plugma dev + hosted UI on :5174
```

## Build

```bash
pnpm build:typetype    # writes apps/typetype/dist/{manifest.json,main.js}
pnpm build:fontmatch   # writes apps/fontmatch/dist/...
pnpm build             # everything (recursive)
pnpm typecheck         # everything
```

## Loading the plugins in Figma

Each plugin has its own manifest. In Figma desktop:

1. Plugins → Development → Import plugin from manifest…
2. Select `apps/typetype/dist/manifest.json` (after `pnpm build:typetype`),
   or `apps/fontmatch/dist/manifest.json` for the second plugin.

Repeat for both — Figma doesn't auto-discover them.

## Sharing code

- **`@typetype/plugin-protocol`** — wire format + iframe bridge. Both sides
  of the iframe boundary import from this. The plugin sandbox uses
  `/messages` (types only); the hosted UI uses both `/messages` and
  `/bridge` (DOM).
- **`@typetype/figma-export`** — runs in the plugin sandbox. `serializeSelection`
  is the Figma-scene → wire format direction. `reifyAll` is the inverse
  (write-back); currently stubbed pending implementation.
- **`@typetype/renderer`** — pure WebGPU + Slug rendering. Framework-free.
- **`@typetype/canvas-engine`** — runtime that consumes wire-format payloads
  and drives the renderer. React-free.

The hosted UIs glue React + the canvas engine together for their respective
plugins.
