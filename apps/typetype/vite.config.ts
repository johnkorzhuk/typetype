/// <reference path="./src/vite-env.d.ts" />

import { defineConfig } from "vite";

// https://vite.dev/config/
// Plugma invokes this twice with `context: 'main' | 'ui'` to discriminate
// the plugin-sandbox bundle from the iframe UI bundle. We don't render a
// React UI — main.ts calls figma.showUI with an inline redirect HTML to
// hosted/typetype on localhost:5173. Both branches return an empty config.
export default defineConfig(({ context: _context }) => {
  return {};
});
