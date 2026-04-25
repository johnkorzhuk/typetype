import { sendToPlugin, onPluginMessage } from "@typetype/plugin-protocol/bridge";
import type { SerializedNode } from "@typetype/plugin-protocol/messages";
import type { CanvasEngine } from "@typetype/canvas-engine";

/**
 * Wire the plugin bridge to the engine. Must be called AFTER
 * `await engine.init()` — otherwise a fast "selection-done" can arrive
 * before the GPU device / renderers exist, and the import is dropped.
 *
 * Buffers nodes between selection-node and selection-done so the engine
 * receives a single import batch.
 */
export function wirePlugin(engine: CanvasEngine): () => void {
  let pending: SerializedNode[] = [];

  const off = onPluginMessage((msg) => {
    switch (msg.type) {
      case "selection-node":
        pending.push(msg.node);
        break;
      case "selection-done":
        void engine.importNodes(pending);
        pending = [];
        break;
    }
  });

  sendToPlugin({ type: "ui-ready" });
  return off;
}
