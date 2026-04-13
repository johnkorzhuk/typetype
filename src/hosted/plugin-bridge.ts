/**
 * Plugin Bridge: typed message passing between hosted UI and Figma sandbox.
 *
 * UI → Sandbox: parent.postMessage({ pluginMessage: msg }, '*')
 * Sandbox → UI: arrives via window.onmessage as event.data.pluginMessage
 *
 * Uint8Array is natively supported by Figma's structured clone.
 */

import type { PluginMessage, UIMessage } from "@/shared/messages";

type MessageHandler = (msg: PluginMessage) => void;

const handlers = new Set<MessageHandler>();

/**
 * Send a message from the hosted UI to the Figma plugin sandbox.
 */
export function sendToPlugin(msg: UIMessage): void {
  parent.postMessage({ pluginMessage: msg, pluginId: "*" }, "*");
}

/**
 * Register a handler for messages from the Figma plugin sandbox.
 * Returns an unsubscribe function.
 */
export function onPluginMessage(handler: MessageHandler): () => void {
  handlers.add(handler);
  return () => handlers.delete(handler);
}

/**
 * Check if we're running inside a Figma plugin iframe.
 * When running standalone (dev mode in browser), this returns false.
 */
export function isInsideFigma(): boolean {
  try {
    return window.parent !== window && window.parent !== null;
  } catch {
    // Cross-origin access throws — we're in an iframe
    return true;
  }
}

// Global listener — set up once
if (typeof window !== "undefined") {
  window.addEventListener("message", (event: MessageEvent) => {
    const msg = event.data?.pluginMessage as PluginMessage | undefined;
    if (!msg || !msg.type) return;
    for (const handler of handlers) {
      handler(msg);
    }
  });
}
