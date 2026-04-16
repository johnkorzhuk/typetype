import { serializeSelection } from "./selection";
import type { UIMessage } from "@/shared/messages";

// Redirect the plugin iframe to the hosted UI.
// This gives the iframe a real origin, unlocking WebGPU and WASM.
// In dev: localhost. In production: CDN URL.
const HOSTED_UI_URL = "http://localhost:5173";

figma.showUI(
  `<script>window.location.href = "${HOSTED_UI_URL}"</script>`,
  { width: 800, height: 600 }
);

// Auto-import on selection change
figma.on("selectionchange", async () => {
  await serializeSelection();
});

figma.ui.onmessage = async (msg: UIMessage) => {
  switch (msg.type) {
    case "ui-ready": {
      // UI has loaded — send the current selection
      await serializeSelection();
      break;
    }
    case "import-selection": {
      await serializeSelection();
      break;
    }
    case "request-image": {
      const image = figma.getImageByHash(msg.hash);
      if (image) {
        const bytes = await image.getBytesAsync();
        figma.ui.postMessage({ type: "image-data", hash: msg.hash, bytes });
      }
      break;
    }
    case "write-back": {
      // TODO: implement write-back
      figma.notify("Write-back not yet implemented");
      break;
    }
  }
};
