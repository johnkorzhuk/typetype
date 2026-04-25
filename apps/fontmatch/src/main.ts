import type { UIMessage } from "@typetype/plugin-protocol/messages";

// Hosted UI for fontmatch — separate Vite dev server on port 5174 so it
// can run concurrently with typetype's hosted UI on 5173.
const HOSTED_UI_URL = "http://localhost:5174";

export default function () {
  figma.showUI(
    `<script>window.location.href = "${HOSTED_UI_URL}"</script>`,
    { width: 800, height: 600 },
  );

  figma.ui.onmessage = async (msg: UIMessage) => {
    switch (msg.type) {
      case "ui-ready":
        // Stub: fontmatch will use serializeSelection from
        // @typetype/figma-export here once the renderer is wired up.
        break;
      case "import-selection":
      case "write-back":
        figma.notify("FontMatch is not implemented yet");
        break;
    }
  };
}
