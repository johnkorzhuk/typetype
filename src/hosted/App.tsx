import { useEffect, useRef } from "react";
import { useStore } from "@tanstack/react-store";
import { sceneNodeStore } from "./scene/scene-node-store";
import { CanvasEngine } from "./canvas/CanvasEngine";
import { ViewportController } from "./canvas/ViewportController";
import { DragController } from "./canvas/DragController";
import { wirePlugin } from "./plugin-wiring";

export function App() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  // Only React-state dependency: toggle the "Nothing selected" overlay.
  const hasNodes = useStore(sceneNodeStore, (s) => s.nodes.size > 0);

  useEffect(() => {
    const canvas = canvasRef.current!;
    const container = containerRef.current!;
    let disposed = false;
    const disposers: Array<() => void> = [];

    // Forward reference: engine needs a viewport snapshot callback and the
    // onContentChanged hook, but viewport is constructed second.
    const viewportRef: { current: ViewportController | null } = { current: null };
    const engine = new CanvasEngine(
      canvas,
      () => viewportRef.current!.snapshot(),
      { onContentChanged: () => viewportRef.current?.fit() },
    );
    const viewport = new ViewportController(canvas, container, engine);
    viewportRef.current = viewport;
    const drag = new DragController(canvas, viewport);

    viewport.attach();
    drag.attach();
    disposers.push(() => drag.detach(), () => viewport.detach());

    engine.init().then(
      () => {
        if (disposed) return;
        // Wire the plugin bridge only after the GPU pipeline is up so a
        // fast selection-done can't race past an uninitialized engine.
        disposers.push(wirePlugin(engine));
      },
      (err) => console.error("[typetype] engine init failed:", err),
    );

    return () => {
      disposed = true;
      for (const d of disposers) d();
      engine.destroy();
    };
  }, []);

  return (
    <div
      style={{
        width: "100%", height: "100%",
        display: "flex", flexDirection: "column",
        background: "#1e1e1e", color: "#fff",
        fontFamily: "-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
      }}
    >
      <div ref={containerRef} style={{ flex: 1, position: "relative", overflow: "hidden" }}>
        <canvas
          ref={canvasRef}
          style={{ width: "100%", height: "100%", display: "block" }}
        />
        {!hasNodes && (
          <div
            style={{
              position: "absolute", inset: 0,
              display: "flex", alignItems: "center", justifyContent: "center",
              color: "#555", fontSize: 13, pointerEvents: "none",
            }}
          >
            Nothing selected
          </div>
        )}
      </div>
    </div>
  );
}
