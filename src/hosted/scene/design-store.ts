/**
 * Design Store
 *
 * Global state for design-related settings using TanStack Store.
 * This includes font size, 3D rotation, and other rendering options.
 */

import { Store } from "@tanstack/store";

export interface ContentBounds {
  /** Width of the widest line after wrapping */
  width: number;
  /** Height of all content with current wrapping */
  height: number;
  /** Natural width - the widest paragraph if no wrapping occurred */
  naturalWidth: number;
}

export interface RotationOrigin {
  /** Fixed X coordinate for 3D rotation pivot */
  x: number;
  /** Fixed Y coordinate for 3D rotation pivot */
  y: number;
}

export interface DesignState {
  /** Font size in pixels */
  fontSize: number;
  /** 3D rotation around X axis (pitch) in radians */
  rotationX: number;
  /** 3D rotation around Y axis (yaw) in radians */
  rotationY: number;
  /** Field of view in degrees (controls perspective strength) */
  fov: number;
  /** Actual content bounds of the rendered text (for snap-to-content) */
  contentBounds: ContentBounds | null;
  /** Fixed rotation origin - captured when 3D rotation is first applied */
  rotationOrigin: RotationOrigin | null;
}

const initialState: DesignState = {
  fontSize: 72,
  rotationX: 0,
  rotationY: 0,
  fov: 50,
  contentBounds: null,
  rotationOrigin: null,
};

export const designStore = new Store<DesignState>(initialState);

// Actions
export function setFontSize(fontSize: number): void {
  designStore.setState((prev) => ({ ...prev, fontSize }));
}

export function setRotationX(rotationX: number): void {
  designStore.setState((prev) => ({ ...prev, rotationX }));
}

export function setRotationY(rotationY: number): void {
  designStore.setState((prev) => ({ ...prev, rotationY }));
}

export function setFov(fov: number): void {
  designStore.setState((prev) => ({ ...prev, fov }));
}

/**
 * Compute perspective distance from FOV angle and content bounds.
 * d = max(W, H) / (2 * tan(FOV/2))
 *
 * At FOV ≤ 60° with D = max(W, H), no single or combined rotation
 * can ever reach the near plane — mathematically proven safe.
 */
export function computePerspectiveDistance(
  fovDegrees: number,
  bounds: { width: number; height: number },
): number {
  const fovRad = (fovDegrees * Math.PI) / 180;
  const d = Math.max(bounds.width, bounds.height) / (2 * Math.tan(fovRad / 2));
  return Math.max(d, 1);
}

export function set3DRotation(rotationX: number, rotationY: number): void {
  designStore.setState((prev) => ({ ...prev, rotationX, rotationY }));
}

export function reset3DRotation(): void {
  designStore.setState((prev) => ({ ...prev, rotationX: 0, rotationY: 0, rotationOrigin: null }));
}

export function setRotationOrigin(origin: RotationOrigin | null): void {
  designStore.setState((prev) => ({ ...prev, rotationOrigin: origin }));
}

export function updateRotationOriginForMove(deltaX: number, deltaY: number): void {
  designStore.setState((prev) => {
    if (!prev.rotationOrigin) return prev;
    return {
      ...prev,
      rotationOrigin: {
        x: prev.rotationOrigin.x + deltaX,
        y: prev.rotationOrigin.y + deltaY,
      },
    };
  });
}

export function setContentBounds(contentBounds: ContentBounds | null): void {
  designStore.setState((prev) => ({ ...prev, contentBounds }));
}

export function resetDesignState(): void {
  designStore.setState(() => initialState);
}
