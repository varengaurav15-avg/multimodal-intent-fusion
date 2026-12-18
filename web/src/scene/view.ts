/* View controls shared between the 3-D scene and the UI dock. */
export const viewState: {
  home: () => void;
  zoom: (steps: number) => void;       // +1 = closer, -1 = further
  rotate: (degrees: number) => void;   // orbit around the engine (positive = the engine turns left)
  tilt: (degrees: number) => void;     // orbit up / down (same sign as dragging the mouse up)
  xray: boolean;
} = {
  home: () => {},
  zoom: () => {},
  rotate: () => {},
  tilt: () => {},
  xray: false,
};
