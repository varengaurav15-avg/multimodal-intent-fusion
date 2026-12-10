/* Screen positions (px) of the parts that carry an AR callout, written by the projector every
   frame and read by the DOM overlay (no React re-render per frame). */
export const labelPositions = {
  ids: [] as string[],
  at: new Map<string, { x: number; y: number; visible: boolean }>(),
};
