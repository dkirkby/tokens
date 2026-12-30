// The sky field: the 32×32 image on a canvas, with the current cut's patches
// as buttons over it. The snapshot ships the pixels already asinh-stretched —
// the same numbers the features are computed from — so what the class sees is
// what the tokens were made of.
//
// Adapted from ../attention/src/view/tokens/image.ts, where the patch size was
// fixed at 8×8; here it is the choice under study.

import { h } from "../dom";

export const FIELD_PX = 288; // on-screen size of the field

export interface ImagePayload {
  pixels: number[][]; // already asinh-stretched
}

/** Gray levels 0..255: a linear map of the stretched pixels onto the ramp. */
export function grayLevels(stretched: number[][]): Uint8ClampedArray {
  const vals = stretched.flat();
  const lo = Math.min(...vals);
  const hi = Math.max(...vals);
  const span = hi - lo || 1;
  return Uint8ClampedArray.from(vals, (v) => (255 * (v - lo)) / span);
}

export function drawField(canvas: HTMLCanvasElement, pay: ImagePayload): void {
  const rows = pay.pixels.length;
  const cols = pay.pixels[0].length;
  canvas.width = cols;
  canvas.height = rows;
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(cols, rows);
  const g = grayLevels(pay.pixels);
  for (let i = 0; i < g.length; i++) {
    img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = g[i];
    img.data[4 * i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

export function imageBackdrop(): { el: HTMLElement; canvas: HTMLCanvasElement } {
  const canvas = h("canvas", { class: "field", "aria-hidden": "true" });
  const el = h("div", { class: "tokens tokens-image", style: `--field:${FIELD_PX}px` }, canvas);
  return { el, canvas };
}
