// The sky field: the 32×32 image on a canvas, with the current cut's patches
// as buttons over it. The snapshot ships the pixels already asinh-stretched, the
// same numbers the features are computed from. That stretch is too gentle for the
// eye and leaves most galaxies nearly black, so the display undoes it and applies a
// stronger one, the same as ../attention's.
//
// Adapted from ../attention/src/view/tokens/image.ts, where the patch size was
// fixed at 8×8; here it is the choice under study.

import { h } from "../dom";
import { plural } from "./names";

export const FIELD_PX = 288; // on-screen size of the field

export interface ImagePayload {
  pixels: number[][]; // already asinh-stretched
  /** The same objects with no noise and almost no blur, stretched the same way. */
  sharp: number[][];
  /** What the generator put in each cell of a 4×4 grid, null where nothing. */
  objects: (string | null)[];
  seeing: number; // the blur's sigma in this field, in pixels
}

/** The brightest pixel outside the cosmic rays' cells. One of those pixels would
 *  otherwise set white for the whole field and leave the stars and galaxies dark. */
export function whiteLevel(stretched: number[][], objects: (string | null)[]): number {
  const side = Math.sqrt(objects.length);
  const px = stretched.length / side;
  return Math.max(
    ...stretched.flatMap((row, y) => row.filter((_, x) => objects[Math.floor(y / px) * side + Math.floor(x / px)] !== "cosmic ray")),
  );
}

/** The display's asinh stretch, in units of the sky noise: smaller lifts faint light more. */
const DISPLAY_STRETCH = 3;

export const STRETCH_NOTE = "Brightness is stretched so that faint galaxies show beside bright stars. The tokens use a gentler stretch.";

/** Gray levels 0..255: black at 2 sigma of the noise below the empty sky, white at `white`
 *  and above. `stretch` is the one the pixels already carry. */
export function grayLevels(stretched: number[][], white: number, stretch: number): Uint8ClampedArray {
  const shown = (v: number) => Math.asinh((stretch * Math.sinh(v)) / DISPLAY_STRETCH);
  const lo = Math.asinh(-2 / DISPLAY_STRETCH);
  const span = shown(white) - lo;
  return Uint8ClampedArray.from(stretched.flat(), (v) => (255 * (shown(v) - lo)) / span);
}

export function drawField(canvas: HTMLCanvasElement, pixels: number[][], objects: (string | null)[], stretch: number): void {
  const rows = pixels.length;
  const cols = pixels[0].length;
  canvas.width = cols;
  canvas.height = rows;
  const ctx = canvas.getContext("2d")!;
  const img = ctx.createImageData(cols, rows);
  const g = grayLevels(pixels, whiteLevel(pixels, objects), stretch);
  for (let i = 0; i < g.length; i++) {
    img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = g[i];
    img.data[4 * i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);
}

/** Whether cell j's light sits in its lower half, where its name would hide it.
 *  Stars and galaxies are centred, so in practice this moves cosmic rays' names. */
export function lowInCell(pay: ImagePayload, j: number): boolean {
  const side = Math.sqrt(pay.objects.length);
  const px = pay.sharp.length / side;
  const [row, col] = [Math.floor(j / side), j % side];
  const light = (from: number, to: number) =>
    pay.sharp.slice(row * px + from, row * px + to).reduce((t, r) => t + r.slice(col * px, (col + 1) * px).reduce((a, b) => a + b, 0), 0);
  return light(px / 2, px) > 1.05 * light(0, px / 2);
}

/** A name on every object. The cells are the generator's own, whatever the cut. */
export function objectLabels(pay: ImagePayload): HTMLElement {
  const side = Math.sqrt(pay.objects.length);
  return h(
    "div",
    { class: "object-grid", style: `--cols:${side};--rows:${side}`, "aria-hidden": "true" },
    ...pay.objects.map((o, j) => h("div", { class: lowInCell(pay, j) ? "is-low" : "" }, o === null ? null : h("span", { class: "object-tag" }, o))),
  );
}

/** The same grid in words. */
export function objectText(pay: ImagePayload): string {
  const count = new Map<string, number>();
  for (const o of pay.objects) if (o) count.set(o, (count.get(o) ?? 0) + 1);
  return [...count].map(([o, n]) => `${n} ${n === 1 ? o : plural(o)}`).join(", ");
}

export function imageBackdrop(): { el: HTMLElement; canvas: HTMLCanvasElement } {
  const canvas = h("canvas", { class: "field", "aria-hidden": "true" });
  const el = h("div", { class: "tokens tokens-image", style: `--field:${FIELD_PX}px` }, canvas);
  return { el, canvas };
}
