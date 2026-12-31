// Matrices and vectors, drawn. Shared by Act 2 (the lookup, the projection)
// and Act 3 (the table, the two tables of the agreement card), so that a table
// looks the same wherever it is shown and the drawing lives in one place.
//
// Magnitude is X slate opacity and a negative number is hatched, never a second
// hue (PLAN.md §6). A marked row is ruled and labelled, so colour is never the
// only signal.

import { extent } from "../model/act2";
import type { Matrix, Vector } from "../model/types";
import { fmt, h, s } from "./dom";
import { plural } from "./tokens/names";

const BAR_W = 300;
const BAR_H = 134;
const TICK_Y = BAR_H - 4; // the row of dimension numbers, which nothing may overlap
const VALUE_FLOOR = TICK_Y - 10; // as low as a negative bar's value label may sit

/** How to read the shading, in words that hold in both themes: a larger number is
 *  darker on the light surface and lighter on the dark one. */
export const SHADE_NOTE = "The more a cell stands out, the larger its number; a hatched cell is negative.";

/** A heatmap cell, sized for the matrix: a table of a few hundred rows wants
 *  thin ones and scrolls, an 8 by 8 projection wants room to be read. */
export function cellSize(rows: number, cols: number): { cell: number; row: number } {
  return {
    cell: Math.round(Math.max(11, Math.min(22, 180 / cols))),
    row: Math.round(Math.max(5, Math.min(14, 200 / rows))),
  };
}

/** The hatch a negative number is drawn with: never a second hue (PLAN §6). */
export function hatchDefs(): SVGElement {
  const p = s("pattern", { id: "neg-hatch", width: 4, height: 4, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" });
  p.append(s("line", { x1: 0, y1: 0, x2: 0, y2: 4, class: "hatch-line" }));
  return s("defs", {}, p);
}

/**
 * A matrix as a heatmap: X slate, opacity by magnitude, negatives hatched.
 *
 * Rows are thin, because there are up to a few hundred of them and the picture
 * to land is *the whole table, and your token is one row of it*. The picked row
 * is ruled and labelled, so it is never colour alone.
 */
export function heatmap(m: Matrix, picked: number | null, pickedLabel: string, rowNoun: string): HTMLElement {
  const { rows, cols, peak } = extent(m);
  const { cell, row: rh } = cellSize(rows, cols);
  const w = cols * cell;
  const gutter = picked === null ? 2 : 56; // room for the picked row's own label
  const hgt = rows * rh;
  const svg = s("svg", {
    class: "table-map",
    width: w + gutter,
    height: hgt + 2,
    viewBox: `0 0 ${w + gutter} ${hgt + 2}`,
    role: "img",
    "aria-label":
      `${rows} ${plural(rowNoun)} by ${cols} numbers` + (picked === null ? "." : `; ${rowNoun} ${picked + 1} is marked.`),
  });
  svg.append(hatchDefs());
  m.forEach((line, i) => {
    line.forEach((v, j) => {
      const a = Math.abs(v) / peak;
      svg.append(
        s("rect", {
          x: j * cell,
          y: 1 + i * rh,
          width: cell,
          height: rh,
          class: v < 0 ? "cell cell-neg" : "cell cell-pos",
          "fill-opacity": (0.08 + 0.92 * a).toFixed(3),
        }),
      );
    });
  });
  const box = h("div", { class: "table-scroll" }, svg);
  if (picked !== null) {
    svg.append(
      s("rect", { class: "row-pick", x: -1, y: 1 + picked * rh, width: w + 2, height: rh }),
      s("text", { class: "row-tag", x: w + 5, y: 1 + picked * rh + rh - 1 }, pickedLabel),
    );
    // bring the picked row into view once the box has a height, instantly:
    // a scroll is the consequence of a click, and nothing here animates
    queueMicrotask(() => {
      box.scrollTop = Math.max(0, 1 + (picked + 0.5) * rh - box.clientHeight / 2);
    });
  }
  return box;
}

/** A vector as signed bars: positive filled, negative hatched (PLAN §6). */
export function barRow(v: Vector, label: string, labels?: string[]): SVGSVGElement {
  const n = v.length;
  const lo = Math.min(0, ...v);
  const hi = Math.max(0, ...v) || 1;
  const bw = BAR_W / n;
  // the plot area stops above the value row, which stops above the tick row
  const y = (t: number) => VALUE_FLOOR - 12 - ((t - lo) / (hi - lo)) * (VALUE_FLOOR - 24);
  const svg = s("svg", { class: "vec-bars", viewBox: `0 0 ${BAR_W} ${BAR_H}`, role: "img", "aria-label": label });
  svg.append(hatchDefs(), s("line", { class: "axis", x1: 0, x2: BAR_W, y1: y(0), y2: y(0) }));
  v.forEach((t, i) => {
    const x = i * bw + 1;
    const top = y(Math.max(0, t));
    const tall = Math.max(1, Math.abs(y(t) - y(0)));
    svg.append(
      s(
        "rect",
        { x, y: top, width: bw - 2, height: tall, rx: 2, class: t >= 0 ? "vbar vbar-pos" : "vbar vbar-neg" },
        s("title", {}, `${labels?.[i] ?? `dimension ${i + 1}`}: ${fmt(t, 3)}`),
      ),
      s("text", { class: "tick-label", x: x + (bw - 2) / 2, y: TICK_Y, "text-anchor": "middle" }, String(i + 1)),
    );
    if (n <= 8)
      svg.append(
        s(
          "text",
          { class: "value", x: x + (bw - 2) / 2, y: t >= 0 ? top - 3 : Math.min(y(t) + 10, VALUE_FLOOR), "text-anchor": "middle" },
          fmt(t, 2),
        ),
      );
  });
  return svg;
}
