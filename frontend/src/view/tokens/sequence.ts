// Text and DNA: the raw stream as characters, with the current cut drawn under
// it as spans. One row is enough for a partition; a cut whose pieces overlap
// needs more, and the extra rows are the point — overlapping k-mers are
// lossless but they are not a cut.

import { h } from "../dom";

/**
 * Lays spans out in as few rows as possible, each row holding only spans that
 * do not overlap. A partition gives one row; stride-1 k-mers of length k give
 * k rows, staggered.
 */
export function spanRows(starts: number[], lengths: number[]): number[] {
  const endOf: number[] = []; // where each row currently ends
  const row: number[] = [];
  for (let j = 0; j < starts.length; j++) {
    let r = 0;
    while (r < endOf.length && endOf[r] > starts[j]) r++;
    endOf[r] = starts[j] + lengths[j];
    row.push(r);
  }
  return row;
}

/**
 * Which token a click on character `at` means: the last one that covers it.
 *
 * In a partition only one does. Where pieces overlap, three do, and the last is
 * the one that *starts* there, so clicking along the stream steps through the
 * tokens one at a time.
 */
export function tokenAt(starts: number[], lengths: number[], at: number): number | null {
  for (let j = starts.length - 1; j >= 0; j--) if (starts[j] <= at && at < starts[j] + lengths[j]) return j;
  return null;
}

export interface SequenceView {
  el: HTMLElement;
  chars: HTMLSpanElement[];
  spans: HTMLElement; // the rows of token spans
}

/** The characters of the stream, one cell each, with an empty span layer. */
export function sequenceBackdrop(stream: string, cls: string): SequenceView {
  const chars = [...stream].map((c) => h("span", { class: "ch" }, c === " " ? "␣" : c));
  const spans = h("div", { class: "span-rows" });
  const el = h(
    "div",
    { class: `tokens tokens-seq ${cls}`, style: `--chars:${stream.length}` },
    h("div", { class: "char-row", "aria-hidden": "true" }, ...chars),
    spans,
  );
  return { el, chars, spans };
}
