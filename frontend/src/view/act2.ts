// Act 2 — from a token to a vector (PLAN.md §5.3).
//
// Three panels beside the shared strip, and which three depends on the route
// this domain takes. A stream with a vocabulary goes *id → one-hot → table*: a
// name, the one thing that name says, and a row read out of something learned.
// A stream without one goes *measurements → distances → projection*: no name at
// all, numbers the window carries about itself, and a fixed projection of them.
//
// The claim the Act has to earn is that one-hot says nothing. So it is measured
// here, in the browser: the distances between one-hot rows are computed and
// their spread shown, beside the same distances between the table's rows.
//
// d is fixed here and named on screen; the d control is Act 3's (PLAN §5.4).
// Every number is read from the snapshot or computed by model/; none is
// written into this file.

import katex from "katex";
import "katex/dist/katex.min.css";
import {
  extent,
  featuresAt,
  firstGroup,
  idAdjacency,
  idAt,
  lookupCheck,
  offDiagonal,
  oneHotDistances,
  pcaAt,
  pickD,
  projected,
  rowDistances,
  sampleTokens,
  sampleWindows,
  spread,
  standardized,
  table,
  tabled,
  windowDistances,
} from "../model/act2";
import { isVocab, tokenization } from "../model/snapshot";
import type { Domain, Matrix, Tokenization, Vector, VocabTokenization, WindowTokenization } from "../model/types";
import type { State, Store } from "../state";
import { setPanelTitle } from "./acts";
import { fmt, h, s } from "./dom";
import { plural, tokenNoun } from "./tokens/names";

const KATEX_OPTS = { throwOnError: false, strict: "ignore" as const };

/** What a group of tokens is called, for the sentence about id order. */
const GROUP_NOUN: Record<string, string> = {
  category: "sense category",
  triple: "cue word",
  amino: "amino acid",
};

/** The panel headings, which differ by route. */
const TITLES = {
  vocab: ["Ids", "One-hot", "The table"],
  window: ["Measurements", "Distances", "The projection"],
} as const;

const BAR_W = 300;
const BAR_H = 134;
const TICK_Y = BAR_H - 4; // the row of dimension numbers, which nothing may overlap
const VALUE_FLOOR = TICK_Y - 10; // as low as a negative bar's value label may sit

/** A heatmap cell, sized for the matrix: a table of a few hundred rows wants
 *  thin ones and scrolls, an 8 by 8 projection wants room to be read. */
function cellSize(rows: number, cols: number): { cell: number; row: number } {
  return {
    cell: Math.round(Math.max(11, Math.min(22, 180 / cols))),
    row: Math.round(Math.max(5, Math.min(14, 200 / rows))),
  };
}

// ---- small shared pieces -----------------------------------------------------

function tex(src: string, display = false): HTMLElement {
  const el = h("span", { class: display ? "tex-block" : "tex" });
  katex.render(src, el, { ...KATEX_OPTS, displayMode: display });
  return el;
}

/** The hatch a negative number is drawn with: never a second hue (PLAN §6). */
function hatchDefs(): SVGElement {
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
function heatmap(m: Matrix, picked: number | null, pickedLabel: string, rowNoun: string): HTMLElement {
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
function barRow(v: Vector, label: string, labels?: string[]): SVGSVGElement {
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

/** "a" or "an", so a computed noun can be dropped into a sentence. */
function article(noun: string): string {
  return /^[aeiou]/i.test(noun) ? "an" : "a";
}

/** A square distance matrix with its values, and its row and column names.
 *  Names are clipped to fit — six of them must share a narrow panel — with the
 *  whole of each kept in a tooltip. */
function distanceTable(m: Matrix, names: string[], caption: string): HTMLElement {
  const short = (n: string) => (n.length > 7 ? `${n.slice(0, 6)}…` : n);
  const head = h(
    "tr",
    {},
    h("th", { scope: "col" }, ""),
    ...names.map((n) => h("th", { scope: "col", title: n }, short(n))),
  );
  const body = m.map((row, i) =>
    h(
      "tr",
      {},
      h("th", { scope: "row", title: names[i] }, short(names[i])),
      ...row.map((v, j) => h("td", { class: i === j ? "is-diag" : "" }, i === j ? "0" : fmt(v, 3))),
    ),
  );
  // the caption sits outside the scroller: inside it would wrap to the table's
  // width rather than the panel's
  return h(
    "div",
    { class: "dist-block" },
    h("p", { class: "panel-sub dist-caption" }, caption),
    h("div", { class: "dist-wrap" }, h("table", { class: "dist-table" }, h("thead", {}, head), h("tbody", {}, ...body))),
  );
}

/** What a vocabulary entry reads as: a leading space has to be visible. */
function piece(dom: Domain, text: string): string {
  return dom.kind === "text" ? text.replace(/ /g, "␣") : text;
}

// ---- the Act -----------------------------------------------------------------

export function mountAct2(
  first: HTMLElement,
  second: HTMLElement,
  third: HTMLElement,
  store: Store,
  domains: Map<string, Domain>,
): void {
  const dom = (st: State) => domains.get(st.domain)!;
  const selected = (st: State, n: number) => Math.min(st.token ?? 0, Math.max(0, n - 1));

  // ---- panel 1: an id, or the measurements -------------------------------

  const buildIds = (st: State, d: Domain, tok: Tokenization): void => {
    const noun = tokenNoun(d, st.cut);
    if (isVocab(tok)) {
      const j = selected(st, tok.streams[st.stream].ids.length);
      const id = idAt(tok, st.stream, j);
      const readout = h(
        "p",
        { class: "id-readout" },
        h("span", { class: "id-piece" }, `“${piece(d, tok.vocab[id])}”`),
        h("span", { class: "id-arrow", "aria-hidden": "true" }, "→"),
        h("span", { class: "id-num" }, `id ${id}`),
        h("span", { class: "id-of" }, `of ${tok.vocab_size}`),
      );
      const list = h("ol", { class: "vocab-list", start: 0 });
      let pickedRow: HTMLElement | null = null;
      tok.vocab.forEach((v, i) => {
        const li = h(
          "li",
          { class: i === id ? "is-picked" : "", "aria-current": i === id ? "true" : undefined },
          h("span", { class: "vocab-id" }, String(i)),
          h("span", { class: "vocab-piece" }, piece(d, v)),
        );
        if (i === id) pickedRow = li;
        list.append(li);
      });
      const box = h("div", { class: "vocab-scroll" }, list);
      first.replaceChildren(
        readout,
        h(
          "p",
          { class: "panel-note" },
          `The id is this ${noun}'s place in the vocabulary — a name, not a size. ` +
            `Nothing about id ${id} is larger than id ${id === 0 ? 1 : 0}, and `,
          h("code", { class: "piece-inline" }, piece(d, tok.vocab[id])),
          ` is not ${id} of anything: the number is simply which row to go and look in.`,
        ),
        h("p", { class: "panel-sub" }, `The whole vocabulary, ${tok.vocab_size} entries:`),
        box,
        orderNote(tok, d),
      );
      // after the panel is in the document, which on the first render it is not
      // yet; instant, as the Act's other jumps are — nothing here animates
      const target = pickedRow as HTMLElement | null;
      if (target) queueMicrotask(() => (box.scrollTop = Math.max(0, target.offsetTop - box.clientHeight / 2)));
    } else {
      const j = selected(st, tok.n_tokens);
      const f = featuresAt(tok, st.stream, j);
      first.replaceChildren(
        h(
          "p",
          { class: "id-readout" },
          h("span", { class: "id-piece" }, `${noun} ${j + 1}`),
          h("span", { class: "id-arrow", "aria-hidden": "true" }, "→"),
          h("span", { class: "id-num" }, `${tok.n_features} numbers`),
          h("span", { class: "id-of" }, "no id"),
        ),
        h(
          "p",
          { class: "panel-note" },
          `There is no vocabulary here and so no id: this ${noun} has never been seen before and never will be again. ` +
            `What it has instead is ${tok.n_features} ${d.kind === "audio" ? "measurements of itself" : "pixel values"}.`,
        ),
        featureView(tok, f, d),
      );
    }
  };

  /** Whether neighbouring ids mean related tokens — measured, not asserted. */
  const orderNote = (tok: VocabTokenization, d: Domain): HTMLElement => {
    const group = firstGroup(tok);
    const adj = group ? idAdjacency(tok, group) : null;
    if (!adj || !adj.pairs) return h("p", { class: "panel-note", hidden: true });
    const got = (100 * adj.same) / adj.pairs;
    const want = 100 * adj.chance;
    const noun = GROUP_NOUN[adj.group] ?? adj.group;
    const clustered = got > want + 1;
    return h(
      "p",
      { class: "panel-note" },
      `This vocabulary was not shuffled: two ${plural(tokenNoun(d, tok.name))} with neighbouring ids share ${article(noun)} ${noun} ` +
        `${got.toFixed(0)}% of the time, against ${want.toFixed(0)}% for an order chosen at random. ` +
        (clustered
          ? "So the order does carry something — and the network never sees it. The next panel shows why."
          : "The order carries nothing, which is the usual case."),
    );
  };

  /** The measurements a window carries: named bars, or the pixels themselves. */
  const featureView = (tok: WindowTokenization, f: Vector, d: Domain): HTMLElement => {
    // audio's measurements have names worth reading; image's *are* the pixels,
    // so they are shown as the patch rather than as sixty-four named bars
    if (d.kind !== "image") {
      return h(
        "ul",
        { class: "feature-list" },
        ...f.map((v, i) =>
          h(
            "li",
            {},
            h("span", { class: "feature-name" }, tok.feature_names[i]),
            h("span", { class: "feature-bar", style: `--mag:${(Math.abs(v) / (Math.max(...f.map(Math.abs)) || 1)).toFixed(3)}` }),
            h("span", { class: "feature-value" }, fmt(v, 3)),
          ),
        ),
      );
    }
    // the measurements *are* the pixels, so show them as the patch they are
    const side = Math.round(Math.sqrt(tok.n_features));
    const peak = Math.max(...f.map(Math.abs)) || 1;
    const grid = h("div", { class: "feature-grid", style: `--side:${side}` });
    f.forEach((v, i) =>
      grid.append(
        h("span", {
          class: "feature-px",
          style: `--mag:${(Math.abs(v) / peak).toFixed(3)}`,
          title: `${tok.feature_names[i]}: ${fmt(v, 3)}`,
        }),
      ),
    );
    return h(
      "div",
      {},
      grid,
      // the sky field draws bright pixels bright; this draws large numbers dark,
      // because here they are numbers, so the inversion has to be said
      h(
        "p",
        { class: "panel-sub" },
        `${side} × ${side} = ${tok.n_features} pixels, laid out as the ${tokenNoun(d, tok.name)} itself. ` +
          "Darker is a larger value, so a bright star reads here as a dark cell.",
      ),
    );
  };

  // ---- panel 2: what one-hot says, or how far apart windows are -----------

  const buildOneHot = (st: State, d: Domain, tok: Tokenization): void => {
    const dim = pickD(isVocab(tok) ? Object.keys(tok.embedding?.trained ?? {}) : Object.keys(tok.pca));
    if (isVocab(tok)) {
      const j = selected(st, tok.streams[st.stream].ids.length);
      const id = idAt(tok, st.stream, j);
      const V = tok.vocab_size;
      const row = h("div", { class: "onehot-row", style: `--cells:${V}`, role: "img", "aria-label": `A row of ${V} numbers: a 1 at position ${id}, zeros elsewhere.` });
      for (let i = 0; i < V; i++) row.append(h("span", { class: i === id ? "cell-on" : "cell-off" }));
      const ids = sampleTokens(tok, st.stream, j);
      const names = ids.map((i) => piece(d, tok.vocab[i]));
      const hot = oneHotDistances(ids, V);
      const off = offDiagonal(hot);
      const flat = spread(off);
      const E = table(tok, dim);
      const parts: (HTMLElement | null)[] = [
        h("p", { class: "panel-note" }, `The whole of what id ${id} says, written out: ${V} numbers, a single 1 and ${V - 1} zeros.`),
        row,
        h(
          "p",
          { class: "onehot-caption" },
          h("span", {}, "0"),
          h("span", {}, `position ${id} is the 1`),
          h("span", {}, String(V - 1)),
        ),
        distanceTable(hot, names, `Distance between these one-hot rows`),
        h(
          "p",
          { class: "panel-note" },
          flat < 1e-9
            ? `Every one of these ${off.length} distances is the same number, ${fmt(off[0], 3)} — which is √2 = ${fmt(Math.SQRT2, 3)}. ` +
              "One-hot puts every pair of distinct tokens exactly as far apart as every other pair. It cannot say that two tokens are alike, because it says nothing at all."
            : `These distances differ by ${fmt(flat, 4)}, which they should not: with one-hot every pair is √2 apart. This is a bug.`,
        ),
      ];
      if (E) {
        const rows = rowDistances(E, ids);
        const vals = offDiagonal(rows);
        const near = Math.min(...vals);
        const far = Math.max(...vals);
        parts.push(
          distanceTable(rows, names, `Distance between the same tokens' rows of the table, at d = ${dim}`),
          h(
            "p",
            { class: "panel-note" },
            `The same tokens, once each is a row of the learned table: now the closest pair is ${fmt(near, 3)} apart and the furthest ${fmt(far, 3)} — ` +
              `a spread of ${fmt(far - near, 3)}, where one-hot's was ${fmt(flat, 3)}. That spread is the whole of what the table adds.`,
          ),
        );
      } else {
        parts.push(h("p", { class: "panel-note" }, "No table was trained for this cut, so there is nothing to compare this against here — the third panel says which cuts have one."));
      }
      second.replaceChildren(...(parts.filter(Boolean) as HTMLElement[]));
    } else {
      const pca = pcaAt(tok, dim);
      const j = selected(st, tok.n_tokens);
      const noun = tokenNoun(d, st.cut);
      if (!pca) {
        second.replaceChildren(h("p", { class: "panel-note" }, "This cut ships no projection."));
        return;
      }
      const idx = sampleWindows(tok, j);
      const names = idx.map((k) => `${noun[0].toUpperCase()}${k + 1}`);
      const m = windowDistances(pca, tok, st.stream, idx);
      const vals = offDiagonal(m);
      const near = Math.min(...vals);
      const far = Math.max(...vals);
      second.replaceChildren(
        h(
          "p",
          { class: "panel-note" },
          `There is no one-hot row to show: a ${noun} has no id to turn into one. Two ${plural(noun)} can simply be near each other, ` +
            "and how near is measured from what they carry rather than decreed in advance.",
        ),
        distanceTable(m, names, `Distance between these ${plural(noun)}' vectors, at d = ${dim}`),
        h(
          "p",
          { class: "panel-note" },
          `The closest pair here is ${fmt(near, 3)} apart and the furthest ${fmt(far, 3)}: a spread of ${fmt(far - near, 3)}. ` +
            `Had these been one-hot ids instead, every pair would have been exactly √2 = ${fmt(Math.SQRT2, 3)} apart, and the nearest pair ` +
            "would have been no nearer than the furthest.",
        ),
        h("p", { class: "panel-sub" }, `${names.join(", ")} are ${plural(noun)} of this stream, the selected one first.`),
      );
    }
  };

  // ---- panel 3: the lookup, or the projection -----------------------------

  const buildTable = (st: State, d: Domain, tok: Tokenization): void => {
    if (isVocab(tok)) {
      const dim = pickD(Object.keys(tok.embedding?.trained ?? {}));
      const E = table(tok, dim);
      if (!E) {
        const options = tabled(d);
        const buttons = options.map((t) => {
          const b = h("button", { type: "button", class: "cut-switch" }, t.title);
          b.addEventListener("click", () => store.set({ cut: t.name }));
          return b;
        });
        third.replaceChildren(
          h(
            "p",
            { class: "panel-note" },
            `No table was trained for ${tok.title}. The pipeline trains one only where there was something for it to recover, ` +
              "which is what Act 3 is about. The cuts of this stream that ship one:",
          ),
          h("div", { class: "cut-switches" }, ...buttons),
          h(
            "p",
            { class: "panel-note" },
            "The first two panels still hold for this cut: it has ids, and its one-hot rows are as equidistant as any other's. " +
              "Only the last step — the row of numbers — needs something learned.",
          ),
        );
        return;
      }
      const j = selected(st, tok.streams[st.stream].ids.length);
      const id = idAt(tok, st.stream, j);
      const noun = tokenNoun(d, st.cut);
      const check = lookupCheck(E, id);
      const { rows, cols } = extent(E);
      const map = heatmap(E, id, `id ${id}`, "row");
      third.replaceChildren(
        tex(String.raw`x = \mathrm{onehot}(i)\,E`, true),
        h(
          "p",
          { class: "panel-note" },
          `E is ${rows} × ${cols} = ${rows * cols} numbers, one row per vocabulary entry. ` +
            `Multiplying a one-hot row by it adds up every row weighted by 0 except one — so the product *is* row ${id}. ` +
            "A matrix product and a table lookup, written two ways.",
        ),
        map,
        h("p", { class: "panel-sub" }, `Darker is larger; a hatched cell is negative. Row ${id} is this ${noun}'s.`),
        barRow(check.product, `The ${cols} numbers of row ${id}`),
        h(
          "p",
          { class: "panel-note" },
          check.maxDiff === 0
            ? `x = onehot(${id})·E and row ${id} of E agree in every one of the ${cols} numbers, exactly — computed both ways, here, just now.`
            : `The product and the row differ by up to ${fmt(check.maxDiff, 9)}, which they should not. This is a bug.`,
        ),
        h(
          "p",
          { class: "panel-sub" },
          `Shown at d = ${dim}, one of ${Object.keys(tok.embedding!.trained).length} stops the pipeline trained; Act 3 lets you change it.`,
        ),
      );
    } else {
      const dim = pickD(Object.keys(tok.pca));
      const pca = pcaAt(tok, dim);
      if (!pca) {
        third.replaceChildren(h("p", { class: "panel-note" }, "This cut ships no projection."));
        return;
      }
      const j = selected(st, tok.n_tokens);
      const noun = tokenNoun(d, st.cut);
      const f = featuresAt(tok, st.stream, j);
      const z = standardized(pca, f);
      const x = projected(pca, f);
      const W = extent(pca.components);
      const map = heatmap(pca.components, null, "", "measurement");
      third.replaceChildren(
        tex(String.raw`x = \frac{f - \mu}{\sigma}\, W`, true),
        h(
          "p",
          { class: "panel-note" },
          `There is no table to look a row up in: nothing here was learned from a vocabulary, because there is no vocabulary. ` +
            `Instead the ${tok.n_features} measurements are put on a common scale — each one's corpus mean taken out and divided by its corpus spread — ` +
            `and then projected onto ${W.cols} directions fitted once over the whole corpus.`,
        ),
        h("p", { class: "panel-sub" }, `W is ${W.rows} × ${W.cols} = ${W.rows * W.cols} numbers, one row per measurement:`),
        map,
        h("p", { class: "panel-sub" }, `The standardised measurements of ${noun} ${j + 1}, largest first in size: ${topOf(z, tok.feature_names, 3)}.`),
        barRow(x, `The ${W.cols} numbers of this ${noun}'s vector`),
        h(
          "p",
          { class: "panel-note" },
          `${tok.n_features} numbers in, ${W.cols} out. ` +
            (tok.n_features > W.cols
              ? `That is a ${(tok.n_features / W.cols).toFixed(tok.n_features % W.cols ? 1 : 0)}-fold reduction, and what it keeps is the directions the corpus varies most along. `
              : `Nothing is thrown away at this d: the projection only rewrites the same ${W.cols} measurements along the corpus's own axes, the one it varies most along first. At a smaller d it would discard as well as rewrite. `) +
            `Either way it is the same ${W.cols} numbers for every ${noun}, of every length. The other route ends in exactly this shape of vector — ` +
            "which is why the attention explorer that comes next does not need to know which of the two it was given.",
        ),
        h("p", { class: "panel-sub" }, `Shown at d = ${dim}, one of ${Object.keys(tok.pca).length} stops the pipeline fitted; Act 3 lets you change it.`),
      );
    }
  };

  /** The k largest-in-size entries of a vector, named. */
  const topOf = (v: Vector, names: string[], k: number): string =>
    v
      .map((t, i) => ({ t, i }))
      .sort((a, b) => Math.abs(b.t) - Math.abs(a.t))
      .slice(0, k)
      .map(({ t, i }) => `${names[i]} ${fmt(t, 2)}`)
      .join(", ");

  const render = (st: State) => {
    if (st.act !== 2) return;
    const d = dom(st);
    const tok = tokenization(d, st.cut);
    const titles = isVocab(tok) ? TITLES.vocab : TITLES.window;
    [first, second, third].forEach((body, i) => setPanelTitle(body, titles[i]));
    buildIds(st, d, tok);
    buildOneHot(st, d, tok);
    buildTable(st, d, tok);
  };
  store.subscribe(render);
  render(store.get());
}
