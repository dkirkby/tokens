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
import { em, fmt, h } from "./dom";
import { barRow, heatmap, SHADE_NOTE } from "./matrix";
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

function tex(src: string, display = false): HTMLElement {
  const el = h("span", { class: display ? "tex-block" : "tex" });
  katex.render(src, el, { ...KATEX_OPTS, displayMode: display });
  return el;
}

/** "a" or "an", so a computed noun can be dropped into a sentence. */
function article(noun: string): string {
  return /^[aeiou]/i.test(noun) ? "an" : "a";
}

/** A square distance matrix with its values, and its row and column names.
 *  Names are clipped to fit — six of them must share a narrow panel — with the
 *  whole of each kept in a tooltip. */
function distanceTable(m: Matrix, names: string[], caption: string): HTMLElement {
  // the first is always the selected token (sampleTokens, sampleWindows)
  const mark = (i: number) => (i === 0 ? "is-picked" : undefined);
  const short = (n: string) => (n.length > 7 ? `${n.slice(0, 6)}…` : n);
  const head = h(
    "tr",
    {},
    h("th", { scope: "col" }, ""),
    ...names.map((n, i) => h("th", { scope: "col", class: mark(i), title: n }, short(n))),
  );
  const body = m.map((row, i) =>
    h(
      "tr",
      {},
      h("th", { scope: "row", class: mark(i), title: names[i] }, short(names[i])),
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
        ...choiceNote(tok, d, noun),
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

  /** Why sound is described and sky is not: a choice someone made, so the page
   *  owns up to it. The claim about sliding is held by tests/test_stage8.py. */
  const choiceNote = (tok: WindowTokenization, d: Domain, noun: string): HTMLElement[] =>
    d.kind === "audio"
      ? [
          h(
            "p",
            { class: "panel-note" },
            ...em(
              `*Why not the raw sound?* It could have been: the ${tok.size} samples of this ${noun} are numbers too. ` +
                "But slide the clip by a thousandth of a second and nearly every sample changes, while the pitch, the overtones and the loudness hardly move. " +
                `So each ${noun} is described first, by ${tok.n_features} numbers that someone chose.`,
            ),
          ),
          h("p", { class: "panel-sub" }, "The image route makes the other choice, and uses its pixels directly."),
        ]
      : [
          h(
            "p",
            { class: "panel-note" },
            ...em(
              `*Why not describe it first, as audio does?* It could have been: total brightness, centre, width and elongation would be a few numbers instead of ${tok.n_features}. ` +
                `Here the pixels are used directly, only stretched so that faint and bright sources both show, and the projection is left to find what matters. ` +
                "Either choice is legitimate, and it is made before anything is learned.",
            ),
          ),
        ];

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
      // the sky field always draws bright pixels bright; this shades numbers, so in
      // the light theme a bright star is dark here, and the shading has to be said
      h(
        "p",
        { class: "panel-sub" },
        `${side} × ${side} = ${tok.n_features} pixels, laid out as the ${tokenNoun(d, tok.name)} itself. ` +
          "The more a cell stands out, the larger its number, so a bright star is the cell that stands out most.",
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
          ...em(
            `E is ${rows} × ${cols} = ${rows * cols} numbers, one row per vocabulary entry. ` +
              `Multiplying a one-hot row by it adds up every row weighted by 0 except one — so the product *is* row ${id}. ` +
              "A matrix product and a table lookup, written two ways.",
          ),
        ),
        map,
        h("p", { class: "panel-sub" }, `${SHADE_NOTE} Row ${id} is this ${noun}'s.`),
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
