// Act 3 — what the embedding learns (PLAN.md §5.4).
//
// Three panels beside the shared strip and two cards under them. The table is
// the student's: load it pre-trained or random, edit a cell, take a gradient
// step, change d. The map, the neighbours and the purity are all recomputed
// from whatever it currently holds, so the Act's claim — that tokens which keep
// the same company end up near each other — is something a student can break on
// purpose and watch fail.
//
// The working table is kept per domain, per cut and per d, for the session: a
// different d is a different table, so it cannot carry edits across, but coming
// back to one you edited returns what you left.
//
// The continuous domains take the other route. Nothing there is learned — a PCA
// is fitted once over the corpus and that is that — and there are no groups to
// recover, so those panels show the projection, the windows' own map and their
// nearest neighbours, and say plainly that there is nothing to train.
//
// Colour follows PLAN §6: two hues at most, blue for the selected token's group
// and orange for the one group that intrudes on its neighbourhood, X slate for
// everything else. Every hue is also a shape and is named in the legend, so it
// is never the only signal.

import { featuresAt, pcaAt } from "../model/act2";
import {
  agreement,
  CURVE_FLOOR,
  curveShare,
  describeProvenance,
  editCell,
  frameProof,
  groupSize,
  hasLearned,
  isScored,
  rowAgreement,
  judge,
  neighbourhood,
  pretrained,
  randomStart,
  restore,
  step,
  stops,
  tokenMap,
  type Agreement,
  type Judgement,
  type Neighbourhood,
  type TokenMap,
  type Working,
} from "../model/act3";
import { project } from "../model/embed";
import { isVocab, tokenization } from "../model/snapshot";
import type { Domain, Groups, Matrix, Tokenization, VocabTokenization, WindowTokenization } from "../model/types";
import type { DomainId, State, Store } from "../state";
import { em, fmt, h, s } from "./dom";
import { heatmap, SHADE_NOTE } from "./matrix";
import { plural, tokenNoun, TRUTH_LABEL } from "./tokens/names";

const MAP_W = 300;
const MAP_H = 230;
const MAP_PAD = 16;
const NEIGHBOURS = 6;

/** What a group of tokens is called, in a sentence. */
const GROUP_NOUN: Record<string, string> = {
  category: "sense category",
  triple: "cue word",
  amino: "amino acid",
};

/** The claim the frame card makes, per domain. Only a domain that has one gets
 *  the card: comparing text's two cuts is interesting, but it is not a proof
 *  about reading frames, and labelling it one would be a lie. */
const FRAME_CLAIM: Partial<Record<DomainId, { title: string; lead: string }>> = {
  dna: {
    title: "The reading frame",
    lead:
      "Act 1 could not tell these three apart: each cuts the same bases into the same number of pieces, and each rebuilds the stream exactly. " +
      "Here is what separates them — and nothing in training was told which frame was which.",
  },
};

export function mountAct3(bodies: HTMLElement[], cards: HTMLElement, store: Store, domains: Map<string, Domain>): void {
  const [tablePanel, mapPanel, nearPanel] = bodies;
  const dom = (st: State) => domains.get(st.domain)!;

  // view state: not in the hash, as ../attention keeps its drag out of it
  const dimOf = new Map<string, number>();
  const tables = new Map<string, Working>();
  let rate = 0.03;
  let lastStep: { before: number; after: number; lr: number } | null = null;

  const key = (st: State, d: number) => `${st.domain}/${st.cut}/${d}`;

  /** The d on screen for this cut: its middle stop until the student moves it. */
  const dim = (st: State, tok: Tokenization): number => {
    const all = stops(tok);
    if (!all.length) return 0;
    const chosen = dimOf.get(`${st.domain}/${st.cut}`);
    return chosen && all.includes(chosen) ? chosen : all[Math.floor(all.length / 2)];
  };

  /** The working table for this cut and d, pre-trained the first time it is asked for. */
  const working = (st: State, tok: VocabTokenization, d: number): Working | null => {
    const k = key(st, d);
    const had = tables.get(k);
    if (had) return had;
    const fresh = pretrained(tok, d);
    if (fresh) tables.set(k, fresh);
    return fresh;
  };

  const put = (st: State, d: number, w: Working) => {
    tables.set(key(st, d), w);
    render(store.get());
  };

  // ---- controls ------------------------------------------------------------

  const dControl = (st: State, tok: Tokenization, d: number): HTMLElement => {
    const all = stops(tok);
    const buttons = all.map((v) => {
      const b = h("button", { type: "button", class: "seg", "aria-pressed": String(v === d) }, String(v));
      b.addEventListener("click", () => {
        dimOf.set(`${st.domain}/${st.cut}`, v);
        lastStep = null;
        render(store.get());
      });
      return b;
    });
    return h(
      "div",
      { class: "d-row" },
      h("span", { class: "control-label" }, "d"),
      h("div", { class: "seg-group", role: "group", "aria-label": "Embedding dimension" }, ...buttons),
    );
  };

  // ---- panel 1: the table --------------------------------------------------

  const buildTable = (st: State, d: Domain, tok: Tokenization): void => {
    const dimension = dim(st, tok);
    if (!isVocab(tok)) return buildProjection(st, d, tok as WindowTokenization, dimension);
    const w = working(st, tok, dimension);
    if (!w) return buildNoTable(d, tok);

    const noun = tokenNoun(d, st.cut);
    const i = selectedId(st, tok);
    const [rows, cols] = [w.V.length, w.V[0].length];

    const load = (make: () => Working | null) => {
      const next = make();
      if (next) put(st, dimension, next);
    };
    const pre = h("button", { type: "button" }, "Load pre-trained");
    const rnd = h("button", { type: "button" }, `Load random (seed ${tok.embedding!.random_seed})`);
    const back = h("button", { type: "button" }, "Restore");
    pre.addEventListener("click", () => load(() => pretrained(tok, dimension)));
    rnd.addEventListener("click", () => load(() => randomStart(tok, dimension)));
    back.addEventListener("click", () => load(() => restore(w)));
    back.disabled = w.prov === w.origin.prov && w.V.every((r, k) => r.every((v, j) => v === w.origin.V[k][j]));

    // one step, at one of three rates, with the loss before and after as
    // numbers: ../nnintro's rule, and no curve
    const rates = (d.learning_rates ?? [rate]).map((lr) => {
      const b = h("button", { type: "button", class: "seg", "aria-pressed": String(lr === rate) }, String(lr));
      b.addEventListener("click", () => {
        rate = lr;
        render(store.get());
      });
      return b;
    });
    const go = h("button", { type: "button", class: "step-go" }, "Step");
    go.addEventListener("click", () => {
      if (!tok.step) return;
      const r = step(w, tok.step, rate);
      lastStep = { before: r.before, after: r.after, lr: rate };
      put(st, dimension, r.working);
    });
    go.disabled = !tok.step;

    const editors = Array.from({ length: cols }, (_, j) => {
      const input = h("input", {
        type: "number",
        step: "0.01",
        class: "cell-input",
        value: w.V[i][j].toFixed(3),
        "aria-label": `Dimension ${j + 1} of ${noun} ${i}`,
      }) as HTMLInputElement;
      input.addEventListener("change", () => {
        const v = Number(input.value);
        if (Number.isFinite(v)) put(st, dimension, editCell(w, i, j, v));
      });
      return input;
    });

    tablePanel.replaceChildren(
      h("div", { class: "table-controls" }, pre, rnd, back),
      dControl(st, tok, dimension),
      h(
        "p",
        { class: "provenance" },
        h("span", { class: "padlock", "aria-hidden": "true" }, "🔒︎"),
        ` E: ${rows} × ${cols} = ${rows * cols} numbers — ${describeProvenance(w.prov)}.`,
      ),
      heatmap(w.V, i, `id ${i}`, "row"),
      h(
        "p",
        { class: "panel-sub" },
        `${SHADE_NOTE} Row ${i} is `,
        h("code", { class: "piece-inline" }, piece(d, tok.vocab[i])),
        ".",
      ),
      h("p", { class: "panel-sub" }, `Row ${i}, editable — change a number and watch the map and the neighbours move:`),
      h("div", { class: "cell-row" }, ...editors),
      h(
        "div",
        { class: "step-row" },
        h("span", { class: "control-label" }, "rate"),
        h("div", { class: "seg-group", role: "group", "aria-label": "Learning rate" }, ...rates),
        go,
      ),
      h(
        "p",
        { class: "panel-note", "aria-live": "polite" },
        lastStep
          ? `One step at ${lastStep.lr}: the loss on the fixed batch of ${tok.step!.center.length} pairs went ` +
            `${fmt(lastStep.before, 4)} → ${fmt(lastStep.after, 4)}` +
            (lastStep.after < lastStep.before ? "." : " — it went up, which is what too large a rate does.")
          : `Step takes one full-batch gradient step on a fixed batch of ${tok.step?.center.length ?? 0} (centre, context) pairs, ` +
            "and moves both this table and skip-gram's output table. One step at a time, no curve.",
      ),
    );
  };

  const buildNoTable = (d: Domain, tok: VocabTokenization): void => {
    const options = d.tokenizations.filter((t): t is VocabTokenization => isVocab(t) && !t.same_as && !!t.embedding);
    const buttons = options.map((t) => {
      const b = h("button", { type: "button", class: "cut-switch" }, t.title);
      b.addEventListener("click", () => store.set({ cut: t.name }));
      return b;
    });
    tablePanel.replaceChildren(
      h(
        "p",
        { class: "panel-note" },
        `No table was trained for ${tok.title}, so there is nothing here to load, step or judge. The cuts of this stream that ship one:`,
      ),
      h("div", { class: "cut-switches" }, ...buttons),
    );
    mapPanel.replaceChildren(h("p", { class: "panel-note" }, "Without a table there is nowhere to put these tokens."));
    nearPanel.replaceChildren(
      h(
        "p",
        { class: "panel-note" },
        "And no neighbours to find: every pair of ids is equidistant, as Act 2 showed, so the nearest token to any token is whichever one happens to come first.",
      ),
    );
  };

  /** The continuous route: a projection, not a table, and nothing learned. */
  const buildProjection = (st: State, d: Domain, tok: WindowTokenization, dimension: number): void => {
    const pca = pcaAt(tok, dimension);
    if (!pca) return;
    const noun = tokenNoun(d, st.cut);
    tablePanel.replaceChildren(
      dControl(st, tok, dimension),
      h(
        "p",
        { class: "provenance" },
        h("span", { class: "padlock", "aria-hidden": "true" }, "🔒︎"),
        ` W: ${pca.components.length} × ${pca.components[0].length} = ${pca.components.length * pca.components[0].length} numbers — fitted once over the corpus, not learned.`,
      ),
      heatmap(pca.components, null, "", "measurement"),
      h(
        "p",
        { class: "panel-note" },
        `There is nothing to load, edit or step here. A ${noun} has no id and no row of its own: it is projected, the same way every time, ` +
          "by a matrix that was decided before any of these streams existed. Gradient descent never saw this domain.",
      ),
      h(
        "p",
        { class: "panel-note" },
        ...em(
          "That is the difference the two routes really make. A vocabulary has to be *told* what its tokens mean, by training; " +
            "measurements already carry it, which is why the map beside this one needs no learning to be worth looking at.",
        ),
      ),
    );
  };

  // ---- what the map and the neighbours share --------------------------------

  /**
   * Everything the map and the neighbours both need, computed once.
   *
   * They must agree: if the panel says every neighbour shares the group and
   * the map highlights an intruder, one of them is answering a question the
   * student did not ask. So the neighbourhood is computed here, at one k, and
   * both read it.
   */
  interface Scene {
    V: Matrix;
    groupKey: string | null;
    groups: Groups | null;
    picked: number;
    /** The few shown in the list. */
    near: Neighbourhood;
    /** As many as purity counts for this token — a group's size less itself —
     *  which is the neighbourhood the score and the map's intruder are about. */
    full: Neighbourhood;
    fullSize: number;
    name: (i: number) => string;
    /** Whether the table on screen has learned the groups at all: measured, so
     *  that what the map suggests trying next matches what is loaded. */
    scattered: boolean;
    pretrained: boolean;
  }

  const scene = (st: State, d: Domain, tok: Tokenization, dimension: number): Scene | null => {
    const vocab = isVocab(tok);
    const w = vocab ? working(st, tok, dimension) : null;
    if (vocab && !w) return null;
    const pca = vocab ? null : pcaAt(tok, dimension);
    if (!vocab && !pca) return null;
    const win = tok as WindowTokenization;
    const V: Matrix = w ? w.V : project(pca!, Array.from({ length: win.n_tokens }, (_, j) => featuresAt(win, st.stream, j)));
    const groupKey = vocab ? firstGroup(tok) : null;
    const groups = groupKey ? (tok as VocabTokenization).groups![groupKey] : null;
    const picked = vocab ? selectedId(st, tok as VocabTokenization) : selectedWindow(st, win);
    // purity counts a group's size less itself; the list shows at most six of
    // them, but the score and the map's intruder are about all of them
    const partners = groups && isScored(groups.labels, picked) ? groupSize(groups.labels, groups.labels[picked]) - 1 : 0;
    const fullSize = partners || NEIGHBOURS;
    const full = neighbourhood(V, groups?.labels ?? null, picked, fullSize);
    const near = { ...full, rows: full.rows.slice(0, NEIGHBOURS) };
    const name = (i: number) =>
      vocab ? piece(d, (tok as VocabTokenization).vocab[i]) : `${tokenNoun(d, st.cut)} ${i + 1}`;
    const scored = groupKey ? judge(tok as VocabTokenization, groupKey, V, dimension) : null;
    const scattered = !!scored && !hasLearned(scored);
    return { V, groupKey, groups, picked, near, full, fullSize, name, scattered, pretrained: w?.prov.kind === "pretrained" };
  };

  // ---- panel 2: the map ----------------------------------------------------

  const buildMap = (st: State, d: Domain, tok: Tokenization, sc: Scene): void => {
    const dimension = dim(st, tok);
    const { V, groupKey, groups, picked, full, name } = sc;
    const map = tokenMap(V, groups?.labels ?? null);
    const mine = full.label;
    const other = full.intruder;

    const xs = map.points.map((p) => p.x);
    const ys = map.points.map((p) => p.y);
    const spanX = Math.max(...xs) - Math.min(...xs) || 1;
    const spanY = Math.max(...ys) - Math.min(...ys) || 1;
    const px = (v: number) => MAP_PAD + ((v - Math.min(...xs)) / spanX) * (MAP_W - 2 * MAP_PAD);
    const py = (v: number) => MAP_H - MAP_PAD - ((v - Math.min(...ys)) / spanY) * (MAP_H - 2 * MAP_PAD);
    const svg = s("svg", {
      class: "token-map",
      viewBox: `0 0 ${MAP_W} ${MAP_H}`,
      role: "img",
      "aria-label": `${map.points.length} tokens in two dimensions; “${name(picked)}” is marked.`,
    });
    // the rest first, so the two highlighted groups and the selection sit on top
    const order = [...map.points].sort((a, b) => rank(a.label, mine, other) - rank(b.label, mine, other));
    for (const p of order) {
      const role = p.label >= 0 && p.label === mine ? "mine" : p.label >= 0 && p.label === other ? "other" : "rest";
      const title = s("title", {}, groups && p.label >= 0 ? `${name(p.index)} — ${groups.names[p.label]}` : name(p.index));
      // shape as well as hue, so the map survives being printed or colour-blind
      svg.append(
        role === "other"
          ? s("rect", { class: "pt pt-other", x: px(p.x) - 3.1, y: py(p.y) - 3.1, width: 6.2, height: 6.2 }, title)
          : s("circle", { class: `pt pt-${role}`, cx: px(p.x), cy: py(p.y), r: role === "mine" ? 4 : 2.8 }, title),
      );
    }
    const me = map.points[picked];
    svg.append(
      s("circle", { class: "pt-selected", cx: px(me.x), cy: py(me.y), r: 7 }),
      s("text", { class: "pt-label", x: px(me.x) + 10, y: py(me.y) + 3.5 }, name(picked)),
    );

    const legend = h(
      "ul",
      { class: "map-legend" },
      legendItem("selected", `${name(picked)} — the selected ${tokenNoun(d, st.cut)}`),
      groups && mine >= 0 ? legendItem("mine", `${groups.names[mine]} — this ${tokenNoun(d, st.cut)}'s ${GROUP_NOUN[groupKey!] ?? groupKey}`) : null,
      groups && other !== null ? legendItem(
            "other",
            // a token with no group of its own has no "one that is not"
            `${groups.names[other]} — ${mine >= 0 ? "the nearest one that is not" : `the nearest ${GROUP_NOUN[groupKey!] ?? groupKey} to it`}`,
          ) : null,
      legendItem("rest", groups ? "every other token" : `the other ${plural(tokenNoun(d, st.cut))} of this stream`),
    );

    mapPanel.replaceChildren(
      svg,
      legend,
      h(
        "p",
        { class: "panel-note" },
        ...em(
          map.exact
            ? `Exact: at d = ${dimension} these two numbers *are* the embedding, so nothing has been projected away.`
            : `A projection: the first two principal components of ${V[0].length} dimensions, keeping ${(100 * map.variance).toFixed(1)}% of the variance. ` +
              `Tokens that look close here may be further apart than they seem; the neighbours beside this use all ${V[0].length}.`,
        ),
      ),
      ...curveNote(map, isVocab(tok), d, st),
      groups
        ? h(
            "p",
            { class: "panel-note" },
            ...em(
              `Nothing in training was told these ${plural(GROUP_NOUN[groupKey!] ?? groupKey!)}. ` +
              // what to try next depends on what is loaded, so it is read off
              // the table rather than assumed
              (!sc.scattered
                ? "Load the random table and watch the colours mix; load this one back and they gather again."
                : sc.pretrained
                  ? // the table is the trained one and it still has not found them,
                    // which is the frame lesson rather than something to fix
                    "This *is* the trained table, and the colours are still mixed: there was nothing in this cut for it to find."
                    : "This table has not learned them: the colours are mixed. Load the pre-trained one and they gather."),
            ),
          )
        : h(
            "p",
            { class: "panel-note" },
            `These ${plural(tokenNoun(d, st.cut))} have no groups to recover, because nothing here was learned. ` +
              "They are where the corpus's own two biggest directions put them, and that is already enough for near to mean something.",
          ),
    );
  };

  /** At d = 2, why the points are strung along a curve, or why they are not. */
  const curveNote = (map: TokenMap, vocab: boolean, d: Domain, st: State): HTMLElement[] => {
    if (!map.exact) return [];
    if (!vocab)
      return [h(
        "p",
        { class: "panel-note" },
        `At d = 2 the trained tables of text and DNA string their tokens along a curve. Nothing here was trained, so nothing holds these ${plural(tokenNoun(d, st.cut))} to one.`,
      )];
    if (curveShare(map.points) < CURVE_FLOOR) return [];
    return [h(
      "p",
      { class: "panel-note" },
      ...em(
        "*Why a curve?* Training adjusts each token's row until its scores against all possible neighbours balance out to a fixed total. " +
          "At d = 2 that is one condition on two numbers, which leaves a token free to move only along a line, and the line is bent. " +
          "With more dimensions the same single condition leaves far more freedom, and the curve is gone. So the curve says nothing about what the tokens mean; where along it a token sits can.",
      ),
    )];
  };

  const legendItem = (role: string, text: string): HTMLElement =>
    h("li", {}, h("span", { class: `swatch swatch-${role}`, "aria-hidden": "true" }), text);

  const rank = (label: number, mine: number, other: number | null): number =>
    label >= 0 && label === mine ? 2 : other !== null && label === other ? 1 : 0;

  // ---- panel 3: neighbours and purity --------------------------------------

  const buildNeighbours = (st: State, d: Domain, tok: Tokenization, sc: Scene): void => {
    const dimension = dim(st, tok);
    const noun = tokenNoun(d, st.cut);
    const { V, groupKey, groups, picked, near, full, fullSize, name } = sc;

    const list = h(
      "ol",
      { class: "near-list" },
      ...near.rows.map((r) =>
        h(
          "li",
          // with no group of its own a token has no strangers: only the group
          // the map draws is marked
          { class: !groups ? "" : r.same ? "is-same" : near.label >= 0 || (r.label >= 0 && r.label === full.intruder) ? "is-other" : "" },
          h("span", { class: "near-name" }, name(r.index)),
          groups && r.label >= 0 ? h("span", { class: "near-group" }, groups.names[r.label]) : null,
          h("span", { class: "near-sim" }, fmt(r.similarity, 3)),
        ),
      ),
    );

    const parts: (HTMLElement | null)[] = [
      h(
        "p",
        { class: "panel-note" },
        `Nearest to `,
        h("code", { class: "piece-inline is-picked" }, name(picked)),
        groups && near.label >= 0 ? ` (${groups.names[near.label]})` : "",
        ` by cosine similarity, over all ${V[0].length} dimensions:`,
      ),
      list,
    ];

    if (groups) {
      const noun2 = GROUP_NOUN[groupKey!] ?? groupKey!;
      const wrong = full.rows.filter((r) => !r.same);
      const share = ((100 * (full.rows.length - wrong.length)) / full.rows.length).toFixed(0);
      // purity counts this token's whole group, not the handful listed, so the
      // score has to be about the whole group or it is not the score
      const lead =
        near.rows.length < fullSize
          ? `The list is the nearest ${near.rows.length}; purity counts the nearest ${fullSize}, one for each other member of its ${noun2}. `
          : "";
      const named: (HTMLElement | string)[] = [];
      wrong.slice(0, 3).forEach((r, k) => {
        if (k) named.push(", ");
        named.push(h("code", { class: "piece-inline" }, name(r.index)), ` is ${r.label >= 0 ? groups.names[r.label] : "in no group"}`);
      });
      parts.push(
        !isScored(groups.labels, picked)
          ? unscored(d, name(picked), (tok as VocabTokenization).vocab[picked], noun2, groups, picked)
          : wrong.length === 0
          ? h("p", { class: "panel-note" }, `${lead}All ${full.rows.length} of those share it: a perfect ${share}% for this token.`)
          : h(
              "p",
              { class: "panel-note" },
              `${lead}${wrong.length} of those ${fullSize} ${wrong.length === 1 ? "does" : "do"} not — `,
              ...named,
              wrong.length > 3 ? `, and ${wrong.length - 3} more` : "",
              `. ${share}% for this token, and the panel says so rather than hiding it.`,
            ),
      );
      const j = judge(tok as VocabTokenization, groupKey!, V, dimension);
      if (j) parts.push(purityTable(j, dimension, noun2, (tok as VocabTokenization).embedding!.random_seed));
    } else {
      parts.push(
        h(
          "p",
          { class: "panel-sub" },
          "There is no purity number here. Purity asks whether training found groups it was never told about, and on this route nothing was trained. " +
            `The program that made this stream does know what is in it: press “${TRUTH_LABEL[d.kind === "audio" ? "audio" : "image"]}” under the stream, ` +
            `then select one ${noun} after another and see where each kind lands on the map.`,
        ),
      );
    }
    nearPanel.replaceChildren(...(parts.filter(Boolean) as HTMLElement[]));
  };

  /** A token in no group, or alone in its group, has no score: purity leaves it
   *  out, and that is not the same as a score of 0. */
  const unscored = (d: Domain, shown: string, token: string, noun: string, groups: Groups, i: number): HTMLElement => {
    const n = groups.names.length; // the ambiguous words have a sense in every category
    const label = groups.labels[i];
    const ambiguous = d.corpus?.ambiguous.includes(token.trim()) ?? false;
    return h(
      "p",
      { class: "panel-note" },
      h("code", { class: "piece-inline" }, shown),
      ...em(
        label >= 0
          ? ` is the only one with ${noun} ${groups.names[label]}, so there is no partner for it to be near, and it is not scored. ` +
              "The figures below are over the tokens that have one."
          : ambiguous
          ? ` is one of the ambiguous words: it has a sense in all ${n} categories, so there is no one category to score it against. ` +
              "It is still *one* row, the same row in every sentence, whichever sense the sentence means."
          : ` has no ${noun} of its own, so it is not scored. The figures below are over the tokens that have one.`,
      ),
    );
  };

  const purityTable = (j: Judgement, d: number, noun: string, seed: number): HTMLElement => {
    const row = (label: string, value: number | null, cls = "") =>
      h("tr", { class: cls }, h("th", { scope: "row" }, label), h("td", {}, value === null ? "—" : `${value.toFixed(1)}%`));
    return h(
      "div",
      { class: "purity-block" },
      h("p", { class: "panel-sub" }, `Purity by ${noun} at d = ${d}: of each token's nearest neighbours, the share that share its group.`),
      h(
        "table",
        { class: "purity-table" },
        h(
          "tbody",
          {},
          row("this table", j.now, "is-now"),
          row("pre-trained", j.shipped),
          row(`random, seed ${seed}`, j.random),
          row("one-hot (= chance)", j.chance),
        ),
      ),
      h(
        "p",
        { class: "panel-note" },
        hasLearned(j)
          ? `${(j.now - j.chance).toFixed(1)} points above chance. Nothing told it the ${plural(noun)}; it only ever saw which tokens keep company with which.`
          : `${(j.now - j.chance).toFixed(1)} points above chance, which is nothing: a table that has learned none of them scores about this by luck. ` +
            "That is what a table looks like before it has learned anything — or after you break it.",
      ),
      h(
        "p",
        { class: "panel-sub" },
        "One-hot is listed at chance rather than measured: with every pair equidistant, which neighbours come back is decided by how ties break, " +
          "which would measure the vocabulary's order and not the embedding.",
      ),
    );
  };

  // ---- the two cards -------------------------------------------------------

  /** Whether the agreement card shows skip-gram's table turned to match. */
  let turned = false;

  /** The two tables, a switch that turns one onto the other, and how well they
   *  agree as shown. Changed in place, so the button keeps the focus. */
  const rotationSwitch = (agree: Agreement, i: number): HTMLElement[] => {
    const left = h("div", {});
    const score = h("p", { class: "panel-note agree-score", "aria-live": "polite" });
    const options = [false, true].map((on) => {
      const b = h("button", { type: "button", class: "seg" }, on ? "Best rotation" : "As trained");
      b.addEventListener("click", () => {
        turned = on;
        show();
      });
      return b;
    });
    const show = () => {
      const table = turned ? agree.turned : agree.trained;
      options.forEach((b, k) => b.setAttribute("aria-pressed", String(turned === (k === 1))));
      left.replaceChildren(
        h("p", { class: "panel-sub" }, turned ? "skip-gram, rotated" : "skip-gram"),
        heatmap(table, i, `id ${i}`, "row"),
      );
      score.replaceChildren(
        "Average cosine between matching rows, as shown: ",
        h("strong", {}, fmt(rowAgreement(table, agree.ppmi), 3)),
        ".",
      );
    };
    show();
    return [
      h(
        "div",
        { class: "d-row" },
        h("span", { class: "control-label" }, "skip-gram table"),
        h("div", { class: "seg-group", role: "group", "aria-label": "Rotation of the skip-gram table" }, ...options),
      ),
      h("div", { class: "two-tables" }, left, h("div", {}, h("p", { class: "panel-sub" }, "PPMI + SVD"), heatmap(agree.ppmi, i, `id ${i}`, "row"))),
      score,
      h("p", { class: "panel-sub" }, `Both tables are drawn with the mean of each column taken out, which is how they are compared. ${SHADE_NOTE}`),
    ];
  };

  const buildCards = (st: State, d: Domain, tok: Tokenization): void => {
    const dimension = dim(st, tok);
    const out: HTMLElement[] = [];

    const agree = agreement(tok, dimension);
    if (agree) {
      out.push(
        h(
          "article",
          { class: "card" },
          h("h3", {}, "Two ways to the same place"),
          h(
            "p",
            { class: "panel-note" },
            `The attention explorer builds its text vectors from a co-occurrence count — PPMI, then an SVD — not by gradient descent. ` +
              "Skip-gram with negative sampling is known to factorize a shifted version of that same matrix, so the two should land in the same place up to a rotation.",
          ),
          ...rotationSwitch(agree, selectedId(st, tok as VocabTokenization)),
          h(
            "p",
            { class: "panel-note" },
            "A rotation matters because the axes of an embedding mean nothing: turn a whole table and every distance and every angle between its tokens stays the same. " +
              "So two tables can hold the same arrangement and still look nothing alike, number by number.",
          ),
          h(
            "p",
            { class: "panel-note" },
            ...em(
              `*Procrustes similarity* turns one table, or mirrors it, to match the other as well as it can, and only then compares them: the average cosine between the two rows of each token. ` +
                `At d = ${dimension} that is ${fmt(agree.procrustes, 3)}. Compared as they stand, without turning, it is ${fmt(agree.asIs, 3)}. `,
            ),
            (agree.procrustes > 0.8
                ? "They agree, as the theory says they should once there is room to."
                : "At this d there is not yet room for them to agree; raise d and watch it climb."),
          ),
          h("p", { class: "panel-sub" }, "The attention explorer attends over a table made the second way, by counting, with 16 numbers for each word."),
        ),
      );
    }

    const claim = FRAME_CLAIM[st.domain as DomainId];
    const groupKey = isVocab(tok) ? firstGroup(tok) : null;
    const frames = claim && groupKey ? frameProof(d, groupKey, dimension, st.cut) : null;
    if (claim && frames) {
      const peak = Math.max(...frames.map((f) => f.purity), 1);
      out.push(
        h(
          "article",
          { class: "card" },
          h("h3", {}, claim.title),
          h("p", { class: "panel-note" }, claim.lead),
          h(
            "ul",
            { class: "frame-rows" },
            ...frames.map((f) =>
              h(
                "li",
                { class: f.current ? "is-current" : "" },
                h("span", { class: "frame-name" }, f.title),
                h("span", { class: "frame-bar", style: `--mag:${(f.purity / peak).toFixed(3)}` }),
                h("span", { class: "frame-num" }, `${f.purity.toFixed(1)}%`),
                h("span", { class: "frame-chance" }, `chance ${f.chance.toFixed(1)}%`),
              ),
            ),
          ),
          h(
            "p",
            { class: "panel-note" },
            `At d = ${dimension}. ` +
              (() => {
                const best = frames.reduce((a, b) => (b.purity > a.purity ? b : a));
                const rest = frames.filter((f) => f !== best);
                const allAtChance = rest.every((f) => f.purity <= f.chance + 2);
                return allAtChance
                  ? `${best.title} reaches ${best.purity.toFixed(1)}% against ${best.chance.toFixed(1)}% chance; the other ${rest.length} sit at chance. ` +
                    "A tokenization that cuts in the wrong place leaves nothing for the embedding to learn — the cut comes first, and no amount of training repairs it."
                  : `${best.title} leads at ${best.purity.toFixed(1)}%, and the others do not all sit at chance.`;
              })(),
          ),
        ),
      );
    }
    cards.replaceChildren(...out);
  };

  // ---- helpers -------------------------------------------------------------

  const firstGroup = (tok: Tokenization): string | null =>
    isVocab(tok) && tok.groups ? (Object.keys(tok.groups)[0] ?? null) : null;

  const selectedId = (st: State, tok: VocabTokenization): number => {
    const ids = tok.streams[st.stream].ids;
    return ids[Math.min(st.token ?? 0, ids.length - 1)];
  };

  const selectedWindow = (st: State, tok: WindowTokenization): number =>
    Math.min(st.token ?? 0, tok.n_tokens - 1);

  const piece = (d: Domain, text: string): string => (d.kind === "text" ? text.replace(/ /g, "␣") : text);

  const render = (st: State) => {
    if (st.act !== 3) return;
    const d = dom(st);
    const tok = tokenization(d, st.cut);
    buildTable(st, d, tok);
    const sc = scene(st, d, tok, dim(st, tok));
    if (sc) {
      buildMap(st, d, tok, sc);
      buildNeighbours(st, d, tok, sc);
    }
    buildCards(st, d, tok);
  };
  store.subscribe((st, prev) => {
    // a step's loss belongs to the table it was taken on
    if (prev && (prev.domain !== st.domain || prev.cut !== st.cut)) lastStep = null;
    render(st);
  });
  render(store.get());
}
