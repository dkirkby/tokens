// Act 1 — cutting the stream (PLAN.md §5.2).
//
// Two panels beside the shared strip: one card per way of cutting this domain,
// and a plot of what each one costs. The claim the Act has to earn is that
// *every* one of these cuts is valid — each rebuilds the stream exactly — and
// that they differ only in what they cost. So the round-trip is checked here,
// in the browser, against the stream itself, rather than asserted.
//
// The merge count is view state, not in the hash, as ../attention keeps its
// drag out of it. It lives here and is handed to the strip as a cut source,
// so pressing Merge moves the boundaries in the stream itself.

import {
  costAxis,
  costCurve,
  costPoints,
  isLive,
  mergeCount,
  mergedCut,
  nextMerge,
  offeredCuts,
  roundTrip,
  shippedCut,
  type Cut,
} from "../model/act1";
import { isVocab, tokenization } from "../model/snapshot";
import type { Domain } from "../model/types";
import type { DomainId, State, Store } from "../state";
import { em, fmt, h, s } from "./dom";
import type { Strip } from "./strip";
import { plural, tokenNoun } from "./tokens/names";

const PLOT_W = 300;
const PLOT_H = 210;
const PAD = { l: 44, r: 12, t: 10, b: 34 };

/** One line per cut, saying what it is for. Not numbers: the numbers are
 *  computed and shown beside them. */
const TAKEAWAY: Record<string, string> = {
  chars: "Nothing has to be learned about what a word is — but the sequence is long, and a word is spread over many tokens.",
  // the BPE card's own line is computed from the merge count: see bpeNote

  words: "Short sequences and whole meanings — but the vocabulary is fixed in advance, and a word it has never seen cannot be written at all.",
  bases: "The alphabet of the molecule itself. Four tokens, and the longest sequence of any cut here.",
  codons: "Three bases to an amino acid: the cut the cell itself uses.",
  codons1: "The same bases, read one base late. Still a clean partition, still 64 pieces — and the pieces mean nothing.",
  codons2: "The same bases, read two late. Also a clean partition, also meaningless.",
  kmers: "Every window of three, overlapping. Lossless, but each base is in three tokens, so this is not a partition.",
  frames800: "Short frames: more of them, each with less inside to average over.",
  frames1600: "The frames the attention explorer goes on to attend over — this is where the two tools join.",
  frames3200: "Long frames: a short sequence, but two notes can fall in one token and be averaged together.",
  patches16: "Four big patches: a short sequence, but a whole galaxy and its background share one token.",
  patches8: "The patches the attention explorer goes on to attend over — this is where the two tools join.",
  patches4: "Sixty-four small patches: most of them hold nothing but noise.",
};

/** Short names for the plot, where a card's full title will not fit. */
const SHORT: Record<string, string> = {
  chars: "characters",
  words: "words",
  bases: "bases",
  codons: "frame 0",
  codons1: "frame 1",
  codons2: "frame 2",
  kmers: "3-mers",
  frames800: "100 ms",
  frames1600: "200 ms",
  frames3200: "400 ms",
  patches16: "16×16",
  patches8: "8×8",
  patches4: "4×4",
};

/** What the letters stand for. The page has to say it: this is the first place a
 *  student meets the term. */
const bpeDefinition = (dom: Domain): string =>
  `Byte-pair encoding: start from single ${dom.kind === "text" ? "characters" : "bases"}, find the adjacent pair that occurs most often in the corpus, ` +
  "join it into one new piece everywhere, and repeat. Each repeat is one merge.";

/** The BPE card says where it actually is, not where the snapshot's stop was. */
function bpeNote(dom: Domain, at: number, total: number): string {
  if (at === 0) return "No merges yet, so every piece is a single character: this is exactly the character cut.";
  if (at >= total)
    return dom.kind === "text"
      ? "Every merge applied. On a corpus this small they run out once each word is whole, so BPE has *become* the word cut — the same numbers, reached from below. On real text the merges stop long before that."
      : "Every merge applied. Nothing here respects the reading frame, so the pieces straddle codon boundaries.";
  return "Part way through merging: the common pieces are already whole, the rare ones are still in fragments. This is the state a real tokenizer ships in.";
}

/** The one line per domain that Act 3 later has to make good on. */
const PROMISE: Partial<Record<DomainId, string>> = {
  dna: "Frames 1 and 2 cut the same bases just as cleanly, into just as many pieces. Nothing in Act 1 can tell them apart from frame 0 — Act 3 can.",
};

export function mountAct1(cards: HTMLElement, cost: HTMLElement, store: Store, domains: Map<string, Domain>, strip: Strip): void {
  const dom = (st: State) => domains.get(st.domain)!;
  const k = (st: State) => mergeCount(dom(st), st.merges);

  // The strip draws Act 1's own cut whenever a BPE cut is selected, so Merge
  // moves the boundaries in the stream rather than in a card.
  strip.setCutSource(1, (st) => {
    if (!isLive(dom(st), st.cut)) return null;
    return { cut: mergedCut(dom(st), st.stream, k(st)), key: `live/${k(st)}` };
  });

  const cardList = h("div", { class: "cut-cards" });
  const mergeBar = h("div", { class: "merge-bar" });
  cards.replaceChildren(cardList, mergeBar);

  const plot = s("svg", { class: "cost-plot", viewBox: `0 0 ${PLOT_W} ${PLOT_H}`, role: "img" });
  const axisNote = h("p", { class: "plot-note" });
  const trip = h("p", { class: "round-trip" });
  const promise = h("p", { class: "promise" });
  cost.replaceChildren(plot, axisNote, trip, promise);

  // ---- the cards ------------------------------------------------------------

  const buildCards = (st: State) => {
    const d = dom(st);
    const points = costPoints(d, k(st));
    cardList.replaceChildren(
      ...offeredCuts(d).map((t, i) => {
        const p = points[i];
        const on = t.name === st.cut || (!!p.live && isLive(d, st.cut));
        const noun = p.live ? "piece" : tokenNoun(d, t.name);
        const vocab = isVocab(t)
          ? `${p.cost} in the vocabulary`
          : `${p.cost} ${d.kind === "audio" ? "samples" : "pixels"} each → ${t.n_features} numbers`;
        const total = d.merges?.length ?? 0;
        const card = h(
          "button",
          { type: "button", class: "cut-card", "aria-pressed": String(on) },
          h("span", { class: "cut-title" }, p.live ? `BPE, after ${k(st)} of ${total} merges` : t.title),
          h("span", { class: "cut-nums" }, `${fmt(p.tokens, p.tokens < 100 ? 1 : 0)} ${plural(noun)} · ${vocab}`),
          p.live ? h("span", { class: "cut-def" }, bpeDefinition(d)) : null,
          h("span", { class: "cut-note" }, ...em(p.live ? bpeNote(d, k(st), total) : (TAKEAWAY[t.name] ?? t.note))),
        );
        card.addEventListener("click", () => store.set({ cut: t.name }));
        return card;
      }),
    );
  };

  // ---- the Merge control ----------------------------------------------------

  const buildMerges = (st: State) => {
    const d = dom(st);
    if (!isLive(d, st.cut)) {
      mergeBar.replaceChildren();
      return;
    }
    const at = k(st);
    const total = d.merges!.length;
    const next = nextMerge(d, st.stream, at);
    const show = (p: string) => (d.kind === "text" ? p.replace(/ /g, "␣") : p);

    const set = (to: number) => store.set({ merges: Math.max(0, Math.min(to, total)) });
    const back = h("button", { type: "button", class: "step", "aria-label": "Undo one merge" }, "‹");
    const fwd = h("button", { type: "button", class: "merge" }, "Merge →");
    const none = h("button", { type: "button" }, "Characters");
    const all = h("button", { type: "button" }, "All merges");
    back.disabled = at === 0;
    fwd.disabled = at >= total;
    back.addEventListener("click", () => set(at - 1));
    fwd.addEventListener("click", () => set(at + 1));
    none.addEventListener("click", () => set(0));
    all.addEventListener("click", () => set(total));

    const where = next
      ? next.hits > 0
        ? `joins “${show(next.pair[0])}” + “${show(next.pair[1])}” — ${next.hits} ${next.hits === 1 ? "place" : "places"} in this stream`
        : `joins “${show(next.pair[0])}” + “${show(next.pair[1])}”, which this stream does not contain`
      : "every merge applied: nothing left to join";
    mergeBar.replaceChildren(
      h("div", { class: "merge-row" }, back, fwd, h("span", { class: "merge-count" }, `${at} of ${total} merges`), none, all),
      h("p", { class: "merge-next", "aria-live": "polite" }, next ? `Next merge ${where}` : where),
    );
  };

  // ---- the cost plot --------------------------------------------------------

  const buildPlot = (st: State) => {
    const d = dom(st);
    const axis = costAxis(d);
    const points = costPoints(d, k(st));
    const curve = costCurve(d);
    const all = [...points, ...curve];
    // log on both axes: the cuts span 4 to 906 tokens, which no linear axis shows
    const lx = (v: number) => Math.log10(Math.max(v, 1));
    const xs = all.map((p) => lx(p.tokens));
    const ys = all.map((p) => lx(p.cost));
    const x0 = Math.min(...xs) - 0.08;
    const x1 = Math.max(...xs) + 0.08;
    const y0 = Math.min(...ys) - 0.1;
    const y1 = Math.max(...ys) + 0.1;
    const px = (v: number) => PAD.l + ((lx(v) - x0) / (x1 - x0)) * (PLOT_W - PAD.l - PAD.r);
    const py = (v: number) => PLOT_H - PAD.b - ((lx(v) - y0) / (y1 - y0)) * (PLOT_H - PAD.t - PAD.b);

    // decade ticks: on a log axis they are the only labels that stay honest
    const decades = (lo: number, hi: number) => {
      const out: number[] = [];
      for (let e = Math.floor(lo); e <= Math.ceil(hi); e++) {
        const v = 10 ** e;
        if (Math.log10(v) >= lo && Math.log10(v) <= hi) out.push(v);
      }
      return out;
    };

    const parts: SVGElement[] = [
      s("line", { class: "axis", x1: PAD.l, x2: PLOT_W - PAD.r, y1: PLOT_H - PAD.b, y2: PLOT_H - PAD.b }),
      s("line", { class: "axis", x1: PAD.l, x2: PAD.l, y1: PAD.t, y2: PLOT_H - PAD.b }),
      s("text", { class: "axis-label", x: (PAD.l + PLOT_W - PAD.r) / 2, y: PLOT_H - 6, "text-anchor": "middle" }, "tokens per stream"),
      s("text", { class: "axis-label", x: 10, y: (PAD.t + PLOT_H - PAD.b) / 2, "text-anchor": "middle", transform: `rotate(-90 10 ${(PAD.t + PLOT_H - PAD.b) / 2})` }, axis.label),
    ];
    for (const v of decades(x0, x1)) {
      parts.push(
        s("line", { class: "tick", x1: px(v), x2: px(v), y1: PLOT_H - PAD.b, y2: PLOT_H - PAD.b + 3 }),
        s("text", { class: "tick-label", x: px(v), y: PLOT_H - PAD.b + 12, "text-anchor": "middle" }, String(v)),
      );
    }
    for (const v of decades(y0, y1)) {
      parts.push(
        s("line", { class: "tick", x1: PAD.l - 3, x2: PAD.l, y1: py(v), y2: py(v) }),
        s("text", { class: "tick-label", x: PAD.l - 5, y: py(v) + 3, "text-anchor": "end" }, String(v)),
      );
    }
    if (curve.length > 1) {
      parts.push(s("path", { class: "cost-curve", d: curve.map((p, i) => `${i ? "L" : "M"}${px(p.tokens).toFixed(1)} ${py(p.cost).toFixed(1)}`).join("") }));
    }
    // Labels are placed top to bottom and pushed down off each other: the
    // three DNA frames land on almost the same point, and must still read.
    const placed: number[] = [];
    const laid = points
      .map((p) => ({ p, x: px(p.tokens), y: py(p.cost) }))
      .sort((a, b) => a.y - b.y);
    for (const { p, x, y } of laid) {
      const on = p.name === st.cut || (!!p.live && isLive(d, st.cut));
      let ty = y - 6;
      while (placed.some((v) => Math.abs(v - ty) < 9)) ty += 9;
      placed.push(ty);
      parts.push(
        s("circle", { class: `cost-dot${on ? " is-selected" : ""}${p.live ? " is-live" : ""}`, cx: x, cy: y, r: on ? 5 : 3.5 }),
        s("text", { class: `cost-tag${on ? " is-selected" : ""}`, x: x + 7, y: ty }, p.live ? "BPE" : (SHORT[p.name] ?? p.title)),
      );
    }
    plot.replaceChildren(...parts);
    plot.setAttribute(
      "aria-label",
      `Each cut of this ${d.title.toLowerCase()} stream: ${points.map((p) => `${p.title}, ${fmt(p.tokens, 1)} tokens, ${p.cost} ${axis.short}`).join("; ")}.`,
    );
    if (curve.length > 1) {
      const first = curve[0];
      const end = curve[curve.length - 1];
      const peak = curve.reduce((best, p, i) => (p.cost > curve[best].cost ? i : best), 0);
      const lines = [
        "Both axes are logarithmic.",
        `The line is every merge count, from none (${fmt(first.tokens, 1)} tokens, ${first.cost} in the vocabulary) ` +
          `to all ${curve.length - 1} (${fmt(end.tokens, 1)} tokens, ${end.cost}).`,
      ];
      // only true when the peak is interior: DNA's merges never stop growing it
      if (curve[peak].cost > end.cost) {
        lines.push(
          `The vocabulary peaks at ${curve[peak].cost} after ${peak} merges and then falls: a piece that always ends up inside a longer one stops occurring at all.`,
        );
      }
      // if merging lands exactly on another cut, that is worth saying out loud
      const same = points.find((p) => !p.live && p.cost === end.cost && Math.abs(p.tokens - end.tokens) < 0.05);
      if (same) lines.push(`Merged to exhaustion it lands exactly on the ${SHORT[same.name] ?? same.title} cut: the same numbers, reached from below.`);
      axisNote.textContent = lines.join(" ");
    } else {
      // when every window becomes the same number of descriptors, say so: it
      // is the whole reason a longer window is not free
      const widths = new Set(d.tokenizations.filter((t) => !isVocab(t)).map((t) => t.n_features));
      const fixed = widths.size === 1 ? [...widths][0] : null;
      axisNote.textContent =
        "Both axes are logarithmic. There is no vocabulary here and no table: a token carries measurements of its own window." +
        (fixed === null
          ? " A bigger window carries more numbers, so what you save in sequence length you pay for per token."
          : ` Every window becomes the same ${fixed} descriptors however long it is, so a longer one is not free — it throws more away.`);
    }
  };

  // ---- the round trip -------------------------------------------------------

  const buildTrip = (st: State) => {
    const d = dom(st);
    const cut: Cut = isLive(d, st.cut) ? mergedCut(d, st.stream, k(st)) : shippedCut(tokenization(d, st.cut), st.stream);
    const noun = tokenNoun(d, st.cut);
    if (d.kind === "text" || d.kind === "dna") {
      const stream = d.streams[st.stream].payload as string;
      const ok = roundTrip(cut, stream);
      trip.textContent = ok
        ? `Round trip: the ${cut.n} ${plural(noun)} joined back up are the original ${stream.length} characters, exactly.`
        : `Round trip: the ${plural(noun)} do NOT rebuild the stream — this is a bug.`;
      trip.classList.toggle("is-bad", !ok);
    } else {
      // a window cut's `size` is a side, not an area: audio counts samples
      // along one axis, image counts pixels over two
      const tok = tokenization(d, st.cut);
      const per = isVocab(tok) ? 0 : d.kind === "audio" ? tok.size : tok.size * tok.size;
      const total = cut.n * per;
      const whole = d.kind === "audio" ? (d.streams[st.stream].payload as { samples: number }).samples : (d.image_size ?? 0) ** 2;
      const ok = total === whole;
      const kind = d.kind === "audio" ? "samples" : "pixels";
      trip.textContent = ok
        ? `Round trip: the ${cut.n} ${plural(noun)} tile the stream — all ${total} ${kind}, each one in exactly one token.`
        : `Round trip: the ${plural(noun)} cover ${total} of ${whole} ${kind} — this is a bug.`;
      trip.classList.toggle("is-bad", !ok);
    }
    promise.textContent = PROMISE[st.domain as DomainId] ?? "";
    promise.hidden = !promise.textContent;
  };

  const render = (st: State) => {
    if (st.act !== 1) return;
    buildCards(st);
    buildMerges(st);
    buildPlot(st);
    buildTrip(st);
  };
  store.subscribe(render);
  render(store.get());
}
