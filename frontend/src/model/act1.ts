// Act 1: what a cut gives you, and what it costs (PLAN.md §5.2).
//
// Nothing here touches the DOM. The one live computation in the whole tool is
// here: applying one more BPE merge. Everything else is read from the snapshot
// and arranged.

import { apply, starts as startsOf, whole, words, type Merge, type Split } from "./bpe";
import { isVocab } from "./snapshot";
import type { Domain, Tokenization } from "./types";

/** A cut of one stream, whether it came from the snapshot or was just computed. */
export interface Cut {
  pieces: string[] | null; // null for a window cut: a frame is not a string
  starts: number[];
  lengths: number[];
  n: number;
  partition: boolean;
}

export const BPE_CUTS = new Set(["bpe", "bpe_half"]);

/** Where the merge counter starts: the stop the snapshot's tables were trained
 *  at, halfway along the list, where some words are whole and some are not. */
export function defaultMerges(dom: Domain): number {
  return Math.floor((dom.merges?.length ?? 0) / 2);
}

/** How many merges are applied right now. */
export function mergeCount(dom: Domain, merges: number | null): number {
  return Math.max(0, Math.min(merges ?? defaultMerges(dom), dom.merges?.length ?? 0));
}

/** Is this cut one the Act 1 merge counter drives? */
export function isLive(dom: Domain, cut: string): boolean {
  return liveCutName(dom) === cut;
}

/** Which of this domain's cuts the merge counter drives. Text ships two BPE
 *  stops and the halfway one is the real choice, since merged to exhaustion
 *  BPE *is* the word cut; DNA ships one. */
export function liveCutName(dom: Domain): string | null {
  if (!dom.merges) return null;
  const names = offeredCuts(dom).map((t) => t.name);
  return names.find((n) => BPE_CUTS.has(n)) ?? null;
}

/** The cuts worth offering as choices: a cut the snapshot marks as another one
 *  under a different name (BPE merged to exhaustion *is* the word cut) is not a
 *  second choice, and showing it twice would imply it were. */
export function offeredCuts(dom: Domain): Tokenization[] {
  return dom.tokenizations.filter((t) => !(isVocab(t) && t.same_as));
}

/** How a domain's stream is chopped into chunks before any merge applies. */
export function splitter(dom: Domain): Split {
  return dom.kind === "text" ? words : whole;
}

/** The cut the snapshot ships, read out for one stream. */
export function shippedCut(tok: Tokenization, stream: number): Cut {
  if (isVocab(tok)) {
    const { ids, starts } = tok.streams[stream];
    const pieces = ids.map((i) => tok.vocab[i]);
    return { pieces, starts, lengths: pieces.map((p) => p.length), n: pieces.length, partition: tok.partition };
  }
  return {
    pieces: null,
    starts: tok.starts,
    lengths: new Array<number>(tok.n_tokens).fill(tok.size),
    n: tok.n_tokens,
    partition: true,
  };
}

/** The cut after exactly `k` merges — the Merge button's own arithmetic. */
export function mergedCut(dom: Domain, stream: number, k: number): Cut {
  const text = dom.streams[stream].payload as string;
  const pieces = apply(text, (dom.merges ?? []) as Merge[], k, splitter(dom));
  return { pieces, starts: startsOf(pieces), lengths: pieces.map((p) => p.length), n: pieces.length, partition: true };
}

/** The merge that would be applied next, and how often it occurs in this stream. */
export function nextMerge(dom: Domain, stream: number, k: number): { pair: Merge; hits: number } | null {
  const merges = (dom.merges ?? []) as Merge[];
  if (k >= merges.length) return null;
  const pair = merges[k];
  const pieces = mergedCut(dom, stream, k).pieces!;
  let hits = 0;
  // count non-overlapping joins, the way applying the merge actually makes them
  for (let i = 0; i + 1 < pieces.length; i++) {
    if (pieces[i] === pair[0] && pieces[i + 1] === pair[1]) {
      hits++;
      i++;
    }
  }
  return { pair, hits };
}

/** Laid end to end, do the pieces give the stream back, character for character? */
export function roundTrip(cut: Cut, stream: string): boolean {
  if (!cut.pieces) return true; // a window cut tiles by construction; the tests check that
  const out = new Array<string>(stream.length).fill("\u0000");
  cut.pieces.forEach((p, j) => {
    for (let i = 0; i < p.length; i++) out[cut.starts[j] + i] = p[i];
  });
  return out.join("") === stream;
}

// ---- what each cut costs ------------------------------------------------------

export interface CostPoint {
  name: string;
  title: string;
  tokens: number; // sequence length: the corpus mean, not this one stream's
  cost: number; // what one token costs to represent
  live?: boolean; // the BPE point, which moves as merges are applied
}

/**
 * The axis a domain's cost is measured on: what one token has to carry.
 *
 * With a vocabulary that is how many distinct tokens exist, which is how many
 * rows the table in Act 2 must have. Without one there is no table, and what a
 * token carries is the piece of stream it covers — samples of sound, pixels of
 * sky. Audio makes the distinction matter: a frame of any length becomes the
 * same eight descriptors, so a longer frame simply discards more.
 */
export function costAxis(dom: Domain): { label: string; short: string } {
  if (dom.kind === "text" || dom.kind === "dna") return { label: "vocabulary size |V|", short: "|V|" };
  return dom.kind === "audio" ? { label: "samples per token", short: "samples" } : { label: "pixels per token", short: "pixels" };
}

/** Every setting of this domain as a point, with BPE's point at merge count k. */
export function costPoints(dom: Domain, k: number): CostPoint[] {
  const curve = dom.bpe_curve;
  return offeredCuts(dom).map((t) => {
    // a window's cost is what it covers, not what it is summarised into: for
    // image those are the same number, for audio they are very much not
    if (!isVocab(t)) return { name: t.name, title: t.title, tokens: t.n_tokens, cost: dom.kind === "audio" ? t.size : t.n_features };
    if (curve && BPE_CUTS.has(t.name)) {
      const at = curve[Math.max(0, Math.min(k, curve.length - 1))];
      return { name: t.name, title: t.title, tokens: at.tokens, cost: at.vocab, live: true };
    }
    return { name: t.name, title: t.title, tokens: t.corpus_tokens, cost: t.vocab_size };
  });
}

/** The BPE curve as points in the same coordinates, for the line through them. */
export function costCurve(dom: Domain): { tokens: number; cost: number }[] {
  return (dom.bpe_curve ?? []).map((p) => ({ tokens: p.tokens, cost: p.vocab }));
}
