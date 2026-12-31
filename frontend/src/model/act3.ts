// Act 3 — what the embedding learns (PLAN.md §5.4).
//
// The table on screen belongs to the student, not to the snapshot: it can be
// loaded pre-trained or random, edited a cell at a time, and moved by one
// gradient step at a chosen rate. Everything else in the Act — the map, the
// neighbours, the purity — is recomputed from whatever that table currently is,
// which is the point: *nothing told it what these tokens mean*, so a student
// has to be able to break it and watch the meaning go.
//
// Provenance follows ../nnintro, as ../attention's Act 3 does: where the table
// came from, then how many edits or steps since.
//
// Nothing here touches the DOM.

import { cosineOf, purity as purityOf, chancePurity } from "./embed";
import { columnMeans, map2 } from "./pca";
import { takeStep } from "./skipgram";
import { isVocab } from "./snapshot";
import type { Domain, Groups, Matrix, StepBatch, Tokenization, VocabTokenization } from "./types";

// ---- where a table came from -------------------------------------------------

export type Provenance =
  | { kind: "pretrained" }
  | { kind: "random"; seed: number }
  | { kind: "modified"; from: Provenance; edits: number }
  // counted, not labelled with the rate: the rate is a control and may change
  // between steps, as in ../nnintro
  | { kind: "stepped"; from: Provenance; steps: number };

export function describeProvenance(p: Provenance): string {
  switch (p.kind) {
    case "pretrained":
      return "Pre-trained";
    case "random":
      return `Random, seed ${p.seed}`;
    case "modified": {
      const edits = p.edits === 1 ? "1 edit" : `${p.edits} edits`;
      return p.from.kind === "stepped" ? `${describeProvenance(p.from)}, then ${edits}` : `Modified from ${describeProvenance(p.from)} (${edits})`;
    }
    case "stepped":
      return `${describeProvenance(p.from)}, then ${p.steps === 1 ? "1 gradient step" : `${p.steps} gradient steps`}`;
  }
}

// ---- the working table -------------------------------------------------------

/** The table a student is working on, and what Restore puts back. */
export interface Working {
  V: Matrix; // the embedding proper: the map, the neighbours and purity read this
  U: Matrix; // skip-gram's output table, which a step moves too
  prov: Provenance;
  origin: { V: Matrix; U: Matrix; prov: Provenance };
}

const copy = (m: Matrix): Matrix => m.map((r) => r.slice());

function start(V: Matrix, U: Matrix, prov: Provenance): Working {
  return { V: copy(V), U: copy(U), prov, origin: { V: copy(V), U: copy(U), prov } };
}

/** The stops a cut's tables were fitted at, smallest first. */
export function stops(tok: Tokenization): number[] {
  const keys = isVocab(tok) ? Object.keys(tok.embedding?.trained ?? {}) : Object.keys(tok.pca);
  return keys.map(Number).filter((n) => Number.isFinite(n)).sort((a, b) => a - b);
}

export function pretrained(tok: VocabTokenization, d: number): Working | null {
  const e = tok.embedding;
  const V = e?.trained[String(d)];
  const U = e?.output[String(d)];
  return V && U ? start(V, U, { kind: "pretrained" }) : null;
}

/**
 * The random table, and the *same* random table the gate measured against.
 *
 * It is read from the snapshot rather than drawn here, so that the purity it
 * scores on screen is the number Stage 0 reported, not a new draw that happens
 * to score differently.
 */
export function randomStart(tok: VocabTokenization, d: number): Working | null {
  const e = tok.embedding;
  const V = e?.random[String(d)];
  const U = e?.output[String(d)];
  return V && U && e ? start(V, U, { kind: "random", seed: e.random_seed }) : null;
}

export function restore(w: Working): Working {
  return { V: copy(w.origin.V), U: copy(w.origin.U), prov: w.origin.prov, origin: w.origin };
}

/** One cell of the embedding, set by hand. */
export function editCell(w: Working, i: number, j: number, value: number): Working {
  const V = copy(w.V);
  V[i][j] = value;
  const prov: Provenance = w.prov.kind === "modified" ? { ...w.prov, edits: w.prov.edits + 1 } : { kind: "modified", from: w.prov, edits: 1 };
  return { ...w, V, prov };
}

export interface StepResult {
  working: Working;
  before: number;
  after: number;
}

/** One full-batch gradient step on the fixed batch the snapshot ships. */
export function step(w: Working, batch: StepBatch, lr: number): StepResult {
  const s = takeStep(w.V, w.U, batch, lr);
  const prov: Provenance = w.prov.kind === "stepped" ? { ...w.prov, steps: w.prov.steps + 1 } : { kind: "stepped", from: w.prov, steps: 1 };
  return { working: { ...w, V: s.V, U: s.U, prov }, before: s.before, after: s.after };
}

// ---- what the table is worth -------------------------------------------------

export interface Judgement {
  group: string;
  names: string[];
  labels: number[];
  now: number; // the table on screen
  shipped: number | null; // what the snapshot's trained table scores at this d
  random: number | null; // the random table, computed the same way
  chance: number; // and what carrying no information gives
}

/**
 * Purity of the table on screen, beside the baselines.
 *
 * The one-hot baseline is *stated* as chance rather than computed. With one-hot
 * every pair of tokens is exactly as far apart as every other, so which
 * neighbours come back is decided entirely by how ties are broken — by token
 * index — and on a vocabulary that was built group by group that would score
 * far above chance for a reason that has nothing to do with the embedding.
 * Chance is what one-hot is worth; measuring the tie-break would be measuring
 * the vocabulary's order.
 */
export function judge(tok: VocabTokenization, group: string, V: Matrix, d: number): Judgement | null {
  const g: Groups | undefined = tok.groups?.[group];
  if (!g) return null;
  const e = tok.embedding;
  const randomTable = e?.random[String(d)];
  return {
    group,
    names: g.names,
    labels: g.labels,
    now: 100 * purityOf(V, g.labels),
    shipped: e?.purity[group]?.[String(d)] ?? null,
    random: randomTable ? 100 * purityOf(randomTable, g.labels) : null,
    chance: 100 * chancePurity(g.labels),
  };
}

/**
 * Has the table on screen recovered the groups at all?
 *
 * Not "is it exactly at chance": a random table scores a point or two above
 * chance by luck alone — on text it scores 18.9 against 17.5 — so asking for
 * chance exactly would call that learned.
 *
 * Nor a share of what training reaches, on its own. In DNA frames 1 and 2 the
 * *trained* table has learned nothing either, which is the whole lesson of the
 * frame card; there the gap is zero or negative, and any share of it is met by
 * noise. So both must hold: a real margin over chance, and a real part of
 * whatever distance training managed to cover.
 */
export const LEARNED_FLOOR = 5; // percentage points over chance
export const LEARNED_SHARE = 1 / 6;

export function hasLearned(j: Judgement): boolean {
  const gained = j.now - j.chance;
  const reachable = j.shipped === null ? 0 : Math.max(0, j.shipped - j.chance);
  return gained > Math.max(LEARNED_FLOOR, LEARNED_SHARE * reachable);
}

export interface NeighbourRow {
  index: number;
  similarity: number;
  label: number;
  same: boolean;
}

export interface Neighbourhood {
  rows: NeighbourRow[];
  label: number;
  /** The group of the nearest neighbour that is *not* this token's, if any:
   *  the one group worth drawing beside it on the map. */
  intruder: number | null;
}

/** The token's nearest neighbours by cosine, and who among them is an intruder. */
export function neighbourhood(V: Matrix, labels: number[] | null, i: number, k: number): Neighbourhood {
  const scored: NeighbourRow[] = [];
  const mine = labels?.[i] ?? -1;
  for (let j = 0; j < V.length; j++) {
    if (j === i) continue;
    const label = labels?.[j] ?? -1;
    scored.push({ index: j, similarity: cosineOf(V[i], V[j]), label, same: mine >= 0 && label === mine });
  }
  scored.sort((a, b) => b.similarity - a.similarity || a.index - b.index);
  const rows = scored.slice(0, k);
  const wrong = rows.find((r) => !r.same && r.label >= 0);
  return { rows, label: mine, intruder: wrong ? wrong.label : null };
}

/** Whether purity scores this token at all: it needs a group, and someone else in
 *  it. ATG is the only codon for methionine, so there is nothing for it to find. */
export function isScored(labels: number[], i: number): boolean {
  return labels[i] >= 0 && groupSize(labels, labels[i]) >= 2;
}

/** How many neighbours to ask for: a group's size less itself, so a perfect
 *  score means the group *is* the neighbourhood, as the gate defines it. */
export function groupSize(labels: number[], label: number): number {
  return labels.filter((l) => l === label).length;
}

// ---- the two cards below the panels ------------------------------------------

export interface Agreement {
  trained: Matrix;
  ppmi: Matrix;
  /** The same mean cosine with neither table turned: what Procrustes improves on. */
  asIs: number;
  procrustes: number;
}

/** Skip-gram beside the co-occurrence SVD, with how well they agree. */
export function agreement(tok: Tokenization, d: number): Agreement | null {
  if (!isVocab(tok)) return null;
  const e = tok.embedding;
  const trained = e?.trained[String(d)];
  const ppmi = e?.ppmi?.[String(d)];
  const proc = e?.procrustes?.[String(d)];
  return trained && ppmi && proc !== undefined ? { trained, ppmi, asIs: rowAgreement(trained, ppmi), procrustes: proc } : null;
}

/** Mean cosine between corresponding rows, each table centred first, as
 *  embed.procrustes_similarity does before it looks for a rotation. */
export function rowAgreement(A: Matrix, B: Matrix): number {
  const centre = (M: Matrix): Matrix => {
    const mean = columnMeans(M);
    return M.map((r) => r.map((x, j) => x - mean[j]));
  };
  const [a, b] = [centre(A), centre(B)];
  return a.reduce((sum, r, i) => sum + cosineOf(r, b[i]), 0) / a.length;
}

export interface FrameRow {
  name: string;
  title: string;
  purity: number;
  chance: number;
  current: boolean;
}

/**
 * The same stream cut three ways, judged.
 *
 * Every cut here partitions the same bases into the same number of pieces, and
 * Act 1 cannot tell them apart. This is where they come apart: read in the
 * wrong frame, a codon is not a codon, and there is nothing for the embedding
 * to find. Read from the snapshot's own purity, per cut, at the current d.
 */
export function frameProof(dom: Domain, group: string, d: number, current: string): FrameRow[] | null {
  const rows: FrameRow[] = [];
  for (const t of dom.tokenizations) {
    if (!isVocab(t) || t.same_as || !t.embedding) continue;
    const p = t.embedding.purity[group]?.[String(d)];
    const c = t.embedding.chance[group];
    if (p === undefined || c === undefined) continue;
    rows.push({ name: t.name, title: t.title, purity: p, chance: c, current: t.name === current });
  }
  return rows.length > 1 ? rows : null;
}

// ---- the map -----------------------------------------------------------------

export interface MapPoint {
  index: number;
  x: number;
  y: number;
  label: number;
}

export interface TokenMap {
  points: MapPoint[];
  variance: number;
  exact: boolean;
}

/** Where the tokens fall in two dimensions, with their groups along for colour. */
export function tokenMap(V: Matrix, labels: number[] | null): TokenMap {
  const { xy, variance, exact } = map2(V);
  return {
    points: xy.map(([x, y], index) => ({ index, x, y, label: labels?.[index] ?? -1 })),
    variance,
    exact,
  };
}

/**
 * How nearly the points of a map lie along one curve: the share of their spread
 * across the map's long direction that a parabola along it accounts for. 1 is a
 * perfect curve, and a shapeless cloud scores near 0.
 *
 * At d = 2 the trained tables do this, and it looks like a mistake until it is
 * explained (notes/stage8.md), so the map measures it before saying anything.
 */
export function curveShare(points: { x: number; y: number }[]): number {
  const n = points.length;
  const mx = points.reduce((t, p) => t + p.x, 0) / n;
  const my = points.reduce((t, p) => t + p.y, 0) / n;
  let [xx, yy, xy] = [0, 0, 0];
  for (const p of points) {
    xx += (p.x - mx) ** 2;
    yy += (p.y - my) ** 2;
    xy += (p.x - mx) * (p.y - my);
  }
  // turn so that u runs along the longest direction and v across it
  const angle = 0.5 * Math.atan2(2 * xy, xx - yy);
  const [c, s] = [Math.cos(angle), Math.sin(angle)];
  const u = points.map((p) => (p.x - mx) * c + (p.y - my) * s);
  const v = points.map((p) => -(p.x - mx) * s + (p.y - my) * c);
  // u and v are uncorrelated and centred, so the parabola's fit reduces to
  // regressing v on the part of u² that u itself does not explain
  const mean = (f: (i: number) => number) => u.reduce((t, _, i) => t + f(i), 0) / n;
  const m2 = mean((i) => u[i] ** 2);
  const m3 = mean((i) => u[i] ** 3);
  const slope = m2 > 0 ? m3 / m2 : 0;
  const q = (i: number) => u[i] ** 2 - m2 - slope * u[i];
  const vv = mean((i) => v[i] ** 2);
  const qq = mean((i) => q(i) ** 2);
  return vv > 0 && qq > 0 ? mean((i) => v[i] * q(i)) ** 2 / (vv * qq) : 0;
}

/** Above this the map says the points follow a curve. */
export const CURVE_FLOOR = 0.8;
