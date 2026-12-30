// Act 2 — from a token to a vector (PLAN.md §5.3).
//
// Two routes to one destination, and Act 2's job is to make both legible.
//
// A token drawn from a vocabulary arrives as a *name*. Its id is an index into
// a list, nothing more; its one-hot row says only "not any of the others"; and
// the vector it finally becomes is read out of a table that had to be learned.
// A window of a continuous stream has no name and no table: it carries
// measurements of itself, and its vector is a projection of them.
//
// Both end at a vector of d numbers, which is exactly where the attention
// explorer starts. That is the modality independence the next tool opens with.
//
// Nothing here touches the DOM, and nothing here is written by hand: every
// number comes from the snapshot or from `embed.ts`.

import { distanceMatrix, lookup, oneHot, oneHotTimes, project, standardize, type Pca } from "./embed";
import { isVocab } from "./snapshot";
import type { Domain, Matrix, Tokenization, Vector, VocabTokenization, WindowTokenization } from "./types";

/**
 * The embedding dimension Act 2 shows.
 *
 * Act 3 owns the d control (PLAN §5.4); Act 2 needs one table, not a choice of
 * them, so it takes a single stop and names it on screen. Eight is the largest
 * stop every domain has: audio's windows carry only eight measurements each, so
 * a sixteen-dimensional projection of them does not exist.
 */
export const PREFERRED_D = 8;

/** The stop to use out of those a table or a PCA was actually fitted at. */
export function pickD(keys: string[]): number {
  const ds = keys.map(Number).filter((n) => Number.isFinite(n) && n > 0).sort((a, b) => a - b);
  if (!ds.length) return 0;
  return ds.includes(PREFERRED_D) ? PREFERRED_D : ds[ds.length - 1];
}

// ---- the discrete route: an id, a one-hot row, a table -----------------------

/** The trained table for this cut at this d, or null: not every cut has one. */
export function table(tok: Tokenization, d: number): Matrix | null {
  if (!isVocab(tok) || !tok.embedding) return null;
  return tok.embedding.trained[String(d)] ?? null;
}

/** The cuts of this domain that ship a trained table, duplicates dropped. */
export function tabled(dom: Domain): VocabTokenization[] {
  return dom.tokenizations.filter((t): t is VocabTokenization => isVocab(t) && !t.same_as && !!t.embedding);
}

/** The id of token j of this stream, under a vocabulary cut. */
export function idAt(tok: VocabTokenization, stream: number, j: number): number {
  const ids = tok.streams[stream].ids;
  return ids[Math.min(Math.max(j, 0), ids.length - 1)];
}

/**
 * Do neighbouring ids mean related tokens?
 *
 * The honest version of "an id is a name". A vocabulary is built in *some*
 * order, and that order is usually not random — text's was built group by
 * group, DNA's is alphabetical and the genetic code is partly alphabetical too
 * — so neighbouring ids do tend to share a group. The point of the Act is that
 * none of this reaches the network: the next panel shows the whole of what an
 * id says. Measured, not asserted, and compared against what mere chance gives.
 */
export interface Adjacency {
  group: string;
  same: number; // adjacent id pairs whose tokens share a group
  pairs: number; // adjacent id pairs where both tokens have one
  chance: number; // what a random order would give: the sum of squared shares
}

export function idAdjacency(tok: VocabTokenization, group: string): Adjacency | null {
  const labels = tok.groups?.[group]?.labels;
  if (!labels) return null;
  let same = 0;
  let pairs = 0;
  for (let i = 0; i + 1 < labels.length; i++) {
    if (labels[i] < 0 || labels[i + 1] < 0) continue;
    pairs++;
    if (labels[i] === labels[i + 1]) same++;
  }
  const sizes = new Map<number, number>();
  for (const g of labels) if (g >= 0) sizes.set(g, (sizes.get(g) ?? 0) + 1);
  const total = [...sizes.values()].reduce((a, b) => a + b, 0);
  const chance = total ? [...sizes.values()].reduce((a, n) => a + (n / total) ** 2, 0) : NaN;
  return { group, same, pairs, chance };
}

/** The first group a cut carries, which is the one the UI names. */
export function firstGroup(tok: Tokenization): string | null {
  if (!isVocab(tok) || !tok.groups) return null;
  return Object.keys(tok.groups)[0] ?? null;
}

/**
 * A handful of this stream's tokens, distinct, the selected one included.
 *
 * The distance matrices need a few tokens, not all of them: with one-hot the
 * claim is about every pair, and four tokens make twelve ordered pairs, which
 * is enough to see that they are all the same number — and four columns of
 * names and values are as many as the panel can show without clipping one.
 */
export const SAMPLE = 4;

export function sampleTokens(tok: VocabTokenization, stream: number, selected: number, max = SAMPLE): number[] {
  const ids = tok.streams[stream].ids;
  const pick = [idAt(tok, stream, selected)];
  for (const id of ids) {
    if (pick.length >= max) break;
    if (!pick.includes(id)) pick.push(id);
  }
  return pick;
}

/** Pairwise distance between the one-hot rows of these ids. */
export function oneHotDistances(ids: number[], vocabSize: number): Matrix {
  return distanceMatrix(ids.map((i) => oneHot(i, vocabSize)));
}

/** Pairwise distance between the table's rows for these ids. */
export function rowDistances(E: Matrix, ids: number[]): Matrix {
  return distanceMatrix(lookup(E, ids));
}

/** Every off-diagonal entry of a square matrix, in row order. */
export function offDiagonal(m: Matrix): number[] {
  const out: number[] = [];
  for (let i = 0; i < m.length; i++) for (let j = 0; j < m.length; j++) if (i !== j) out.push(m[i][j]);
  return out;
}

/** How far apart the closest and furthest pair are: 0 means equidistant. */
export function spread(values: number[]): number {
  if (!values.length) return 0;
  return Math.max(...values) - Math.min(...values);
}

/**
 * The lookup, computed both ways: as the matrix product onehot(i)·E, and as
 * row i of E. They are the same statement, which is the panel's whole claim, so
 * the difference is measured rather than asserted.
 */
export interface LookupCheck {
  product: Vector;
  row: Vector;
  maxDiff: number;
}

export function lookupCheck(E: Matrix, i: number): LookupCheck {
  const product = oneHotTimes(E, i);
  const row = E[i].slice();
  const maxDiff = Math.max(...product.map((v, k) => Math.abs(v - row[k])));
  return { product, row, maxDiff };
}

// ---- the continuous route: measurements, standardised, projected -------------

/** The measurements window j of this stream carries. */
export function featuresAt(tok: WindowTokenization, stream: number, j: number): Vector {
  const feats = tok.streams[stream].feats;
  return feats[Math.min(Math.max(j, 0), feats.length - 1)].slice();
}

/** The PCA this cut was fitted with at this d, or null. */
export function pcaAt(tok: Tokenization, d: number): Pca | null {
  if (isVocab(tok)) return null;
  return tok.pca[String(d)] ?? null;
}

/** The measurements with each one's corpus mean and scale taken out. */
export function standardized(pca: Pca, f: Vector): Vector {
  return standardize(pca, f);
}

/** The vector itself: x = standardise(f) · W. */
export function projected(pca: Pca, f: Vector): Vector {
  return project(pca, [f])[0];
}

/** A handful of this stream's windows, the selected one first. */
export function sampleWindows(tok: WindowTokenization, selected: number, max = SAMPLE): number[] {
  const pick = [Math.min(Math.max(selected, 0), tok.n_tokens - 1)];
  for (let j = 0; j < tok.n_tokens && pick.length < max; j++) if (!pick.includes(j)) pick.push(j);
  return pick;
}

/** Pairwise distance between the vectors of these windows. */
export function windowDistances(pca: Pca, tok: WindowTokenization, stream: number, idx: number[]): Matrix {
  return distanceMatrix(project(pca, idx.map((j) => featuresAt(tok, stream, j))));
}

// ---- what the panels need to size themselves --------------------------------

/** The size of a matrix and the largest magnitude in it, for a heatmap scale. */
export function extent(m: Matrix): { rows: number; cols: number; peak: number } {
  const peak = m.reduce((best, row) => Math.max(best, ...row.map(Math.abs)), 0);
  return { rows: m.length, cols: m[0]?.length ?? 0, peak: peak || 1 };
}
