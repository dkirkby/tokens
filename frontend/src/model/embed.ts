// From a token to its vector, and how vectors are compared (PLAN.md sections 5.3, 5.4).
//
// Two routes, one destination. A token drawn from a vocabulary is a *lookup*:
// x = onehot(i) E is row i of E, which is why one-hot and a table are the same
// statement. A window of a continuous stream has no vocabulary, so its vector
// is a *projection* of the measurements it carries. Both give X, n by d.
//
// Mirrors src/tokens/embed.py (PCA) and is checked against its goldens.

import type { Matrix, Vector } from "./types";

/** Row i of the table: the whole of what a lookup embedding does. */
export function lookup(table: Matrix, ids: number[]): Matrix {
  return ids.map((i) => table[i].slice());
}

/** The one-hot row for a token: ids are names, and this is the only thing they say. */
export function oneHot(i: number, vocabSize: number): Vector {
  const v = new Array<number>(vocabSize).fill(0);
  v[i] = 1;
  return v;
}

/** onehot(i) E, computed as the matrix product it is: equals lookup(E, [i])[0]. */
export function oneHotTimes(table: Matrix, i: number): Vector {
  const v = oneHot(i, table.length);
  const d = table[0].length;
  const out = new Array<number>(d).fill(0);
  for (let r = 0; r < table.length; r++) {
    if (v[r] === 0) continue;
    for (let c = 0; c < d; c++) out[c] += v[r] * table[r][c];
  }
  return out;
}

export interface Pca {
  mean: Vector;
  scale: Vector;
  components: Matrix; // [f, d], whitened
}

/** Each measurement with its corpus mean and scale taken out: the first half
 *  of the continuous route, shown on its own in Act 2. */
export function standardize(pca: Pca, row: Vector): Vector {
  return row.map((v, f) => (v - pca.mean[f]) / pca.scale[f]);
}

/** The continuous route: standardise the measurements, then project. */
export function project(pca: Pca, feats: Matrix): Matrix {
  const d = pca.components[0].length;
  return feats.map((row) => {
    const z = standardize(pca, row);
    const out = new Array<number>(d).fill(0);
    for (let f = 0; f < z.length; f++) {
      if (z[f] === 0) continue;
      for (let c = 0; c < d; c++) out[c] += z[f] * pca.components[f][c];
    }
    return out;
  });
}

export function norm(v: Vector): number {
  return Math.hypot(...v);
}

export function cosineOf(a: Vector, b: Vector): number {
  const na = norm(a);
  const nb = norm(b);
  if (!na || !nb) return 0;
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s / (na * nb);
}

/** Euclidean distance: the measure Act 2's equidistance claim is about. */
export function distance(a: Vector, b: Vector): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) ** 2;
  return Math.sqrt(s);
}

/** Every pairwise Euclidean distance, as a square matrix with a zero diagonal. */
export function distanceMatrix(rows: Matrix): Matrix {
  return rows.map((a) => rows.map((b) => distance(a, b)));
}

/** Every pairwise cosine similarity. */
export function cosineMatrix(table: Matrix): Matrix {
  const unit = table.map((r) => {
    const n = norm(r) || 1;
    return r.map((v) => v / n);
  });
  return unit.map((a) => unit.map((b) => a.reduce((s, v, i) => s + v * b[i], 0)));
}

export interface Neighbour {
  index: number;
  similarity: number;
}

/** The k tokens nearest to `i`, itself excluded, most similar first. */
export function neighbours(table: Matrix, i: number, k: number): Neighbour[] {
  const out: Neighbour[] = [];
  for (let j = 0; j < table.length; j++) {
    if (j !== i) out.push({ index: j, similarity: cosineOf(table[i], table[j]) });
  }
  // ties keep token order, as the pipeline's argsort does
  out.sort((a, b) => b.similarity - a.similarity || a.index - b.index);
  return out.slice(0, k);
}

/**
 * The share of a token's nearest neighbours that share its group, averaged.
 *
 * For a token in a group of g members, the g-1 nearest others are counted, so
 * a perfect score means the group is exactly its neighbourhood. Tokens with no
 * group, and groups of one, are skipped: they have no same-group neighbour.
 */
export function purity(table: Matrix, labels: number[]): number {
  const sizes = new Map<number, number>();
  for (const g of labels) if (g >= 0) sizes.set(g, (sizes.get(g) ?? 0) + 1);
  const scores: number[] = [];
  for (let i = 0; i < labels.length; i++) {
    const g = labels[i];
    const size = sizes.get(g) ?? 0;
    if (g < 0 || size < 2) continue;
    const near = neighbours(table, i, size - 1);
    scores.push(near.filter((n) => labels[n.index] === g).length / (size - 1));
  }
  return scores.length ? scores.reduce((a, b) => a + b, 0) / scores.length : NaN;
}

/** What a table carrying no information scores: (g-1)/(V-1), averaged. */
export function chancePurity(labels: number[]): number {
  const sizes = new Map<number, number>();
  for (const g of labels) if (g >= 0) sizes.set(g, (sizes.get(g) ?? 0) + 1);
  const scores: number[] = [];
  for (const g of labels) {
    const size = sizes.get(g) ?? 0;
    if (g >= 0 && size >= 2) scores.push((size - 1) / (labels.length - 1));
  }
  return scores.length ? scores.reduce((a, b) => a + b, 0) / scores.length : NaN;
}
