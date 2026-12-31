// The map's projection (PLAN.md §5.4).
//
// Mirrors src/tokens/embed.py:map2 and is checked against its goldens.
//
// The browser needs its own, rather than a projection shipped in the snapshot,
// because the table on screen may be the random one, or one the student has
// edited, or one that has taken a gradient step — and the pipeline cannot have
// projected a table that did not exist when it ran. Act 3's map is therefore
// computed here, every time, from whatever table is loaded.
//
// The covariance is at most 16 by 16, which is small enough for the Jacobi
// rotation method: no library, and machine precision in a few sweeps.

import type { Matrix, Vector } from "./types";

/** Eigenvalues and eigenvectors of a symmetric matrix, by Jacobi rotations.
 *  `vectors[i][j]` is component i of eigenvector j. */
export function symmetricEigen(input: Matrix, sweeps = 80): { values: Vector; vectors: Matrix } {
  const n = input.length;
  const a = input.map((r) => r.slice());
  const v: Matrix = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < sweeps; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] * a[p][q];
    if (off <= 1e-30) break;
    for (let p = 0; p < n; p++) {
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(a[p][q]) < 1e-300) continue;
        // the rotation that zeroes a[p][q]
        const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const sign = theta >= 0 ? 1 : -1;
        const t = sign / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const kp = a[k][p];
          const kq = a[k][q];
          a[k][p] = c * kp - s * kq;
          a[k][q] = s * kp + c * kq;
        }
        for (let k = 0; k < n; k++) {
          const pk = a[p][k];
          const qk = a[q][k];
          a[p][k] = c * pk - s * qk;
          a[q][k] = s * pk + c * qk;
        }
        for (let k = 0; k < n; k++) {
          const kp = v[k][p];
          const kq = v[k][q];
          v[k][p] = c * kp - s * kq;
          v[k][q] = s * kp + c * kq;
        }
      }
    }
  }
  return { values: a.map((row, i) => row[i]), vectors: v };
}

/** The column means of a set of rows. */
export function columnMeans(rows: Matrix): Vector {
  const d = rows[0].length;
  const mean = new Array<number>(d).fill(0);
  for (const r of rows) for (let j = 0; j < d; j++) mean[j] += r[j] / rows.length;
  return mean;
}

/** The covariance of centred rows, with numpy's divisor of n − 1. */
export function covariance(centered: Matrix): Matrix {
  const n = centered.length;
  const d = centered[0].length;
  const denom = Math.max(1, n - 1);
  const cov: Matrix = Array.from({ length: d }, () => new Array<number>(d).fill(0));
  for (const r of centered) {
    for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) cov[i][j] += (r[i] * r[j]) / denom;
  }
  return cov;
}

export interface Map2 {
  xy: [number, number][];
  /** The share of the rows' variance these two directions keep: 1 when d ≤ 2,
   *  where the plane *is* the embedding and nothing is projected away. */
  variance: number;
  exact: boolean;
}

/**
 * The tokens as a 2-D scatter.
 *
 * At d = 2 the plane is the embedding, so the coordinates are the embedding's
 * own, centred. Above that it is the first two principal components.
 *
 * An eigenvector is defined only up to its sign, so the sign is pinned the way
 * scikit-learn and the pipeline pin it — the largest-magnitude entry of each
 * component is made positive — which is what makes the goldens comparable
 * coordinate for coordinate rather than only up to a reflection.
 */
export function map2(rows: Matrix): Map2 {
  const d = rows[0].length;
  const mean = columnMeans(rows);
  const centered = rows.map((r) => r.map((x, j) => x - mean[j]));
  if (d <= 2) return { xy: centered.map((r) => [r[0], r[1] ?? 0]), variance: 1, exact: true };

  const { values, vectors } = symmetricEigen(covariance(centered));
  const order = values.map((_, i) => i).sort((a, b) => values[b] - values[a]);
  const comps = order.slice(0, 2).map((col) => {
    const column = vectors.map((row) => row[col]);
    let at = 0;
    for (let i = 1; i < column.length; i++) if (Math.abs(column[i]) > Math.abs(column[at])) at = i;
    return column[at] < 0 ? column.map((x) => -x) : column;
  });
  const total = values.reduce((s, x) => s + x, 0);
  const kept = total > 1e-12 ? (values[order[0]] + values[order[1]]) / total : 0;
  const xy = centered.map((r) => [dot(r, comps[0]), dot(r, comps[1])] as [number, number]);
  return { xy, variance: kept, exact: false };
}

function dot(a: Vector, b: Vector): number {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}

/** Each column with its mean taken out. */
export function centred(M: Matrix): Matrix {
  const mean = columnMeans(M);
  return M.map((r) => r.map((x, j) => x - mean[j]));
}

/**
 * A turned, or turned and mirrored, to match B as well as it can be: the
 * Procrustes solution embed.procrustes_similarity finds with numpy's SVD.
 *
 * With AᵀB = UΣVᵀ the best orthogonal matrix is UVᵀ, and V and Σ² are the
 * eigenvectors and eigenvalues of (AᵀB)ᵀ(AᵀB), so the Jacobi routine is enough.
 */
export function turnOnto(A: Matrix, B: Matrix): Matrix {
  const d = A[0].length;
  const M: Matrix = Array.from({ length: d }, (_, i) => Array.from({ length: d }, (_, j) => A.reduce((t, r, k) => t + r[i] * B[k][j], 0)));
  const MtM: Matrix = Array.from({ length: d }, (_, i) => Array.from({ length: d }, (_, j) => M.reduce((t, r) => t + r[i] * r[j], 0)));
  const { values, vectors: V } = symmetricEigen(MtM);
  const U: Matrix = M.map((r) => values.map((lam, k) => r.reduce((t, x, j) => t + x * V[j][k], 0) / Math.sqrt(lam)));
  const R: Matrix = U.map((u) => V.map((v) => u.reduce((t, x, k) => t + x * v[k], 0)));
  return A.map((r) => R[0].map((_, j) => r.reduce((t, x, i) => t + x * R[i][j], 0)));
}
