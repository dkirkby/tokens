// Skip-gram's loss and its gradient: what one Step in Act 3 does.
//
//   L = mean over the batch of  -log s(v_c . u_o) - sum_n log s(-v_c . u_n)
//
// The context is a *bag*: nothing here knows where in the window a context
// token sat, which is why this tool can come before position encodings.
// One step at a time, as ../nnintro does: no training loop, no loss curve.
//
// Mirrors src/tokens/embed.py:skipgram_loss and is checked against goldens
// taken from PyTorch's autograd.

import type { Matrix, StepBatch } from "./types";

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
/** log s(x), written so that a large negative x does not underflow. */
const logSigmoid = (x: number) => (x >= 0 ? -Math.log1p(Math.exp(-x)) : x - Math.log1p(Math.exp(x)));

const dot = (a: number[], b: number[]) => a.reduce((s, v, i) => s + v * b[i], 0);
const zeros = (rows: number, cols: number) => Array.from({ length: rows }, () => new Array<number>(cols).fill(0));

export function loss(V: Matrix, U: Matrix, batch: StepBatch): number {
  const { center, context, negatives } = batch;
  let total = 0;
  for (let i = 0; i < center.length; i++) {
    const v = V[center[i]];
    total -= logSigmoid(dot(v, U[context[i]]));
    for (const n of negatives[i]) total -= logSigmoid(-dot(v, U[n]));
  }
  return total / center.length;
}

export interface Gradient {
  V: Matrix;
  U: Matrix;
  loss: number;
}

/** The analytic gradient of `loss`, in the same shapes as V and U. */
export function gradient(V: Matrix, U: Matrix, batch: StepBatch): Gradient {
  const { center, context, negatives } = batch;
  const d = V[0].length;
  const gV = zeros(V.length, d);
  const gU = zeros(U.length, d);
  const B = center.length;
  let total = 0;
  for (let i = 0; i < B; i++) {
    const c = center[i];
    const v = V[c];
    // positive: d/dx -log s(x) = s(x) - 1, with x = v . u_o
    const xo = dot(v, U[context[i]]);
    total -= logSigmoid(xo);
    const go = (sigmoid(xo) - 1) / B;
    for (let k = 0; k < d; k++) {
      gV[c][k] += go * U[context[i]][k];
      gU[context[i]][k] += go * v[k];
    }
    // negatives: d/dx -log s(-x) = s(x)
    for (const n of negatives[i]) {
      const xn = dot(v, U[n]);
      total -= logSigmoid(-xn);
      const gn = sigmoid(xn) / B;
      for (let k = 0; k < d; k++) {
        gV[c][k] += gn * U[n][k];
        gU[n][k] += gn * v[k];
      }
    }
  }
  return { V: gV, U: gU, loss: total / B };
}

export interface Step {
  V: Matrix;
  U: Matrix;
  before: number;
  after: number;
}

/** One full-batch gradient step: W <- W - lr * dL/dW, on both tables. */
export function takeStep(V: Matrix, U: Matrix, batch: StepBatch, lr: number): Step {
  const g = gradient(V, U, batch);
  const nV = V.map((row, i) => row.map((x, k) => x - lr * g.V[i][k]));
  const nU = U.map((row, i) => row.map((x, k) => x - lr * g.U[i][k]));
  return { V: nV, U: nU, before: g.loss, after: loss(nV, nU, batch) };
}
