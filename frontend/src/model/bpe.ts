// Applying a learned merge list, one merge at a time (PLAN.md section 5.2).
//
// The browser never *learns* merges: the list comes from the snapshot, and
// Act 1's Merge button simply applies one more of it. Merges happen inside a
// chunk and never across two, which for text means inside a word; DNA has no
// such boundary, so a sequence is one chunk.
//
// Mirrors src/tokens/tokenizers/bpe.py, and is checked against its goldens.

export type Merge = [string, string];
export type Split = (stream: string) => string[];

/** One chunk: merges may join anything to anything (DNA). */
export const whole: Split = (stream) => [stream];

/** Each word with its leading space (text), as the pipeline's pre-tokenizer cuts it. */
export const words: Split = (stream) => stream.match(/ [^ ]*/g) ?? (stream ? [stream] : []);

function applyOne(piece: string[], [a, b]: Merge): string[] {
  const out: string[] = [];
  for (let i = 0; i < piece.length; i++) {
    if (i + 1 < piece.length && piece[i] === a && piece[i + 1] === b) {
      out.push(a + b);
      i++;
    } else out.push(piece[i]);
  }
  return out;
}

/** `stream` cut by the first k merges; k === null applies all of them. */
export function apply(stream: string, merges: Merge[], k: number | null = null, split: Split = whole): string[] {
  const upto = k === null ? merges.length : Math.max(0, Math.min(k, merges.length));
  const out: string[] = [];
  for (const chunk of split(stream)) {
    let piece = [...chunk];
    for (let i = 0; i < upto; i++) piece = applyOne(piece, merges[i]);
    out.push(...piece);
  }
  return out;
}

/** Where each piece starts in the stream: the cut marks a view draws. */
export function starts(pieces: string[]): number[] {
  const out: number[] = [];
  let at = 0;
  for (const p of pieces) {
    out.push(at);
    at += p.length;
  }
  return out;
}

/** The vocabulary a merge count produces, in first-seen order. */
export function vocabulary(perStream: string[][]): string[] {
  const seen = new Set<string>();
  for (const pieces of perStream) for (const p of pieces) seen.add(p);
  return [...seen];
}
