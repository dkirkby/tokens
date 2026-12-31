// How a token is named on screen, per domain and per cut. Numbered from 1, as
// in the hash. The names come from the snapshot's own vocabulary and titles —
// nothing here hard-codes what a piece of a stream is called.

import { isVocab, tokenization } from "../../model/snapshot";
import type { Domain } from "../../model/types";

/** What one piece of this stream is called, under this cut. */
export function tokenNoun(dom: Domain, cut: string): string {
  if (dom.kind === "audio") return "frame";
  if (dom.kind === "image") return "patch";
  if (dom.kind === "dna") return cut === "bases" ? "base" : cut.startsWith("codons") ? "codon" : cut === "kmers" ? "3-mer" : "piece";
  return cut === "chars" ? "character" : cut === "words" ? "word" : "piece";
}

/** More than one of them: "patches", not "patchs"; "categories", not "categorys". */
export function plural(noun: string): string {
  if (/[^aeiou]y$/.test(noun)) return `${noun.slice(0, -1)}ies`;
  return /(ch|sh|s|x|z)$/.test(noun) ? `${noun}es` : `${noun}s`;
}

/** The text drawn on the token itself: what the piece actually is. A leading
 *  space is shown as a visible marker, because in text it is part of the token. */
export function tokenLabel(dom: Domain, cut: string, stream: number, j: number): string {
  const tok = tokenization(dom, cut);
  if (!isVocab(tok)) return `#${j + 1}`;
  const piece = tok.vocab[tok.streams[stream].ids[j]];
  return dom.kind === "text" ? piece.replace(/ /g, "␣") : piece;
}

/** The long name, for an ARIA label or a tooltip. */
export function tokenName(dom: Domain, cut: string, stream: number, j: number): string {
  const noun = tokenNoun(dom, cut);
  const tok = tokenization(dom, cut);
  if (!isVocab(tok)) return `${noun} ${j + 1}`;
  const id = tok.streams[stream].ids[j];
  return `${noun} ${j + 1}: “${tokenLabel(dom, cut, stream, j)}”, id ${id}`;
}

/** The button that shows what the program that made a stream put in it. */
export const TRUTH_LABEL = { audio: "Label notes and echoes", image: "Perfect seeing, with labels" } as const;
