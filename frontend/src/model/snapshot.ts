// Reading the committed snapshot (PLAN.md section 4).
//
// Every fetch goes through import.meta.env.BASE_URL, because the site is
// served from a sub-path. Nothing here computes: the arithmetic lives in the
// other model/ modules, and the views own none of it.

import type { Domain, DomainId, Manifest, Tokenization, VocabTokenization, WindowTokenization } from "./types";

export interface Snapshot {
  manifest: Manifest;
  domains: Map<DomainId, Domain>;
}

/** Where a snapshot file is served from: the site sits under a sub-path. */
export function dataUrl(path: string): string {
  return `${import.meta.env.BASE_URL}data/${path}`;
}

async function readJson<T>(path: string): Promise<T> {
  const res = await fetch(dataUrl(path));
  if (!res.ok) throw new Error(`cannot read data/${path}: ${res.status}`);
  return (await res.json()) as T;
}

export async function loadSnapshot(): Promise<Snapshot> {
  const manifest = await readJson<Manifest>("manifest.json");
  const domains = new Map<DomainId, Domain>();
  for (const id of manifest.domains) domains.set(id, await readJson<Domain>(`${id}.json`));
  return { manifest, domains };
}

export const isVocab = (t: Tokenization): t is VocabTokenization => t.kind === "vocab";
export const isWindow = (t: Tokenization): t is WindowTokenization => t.kind === "window";

export function tokenization(dom: Domain, name: string): Tokenization {
  const t = dom.tokenizations.find((x) => x.name === name);
  if (!t) throw new Error(`${dom.id} has no tokenization ${name}`);
  return t;
}

/** How many tokens each cut gives a stream, and how big its vocabulary is:
 *  the trade-off Act 1 plots. Every cut is lossless; they differ in cost. */
export function tradeoff(dom: Domain, stream: number): { name: string; title: string; tokens: number; vocab: number }[] {
  return dom.tokenizations.map((t) => ({
    name: t.name,
    title: t.title,
    tokens: isVocab(t) ? t.streams[stream].ids.length : t.n_tokens,
    vocab: isVocab(t) ? t.vocab_size : 0, // a window cut has no vocabulary at all
  }));
}
