// Reads the committed snapshot and the golden fixtures off disk.
import { readFileSync } from "node:fs";
import type { Domain, DomainId, Manifest, Tokenization, VocabTokenization, WindowTokenization } from "../src/model/types";

const root = new URL("../", import.meta.url);

export function readJson<T>(rel: string): T {
  return JSON.parse(readFileSync(new URL(rel, root), "utf8")) as T;
}

export function readBytes(rel: string): Uint8Array {
  return readFileSync(new URL(rel, root));
}

export const manifest = readJson<Manifest>("public/data/manifest.json");
export const domains: Domain[] = manifest.domains.map((id) => readJson<Domain>(`public/data/${id}.json`));
export const byId = new Map<DomainId, Domain>(domains.map((d) => [d.id, d]));

// deno-lint-ignore no-explicit-any
export type Golden = any;
export const goldens: Record<string, Golden> = Object.fromEntries(
  manifest.domains.map((id) => [id, readJson<Golden>(`tests/fixtures/${id}.golden.json`)]),
);

export const isVocab = (t: Tokenization): t is VocabTokenization => t.kind === "vocab";
export const isWindow = (t: Tokenization): t is WindowTokenization => t.kind === "window";

/** Paths where two nested numeric structures differ by more than tol. */
export function mismatches(got: unknown, want: unknown, tol = 1e-6, path = ""): string[] {
  if (Array.isArray(want)) {
    if (!Array.isArray(got) || got.length !== want.length) return [`${path}: length`];
    return want.flatMap((w, i) => mismatches(got[i], w, tol, `${path}[${i}]`));
  }
  if (typeof want === "number") {
    const g = got as number;
    if (!Number.isFinite(g) || Math.abs(g - want) > tol + tol * Math.abs(want)) {
      return [`${path}: ${g} != ${want}`];
    }
  }
  return [];
}
