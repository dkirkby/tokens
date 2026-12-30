// The browser's arithmetic against PyTorch's, through the committed snapshot
// (PLAN.md section 4). If these fail, the page is showing numbers the pipeline
// does not agree with.
import { createHash } from "node:crypto";
import { describe, expect, it } from "vitest";
import { apply, starts, whole, words, type Merge } from "../src/model/bpe";
import { chancePurity, cosineOf, lookup, neighbours, oneHotTimes, project, purity } from "../src/model/embed";
import { gradient, loss, takeStep } from "../src/model/skipgram";
import type { Embedding, StepBatch, VocabTokenization, WindowTokenization } from "../src/model/types";
import { byId, domains, goldens, isVocab, isWindow, manifest, mismatches, readBytes } from "./load";

describe("the snapshot is intact", () => {
  it("every file matches the hash the manifest recorded", () => {
    for (const [rel, want] of Object.entries(manifest.files)) {
      const got = createHash("sha256").update(readBytes(`public/data/${rel}`)).digest("hex");
      expect(`${rel}:${got}`).toBe(`${rel}:${want}`);
    }
  });

  it("names the four domains and the four dimensions", () => {
    expect(manifest.domains).toEqual(["text", "dna", "audio", "image"]);
    expect(manifest.d_stops).toEqual([2, 4, 8, 16]);
  });
});

describe("tokenizations rebuild their streams", () => {
  it.each(["text", "dna"] as const)("%s: every cut lays back down into the stream", (id) => {
    const dom = byId.get(id)!;
    for (const tok of dom.tokenizations.filter(isVocab)) {
      for (const [s, stream] of dom.streams.entries()) {
        const { ids, starts: at } = tok.streams[s];
        const payload = stream.payload as string;
        const out = new Array<string | null>(payload.length).fill(null);
        ids.forEach((t, k) => {
          for (const [j, ch] of [...tok.vocab[t]].entries()) out[at[k] + j] = ch;
        });
        expect(out.join("")).toBe(payload);
      }
    }
  });

  it("overlapping k-mers are lossless but are not a partition", () => {
    const kmers = byId.get("dna")!.tokenizations.filter(isVocab).find((t) => t.name === "kmers")!;
    expect(kmers.partition).toBe(false);
    const codons = byId.get("dna")!.tokenizations.filter(isVocab).find((t) => t.name === "codons")!;
    expect(codons.partition).toBe(true);
    // every base sits in three tokens, so the sequence is three times as long
    expect(kmers.streams[0].ids.length).toBeGreaterThan(2.5 * codons.streams[0].ids.length);
  });
});

describe("BPE in the browser matches the pipeline", () => {
  it.each(["text", "dna"] as const)("%s: the same pieces at every merge count", (id) => {
    const dom = byId.get(id)!;
    const merges = dom.merges as Merge[];
    const split = id === "text" ? words : whole;
    for (const [k, want] of Object.entries(goldens[id].bpe)) {
      const n = k === "all" ? null : Number(k);
      const got = dom.streams.map((s) => apply(s.payload as string, merges, n, split));
      expect({ k, got }).toEqual({ k, got: want });
    }
  });

  it("text: merged to exhaustion, BPE is the word tokenization", () => {
    const dom = byId.get("text")!;
    const bpe = dom.tokenizations.filter(isVocab).find((t) => t.name === "bpe")!;
    const wordsTok = dom.tokenizations.filter(isVocab).find((t) => t.name === "words")!;
    expect(bpe.same_as).toBe("words");
    for (const [s] of dom.streams.entries()) {
      expect(bpe.streams[s].ids.map((i) => bpe.vocab[i])).toEqual(wordsTok.streams[s].ids.map((i) => wordsTok.vocab[i]));
    }
  });

  it("each merge shortens the sequence and never lengthens it", () => {
    const dom = byId.get("text")!;
    const merges = dom.merges as Merge[];
    const stream = dom.streams[0].payload as string;
    let previous = Infinity;
    for (const k of [0, 1, 2, 10, 50, 166, null]) {
      const pieces = apply(stream, merges, k, words);
      expect(pieces.length).toBeLessThanOrEqual(previous);
      expect(pieces.join("")).toBe(stream);
      expect(starts(pieces)[0]).toBe(0);
      previous = pieces.length;
    }
  });
});

describe("embeddings", () => {
  const vocabToks = (): [string, VocabTokenization][] =>
    domains.flatMap((d) => d.tokenizations.filter(isVocab).filter((t) => t.embedding).map((t) => [d.id, t] as [string, VocabTokenization]));

  it("a lookup is the one-hot product, exactly", () => {
    for (const [, tok] of vocabToks()) {
      const table = (tok.embedding as Embedding).trained["8"];
      for (const i of [0, 3, table.length - 1]) {
        expect(oneHotTimes(table, i)).toEqual(lookup(table, [i])[0]);
      }
    }
  });

  it("nearest neighbours and purity match the pipeline", () => {
    for (const [id, tok] of vocabToks()) {
      const g = goldens[id].tokenizations.find((t: { name: string }) => t.name === tok.name);
      const emb = tok.embedding as Embedding;
      for (const [d, want] of Object.entries(g.per_d)) {
        const table = emb.trained[d];
        const w = want as { neighbours: Record<string, number[]>; similarity: Record<string, number[]>; purity: Record<string, number> };
        for (const [i, wantIdx] of Object.entries(w.neighbours)) {
          const got = neighbours(table, Number(i), wantIdx.length);
          expect(`${id}/${tok.name}/d${d}/${i}`).toBe(`${id}/${tok.name}/d${d}/${i}`);
          expect(got.map((n) => n.index)).toEqual(wantIdx);
          expect(mismatches(got.map((n) => n.similarity), w.similarity[i], 1e-5)).toEqual([]);
        }
        for (const [group, wantPurity] of Object.entries(w.purity)) {
          const labels = tok.groups![group].labels;
          expect(100 * purity(table, labels)).toBeCloseTo(wantPurity, 3);
        }
      }
    }
  });

  it("the purity the snapshot reports is the purity of the table it ships", () => {
    for (const [, tok] of vocabToks()) {
      const emb = tok.embedding as Embedding;
      for (const [group, perD] of Object.entries(emb.purity)) {
        for (const [d, want] of Object.entries(perD)) {
          expect(100 * purity(emb.trained[d], tok.groups![group].labels)).toBeCloseTo(want, 3);
        }
      }
      for (const [group, want] of Object.entries(emb.chance)) {
        expect(100 * chancePurity(tok.groups![group].labels)).toBeCloseTo(want, 3);
      }
    }
  });

  it("a random table scores about chance, and the trained one far above it", () => {
    const dna = byId.get("dna")!;
    const codons = dna.tokenizations.filter(isVocab).find((t) => t.name === "codons")!;
    const emb = codons.embedding as Embedding;
    const labels = codons.groups!.amino.labels;
    expect(100 * purity(emb.random["8"], labels)).toBeLessThan(emb.chance.amino + 10);
    expect(100 * purity(emb.trained["8"], labels)).toBeGreaterThan(emb.chance.amino + 30);
  });

  it("the window domains project their features to the pipeline's X", () => {
    for (const id of ["audio", "image"] as const) {
      const dom = byId.get(id)!;
      for (const tok of dom.tokenizations.filter(isWindow)) {
        const g = goldens[id].tokenizations.find((t: { name: string }) => t.name === tok.name);
        for (const [d, want] of Object.entries(g.X)) {
          const got = (tok as WindowTokenization).streams.map((s) => project(tok.pca[d], s.feats));
          expect(mismatches(got, want, 1e-5)).toEqual([]);
        }
      }
    }
  });
});

describe("one gradient step", () => {
  it("the loss and the gradient match PyTorch's autograd", () => {
    for (const dom of domains) {
      for (const tok of dom.tokenizations.filter(isVocab)) {
        if (!tok.step || !tok.embedding) continue;
        const g = goldens[dom.id].tokenizations.find((t: { name: string }) => t.name === tok.name);
        for (const [d, want] of Object.entries(g.step)) {
          const w = want as { loss: number; grad_V: number[][]; after: Record<string, { loss: number; table: number[][] }> };
          const V = tok.embedding.trained[d];
          const U = tok.embedding.output[d];
          const batch = tok.step as StepBatch;
          expect(loss(V, U, batch)).toBeCloseTo(w.loss, 8);
          const grad = gradient(V, U, batch);
          expect(mismatches(grad.V, w.grad_V, 1e-5)).toEqual([]);
          for (const [lr, after] of Object.entries(w.after)) {
            const step = takeStep(V, U, batch, Number(lr));
            expect(step.before).toBeCloseTo(w.loss, 8);
            expect(step.after).toBeCloseTo(after.loss, 8);
            expect(mismatches(step.V, after.table, 1e-5)).toEqual([]);
          }
        }
      }
    }
  });

  it("a step at every offered rate lowers the loss", () => {
    const dom = byId.get("dna")!;
    const codons = dom.tokenizations.filter(isVocab).find((t) => t.name === "codons")!;
    const emb = codons.embedding as Embedding;
    for (const lr of dom.learning_rates!) {
      const step = takeStep(emb.random["8"], emb.random["8"], codons.step as StepBatch, lr);
      expect(step.after).toBeLessThan(step.before);
    }
  });
});

describe("the handoff to ../attention", () => {
  it("one audio cut and one image cut are marked as the one it attends over", () => {
    for (const id of ["audio", "image"] as const) {
      const handoff = byId.get(id)!.tokenizations.filter(isWindow).filter((t) => t.handoff);
      expect(handoff.length).toBe(1);
      expect(handoff[0].size).toBe(id === "audio" ? 1600 : 8);
      expect(handoff[0].n_tokens).toBe(16);
    }
  });

  it("skip-gram agrees with the co-occurrence table once there is room", () => {
    const words = byId.get("text")!.tokenizations.filter(isVocab).find((t) => t.name === "words")!;
    const emb = words.embedding as Embedding;
    expect(emb.procrustes!["2"]).toBeLessThan(0.5);
    expect(emb.procrustes!["8"]).toBeGreaterThan(0.8);
    // and the two tables really are different objects, not the same one shipped twice
    expect(cosineOf(emb.trained["8"][0], emb.ppmi!["8"][0])).not.toBe(1);
  });
});
