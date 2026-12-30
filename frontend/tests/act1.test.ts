// Act 1's claims, checked against the snapshot: that every cut rebuilds its
// stream, that applying merges agrees with the pipeline, and that the numbers
// the plot and the cards show are the ones the corpus actually has.

import { describe, expect, it } from "vitest";
import {
  costAxis,
  costCurve,
  costPoints,
  defaultMerges,
  isLive,
  liveCutName,
  mergeCount,
  mergedCut,
  nextMerge,
  offeredCuts,
  roundTrip,
  shippedCut,
} from "../src/model/act1";
import { DOMAIN_IDS } from "../src/state";
import { summaryLine } from "../src/view/shell";
import { byId, isVocab } from "./load";

const text = byId.get("text")!;
const dna = byId.get("dna")!;

describe("every cut rebuilds its stream", () => {
  it("the shipped cuts do, for every stream and every domain", () => {
    for (const id of ["text", "dna"] as const) {
      const dom = byId.get(id)!;
      for (const tok of dom.tokenizations) {
        for (const [i, stream] of dom.streams.entries()) {
          expect(roundTrip(shippedCut(tok, i), stream.payload as string)).toBe(true);
        }
      }
    }
  });

  it("and so does a live cut at every merge count, which is what Act 1 claims", () => {
    for (const dom of [text, dna]) {
      const total = dom.merges!.length;
      for (const k of [0, 1, 7, Math.floor(total / 2), total - 1, total]) {
        for (const [i, stream] of dom.streams.entries()) {
          expect(roundTrip(mergedCut(dom, i, k), stream.payload as string)).toBe(true);
        }
      }
    }
  });

  it("window cuts tile their stream exactly, with nothing left over", () => {
    for (const id of ["audio", "image"] as const) {
      const dom = byId.get(id)!;
      for (const tok of dom.tokenizations) {
        if (isVocab(tok)) throw new Error("expected window cuts");
        const covered = tok.n_tokens * (id === "audio" ? tok.size : tok.size * tok.size);
        const whole = id === "audio" ? (dom.streams[0].payload as { samples: number }).samples : dom.image_size! ** 2;
        expect(covered).toBe(whole);
      }
    }
  });
});

describe("the Merge button", () => {
  it("never lengthens the sequence, and ends where the snapshot's stop is", () => {
    const total = text.merges!.length;
    let last = Infinity;
    for (let k = 0; k <= total; k += 7) {
      const n = mergedCut(text, 0, k).n;
      expect(n).toBeLessThanOrEqual(last);
      last = n;
    }
    // the shipped halfway stop is exactly the halfway merge count
    const half = text.tokenizations.find((t) => t.name === "bpe_half")!;
    if (!isVocab(half)) throw new Error("expected a vocabulary cut");
    expect(mergedCut(text, 0, defaultMerges(text)).n).toBe(half.streams[0].ids.length);
  });

  it("applied to exhaustion on text, it is the word cut", () => {
    const words = text.tokenizations.find((t) => t.name === "words")!;
    if (!isVocab(words)) throw new Error("expected a vocabulary cut");
    for (const [i] of text.streams.entries()) {
      const live = mergedCut(text, i, text.merges!.length).pieces!;
      expect(live).toEqual(words.streams[i].ids.map((id) => words.vocab[id]));
    }
  });

  it("the next merge is reported only where it really occurs", () => {
    for (let k = 0; k < 40; k++) {
      const next = nextMerge(text, 0, k)!;
      const before = mergedCut(text, 0, k).n;
      const after = mergedCut(text, 0, k + 1).n;
      expect(before - after).toBe(next.hits); // each join removes exactly one piece
    }
    expect(nextMerge(text, 0, text.merges!.length)).toBe(null);
  });

  it("the counter is clamped to the list, whatever it is handed", () => {
    expect(mergeCount(text, -5)).toBe(0);
    expect(mergeCount(text, 99999)).toBe(text.merges!.length);
    expect(mergeCount(text, null)).toBe(defaultMerges(text));
    expect(mergeCount(byId.get("audio")!, 7)).toBe(0); // no merge list at all
  });

  it("drives exactly one cut per domain, and none where there are no merges", () => {
    expect(liveCutName(text)).toBe("bpe_half");
    expect(liveCutName(dna)).toBe("bpe");
    for (const id of ["audio", "image"] as const) {
      expect(liveCutName(byId.get(id)!)).toBe(null);
      for (const t of byId.get(id)!.tokenizations) expect(isLive(byId.get(id)!, t.name)).toBe(false);
    }
  });
});

describe("what the cards and the plot say", () => {
  it("offers each distinct cut once: BPE merged out is the word cut, not a second choice", () => {
    expect(offeredCuts(text).map((t) => t.name)).toEqual(["chars", "bpe_half", "words"]);
    expect(offeredCuts(dna).map((t) => t.name)).toEqual(["bases", "codons", "codons1", "codons2", "kmers", "bpe"]);
    for (const id of DOMAIN_IDS) {
      const dom = byId.get(id)!;
      expect(offeredCuts(dom).length).toBeGreaterThan(0);
      expect(costPoints(dom, 0).length).toBe(offeredCuts(dom).length);
    }
  });

  it("the BPE point is the curve read at the merge count, and nothing else moves", () => {
    const curve = costCurve(text);
    for (const k of [0, 50, 166, 333]) {
      const live = costPoints(text, k).find((p) => p.live)!;
      expect(live.tokens).toBe(curve[k].tokens);
      expect(live.cost).toBe(curve[k].cost);
    }
    const fixed = (k: number) => costPoints(text, k).filter((p) => !p.live);
    expect(fixed(0)).toEqual(fixed(333));
  });

  it("the curve's ends are the character cut and the word cut, exactly", () => {
    const curve = costCurve(text);
    const by = Object.fromEntries(costPoints(text, 0).map((p) => [p.name, p]));
    expect(curve[0]).toEqual({ tokens: by.chars.tokens, cost: by.chars.cost });
    expect(curve[curve.length - 1]).toEqual({ tokens: by.words.tokens, cost: by.words.cost });
  });

  it("the vocabulary really does peak and fall on text, which the note claims", () => {
    const curve = costCurve(text);
    const peak = curve.reduce((b, p, i) => (p.cost > curve[b].cost ? i : b), 0);
    expect(peak).toBeGreaterThan(0);
    expect(peak).toBeLessThan(curve.length - 1); // interior: it rises, then falls
    expect(curve[peak].cost).toBeGreaterThan(curve[curve.length - 1].cost);
  });

  it("and does not on DNA, where the note must stay silent about it", () => {
    const curve = costCurve(dna);
    const peak = curve.reduce((b, p, i) => (p.cost > curve[b].cost ? i : b), 0);
    expect(peak).toBe(curve.length - 1);
  });

  it("the three DNA frames cut just as cleanly, which is the promise Act 3 answers", () => {
    const frames = costPoints(dna, 0).filter((p) => p.name.startsWith("codons"));
    expect(frames.length).toBe(3);
    for (const f of frames) expect(Math.abs(f.tokens - frames[0].tokens)).toBeLessThan(2);
    for (const f of frames) expect(Math.abs(f.cost - frames[0].cost)).toBeLessThanOrEqual(4);
  });

  it("a window cut's cost is what it covers, and audio's descriptor count never moves", () => {
    expect(costAxis(byId.get("audio")!).short).toBe("samples");
    expect(costAxis(byId.get("image")!).short).toBe("pixels");
    expect(costAxis(text).short).toBe("|V|");
    const widths = new Set(byId.get("audio")!.tokenizations.map((t) => (isVocab(t) ? -1 : t.n_features)));
    expect(widths).toEqual(new Set([8])); // every frame length, the same 8 descriptors
    const audio = costPoints(byId.get("audio")!, 0);
    expect(audio.map((p) => p.cost)).toEqual([800, 1600, 3200]);
    // more tokens, less in each: the product is the whole stream every time
    for (const p of audio) expect(p.tokens * p.cost).toBe(25600);
  });

  it("every corpus token count the cards show is the pipeline's, not this sample's", () => {
    for (const id of ["text", "dna"] as const) {
      const dom = byId.get(id)!;
      for (const p of costPoints(dom, defaultMerges(dom))) {
        if (p.live) continue;
        const tok = dom.tokenizations.find((t) => t.name === p.name)!;
        if (!isVocab(tok)) continue;
        expect(p.tokens).toBe(tok.corpus_tokens);
        expect(p.cost).toBe(tok.vocab_size);
      }
    }
  });
});

describe("the merge counter belongs to Act 1", () => {
  it("Acts 2 and 3 describe the stop the snapshot ships, however far it was wound", () => {
    const st = { cut: "bpe_half", stream: 0, merges: 300 };
    expect(summaryLine(text, { ...st, act: 1 })).toContain("after 300 merges");
    for (const act of [2, 3]) {
      const line = summaryLine(text, { ...st, act });
      expect(line).not.toContain("merges");
      expect(line).toContain("vocabulary of 131"); // the trained table's own vocabulary
    }
  });
});
