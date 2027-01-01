// WALKTHROUGH.md sends students to exact states by URL, and quotes numbers it
// says they will see. Both go stale in silence: a renamed cut, a shortened
// stream or a re-trained table leaves the prose confidently wrong, and nothing
// in the build notices. These tests notice.
//
// They check only what the snapshot can settle: that every link resolves to the
// state it spells, and that the figures the guide quotes are the figures the
// model computes. Prose is still the author's problem.
import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { featuresAt, idAdjacency, lookupCheck, pcaAt, offDiagonal, oneHotDistances, rowDistances, sampleTokens, spread, table } from "../src/model/act2";
import { agreement, groupSize, judge, neighbourhood, pretrained, tokenMap } from "../src/model/act3";
import { DOMAIN_IDS, formatHash, parseHash, type Bounds, type DomainId } from "../src/state";
import { project } from "../src/model/embed";
import { isVocab as isVocabSnap } from "../src/model/snapshot";
import type { VocabTokenization, WindowTokenization } from "../src/model/types";
import type { AudioPayload } from "../src/view/tokens/audio";
import type { ImagePayload } from "../src/view/tokens/image";
import { TRUTH_LABEL } from "../src/view/tokens/names";
import { byId } from "./load";

const guide = readFileSync(new URL("../../WALKTHROUGH.md", import.meta.url), "utf8");

const bounds: Bounds = {
  streams: Object.fromEntries(DOMAIN_IDS.map((d) => [d, byId.get(d)!.streams.length])) as Record<DomainId, number>,
  cuts: Object.fromEntries(DOMAIN_IDS.map((d) => [d, byId.get(d)!.tokenizations.map((t) => t.name)])) as Record<DomainId, string[]>,
  tokens: (domain, cut, stream) => {
    const t = byId.get(domain)!.tokenizations.find((x) => x.name === cut)!;
    return isVocabSnap(t) ? t.streams[stream].ids.length : t.n_tokens;
  },
};

const words = byId.get("text")!.tokenizations.find((t) => t.name === "words") as VocabTokenization;
const codons = byId.get("dna")!.tokenizations.find((t) => t.name === "codons") as VocabTokenization;

describe("WALKTHROUGH.md", () => {
  it("links to states that exist", () => {
    const links = [...guide.matchAll(/dkirkby\.github\.io\/tokens\/(#[\w/]+)/g)].map((m) => m[1]);
    expect(links.length).toBeGreaterThan(8);
    for (const link of links) {
      // a hash that does not round-trip names a cut, stream or token the
      // snapshot does not have, and the reader lands somewhere else
      expect(formatHash(parseHash(link, bounds)), link).toBe(link);
    }
  });

  it("quotes the token counts and vocabulary sizes it tabulates", () => {
    const counts: [DomainId, string, number, number | null][] = [
      ["text", "words", 8, 98],
      ["text", "chars", 43, 27],
      ["text", "bpe_half", 18, 131],
      ["dna", "bases", 78, 4],
      ["dna", "codons", 26, 64],
      ["dna", "codons1", 27, 68],
      ["dna", "codons2", 27, 67],
      ["dna", "kmers", 76, 64],
      ["dna", "bpe", 26, 204],
      ["audio", "frames800", 32, null],
      ["audio", "frames1600", 16, null],
      ["audio", "frames3200", 8, null],
      ["image", "patches4", 64, null],
      ["image", "patches8", 16, null],
      ["image", "patches16", 4, null],
    ];
    for (const [domain, cut, n, v] of counts) {
      const t = byId.get(domain)!.tokenizations.find((x) => x.name === cut)!;
      expect(isVocabSnap(t) ? t.streams[0].ids.length : t.n_tokens, `${domain}/${cut} tokens`).toBe(n);
      if (v !== null) expect((t as VocabTokenization).vocab.length, `${domain}/${cut} vocab`).toBe(v);
    }
  });

  it("quotes the BPE curve's ends and its peak", () => {
    const curve = byId.get("text")!.bpe_curve!;
    expect(byId.get("text")!.merges_to_words).toBe(333);
    expect(curve[0].vocab).toBe(27); // the character cut
    expect(curve.at(-1)!.vocab).toBe(98); // the word cut
    const peak = curve.reduce((a, x) => (x.vocab > a.vocab ? x : a));
    expect(peak.vocab).toBe(137);
    expect(peak.k).toBe(201);
  });

  it("quotes Act 2's distances and its exact lookup", () => {
    const s = sampleTokens(words, 0, 1); // t2, soprano
    expect(s.map((i) => words.vocab[i].trim())).toEqual(["soprano", "the", "and", "tenor"]);
    const oh = offDiagonal(oneHotDistances(s, words.vocab.length));
    expect(oh[0]).toBeCloseTo(Math.SQRT2, 4); // "exactly √2 = 1.4142"
    expect(spread(oh)).toBe(0);
    const rd = offDiagonal(rowDistances(table(words, 8)!, s));
    expect(Math.min(...rd)).toBeCloseTo(0.125, 3);
    expect(Math.max(...rd)).toBeCloseTo(3.048, 3);
    expect(spread(rd)).toBeCloseTo(2.923, 3);
    const m = rowDistances(table(words, 8)!, s);
    expect(m[0][3]).toBeCloseTo(0.252, 3); // soprano to tenor
    expect(m[0][1]).toBeCloseTo(2.898, 3); // soprano to the
    expect(lookupCheck(table(words, 8)!, s[0]).maxDiff).toBe(0); // "exactly 0"
  });

  it("quotes Act 3's purity and map figures", () => {
    const expected: [VocabTokenization, string, [number, number, number][]][] = [
      // d, purity, share of the variance the map keeps
      [codons, "amino", [[2, 52.3, 100], [4, 97.2, 79.3], [8, 100.0, 44.1], [16, 100.0, 29.5]]],
      [words, "category", [[8, 75.7, 35.9]]],
    ];
    for (const [tok, group, rows] of expected) {
      for (const [d, purity, kept] of rows) {
        const V = pretrained(tok, d)!.V;
        expect(judge(tok, group, V, d)!.now, `purity d=${d}`).toBeCloseTo(purity, 1);
        expect(100 * tokenMap(V, tok.groups![group].labels).variance, `variance d=${d}`).toBeCloseTo(kept, 1);
      }
    }
    expect(judge(words, "category", pretrained(words, 8)!.V, 8)!.chance).toBeCloseTo(17.5, 1);
    expect(judge(codons, "amino", pretrained(codons, 8)!.V, 8)!.chance).toBeCloseTo(4.7, 1);
    expect(words.embedding!.procrustes!["8"]).toBeCloseTo(0.889, 3);
    expect(agreement(words, 8)!.asIs).toBeCloseTo(0.144, 3); // "as they stand"
  });

  it("quotes the neighbourhoods it prints", () => {
    // CGC's five arginine companions, in the order and to the similarity shown
    const cgc = codons.vocab.indexOf("CGC");
    const near = neighbourhood(pretrained(codons, 8)!.V, codons.groups!.amino.labels, cgc, 5);
    expect(near.rows.map((r) => codons.vocab[r.index])).toEqual(["AGA", "AGG", "CGG", "CGT", "CGA"]);
    expect(near.rows.map((r) => Number(r.similarity.toFixed(3)))).toEqual([0.996, 0.995, 0.994, 0.993, 0.992]);
    expect(near.rows.every((r) => r.same)).toBe(true);

    // soprano: six good neighbours, but 71% over the 17 that purity counts
    const id = words.vocab.indexOf(" soprano");
    const L = words.groups!.category.labels;
    expect(groupSize(L, L[id])).toBe(18);
    const V = pretrained(words, 8)!.V;
    expect(neighbourhood(V, L, id, 6).rows.map((r) => words.vocab[r.index].trim())).toEqual([
      "vocal", "tenor", "choir", "turntable", "album", "melody",
    ]);
    const full = neighbourhood(V, L, id, 17);
    expect(Math.round((100 * full.rows.filter((r) => r.same).length) / full.rows.length)).toBe(71);
    expect(full.rows.filter((r) => !r.same).map((r) => words.vocab[r.index].trim())).toEqual([
      "range", "valley", "glacier", "budget", "peak",
    ]);
  });

  it("quotes the sentences it prints, and the one training sentence", () => {
    const flat = guide.replace(/\s+/g, " ");
    const text = byId.get("text")!;
    for (const i of [0, 1, 2]) expect(flat).toContain((text.streams[i].payload as string).trim());
    expect(flat).toContain(text.corpus!.example.trim());
    expect(flat).toContain(`${text.corpus!.sentences.toLocaleString("en-US")} that everything was trained on`);
  });

  it("says one row serves both rings, and names its neighbours", () => {
    const id = words.vocab.indexOf(" ring");
    expect(id).toBe(5);
    for (const stream of [1, 2]) expect(words.streams[stream].ids[7]).toBe(id); // s2/t8 and s3/t8
    const V = pretrained(words, 8)!.V;
    const L = words.groups!.category.labels;
    const near = neighbourhood(V, L, id, 6).rows;
    expect(near.map((r) => words.vocab[r.index].trim())).toEqual(["oak", "bark", "pitch", "punch", "referee", "boxer"]);
    expect(near[0].similarity).toBeCloseTo(0.7, 3); // "none is closer than 0.700"
    expect(neighbourhood(V, L, words.vocab.indexOf(" soprano"), 1).rows[0].similarity).toBeCloseTo(0.999, 3);
  });

  it("says what the labelled streams hold", () => {
    const clip = byId.get("audio")!.streams[0].payload as AudioPayload;
    const inTen = clip.events.filter((ev) => ev.start === 9 * 1600).map((ev) => [ev.kind, String.fromCharCode(65 + ev.note)]);
    expect(inTen).toEqual([["note", "F"], ["echo", "B"]]);
    // "every echo in this clip comes seven frames after its note"
    const note = new Map(clip.events.filter((ev) => ev.kind === "note").map((ev) => [ev.note, ev.start]));
    const delays = clip.events.filter((ev) => ev.kind === "echo").map((ev) => (ev.start - note.get(ev.note)!) / 1600);
    expect(delays).toEqual([7, 7, 7, 7, 7]);
    const sky = byId.get("image")!.streams[1].payload as ImagePayload;
    expect(sky.objects[10]).toBe("star"); // patch 11
    expect(sky.objects[9]).toBe("galaxy"); // patch 10
    expect(sky.objects.flatMap((o, j) => (o === "star" ? [j + 1] : []))).toEqual([11, 14]);
    expect(sky.objects.filter((o) => o === "cosmic ray").length).toBe(2);
    expect(sky.seeing.toFixed(2)).toBe("1.56");
  });

  it("quotes the star's neighbours", () => {
    const t = byId.get("image")!.tokenizations.find((x) => x.name === "patches8") as WindowTokenization;
    const V = project(pcaAt(t, 8)!, Array.from({ length: t.n_tokens }, (_, j) => featuresAt(t, 1, j)));
    const near = neighbourhood(V, null, 10, 3).rows;
    expect(near.slice(0, 2).map((r) => r.index + 1)).toEqual([14, 10]);
    expect(near[0].similarity).toBeCloseTo(0.874, 3);
    expect(near[1].similarity).toBeCloseTo(0.742, 3);
    expect(near[2].similarity).toBeLessThan(0.2);
  });

  it("quotes the reading-frame figures that make its central point", () => {
    const at = (cut: string, d: number) => {
      const t = byId.get("dna")!.tokenizations.find((x) => x.name === cut) as VocabTokenization;
      return { purity: t.embedding!.purity.amino[String(d)], chance: t.embedding!.chance.amino };
    };
    expect(at("codons", 8).purity).toBeCloseTo(100.0, 1);
    expect(at("codons", 8).chance).toBeCloseTo(4.7, 1);
    expect(at("codons1", 8).purity).toBeCloseTo(2.8, 1);
    expect(at("codons1", 8).chance).toBeCloseTo(4.4, 1);
    expect(at("codons2", 8).purity).toBeCloseTo(4.0, 1);
    expect(at("codons2", 8).chance).toBeCloseTo(4.5, 1);
    // frames 1 and 2 must stay at chance, or the card has no point to make
    expect(at("codons1", 8).purity).toBeLessThan(at("codons1", 8).chance);
    expect(at("codons2", 8).purity).toBeLessThan(at("codons2", 8).chance);
  });

  it("quotes the id-order figures, both halves", () => {
    // the guide prints "48 of 71 pairs, 68%, against 25% by chance" and the DNA
    // equivalent; chance here is the odds two random tokens share a group, which
    // the model computes — it is not one over the number of groups
    for (const [tok, group, same, pairs, pct, chance] of [
      [words, "category", 48, 71, 68, 25],
      [codons, "amino", 25, 57, 44, 6],
    ] as const) {
      const adj = idAdjacency(tok as VocabTokenization, group)!;
      expect(adj.same).toBe(same);
      expect(adj.pairs).toBe(pairs);
      expect(Math.round((100 * adj.same) / adj.pairs)).toBe(pct);
      expect(Math.round(100 * adj.chance)).toBe(chance);
    }
  });

  it("names only cuts and controls that exist", () => {
    // the cut names the guide spells out in a link or a table; the rest it
    // names in prose ("200 ms frames"), which no test can check
    for (const cut of ["chars", "bpe_half", "codons1", "kmers"]) {
      expect(guide, cut).toContain(cut);
      expect(DOMAIN_IDS.some((d) => bounds.cuts[d].includes(cut)), cut).toBe(true);
    }
    // Control labels the guide tells the reader to press, matched against the
    // guide with its line wrapping removed. Each must be a label the student
    // can actually see: "Undo one merge" is only that button's aria-label, and
    // what is on it is "‹", so the guide says "‹".
    const flat = guide.replace(/\s+/g, " ");
    for (const label of ["Merge →", "‹", "All merges", "Characters", "Load pre-trained", "Load random (seed 12345)", "Restore", "Step", "▶ Play clip", "Best rotation", "As trained", ...Object.values(TRUTH_LABEL)]) {
      expect(flat, label).toContain(label);
    }
    // and the other way round: a panel's heading is not a control, so the guide
    // must never tell the reader to click one
    expect(flat).not.toMatch(/(click|press) \*\*(Ids|One-hot|The table|Measurements|Distances|The projection|The map|Neighbours)\*\*/i);
  });
});
