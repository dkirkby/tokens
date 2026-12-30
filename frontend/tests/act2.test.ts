// Act 2's claims, checked against the snapshot. Every sentence the Act puts on
// screen rests on one of these: that one-hot says nothing (every pair of rows
// exactly √2 apart), that the matrix product and the lookup are the same thing
// to the last bit, that the d it shows exists for every domain, and that the
// line about id order is true of the vocabulary actually shipped.

import { describe, expect, it } from "vitest";
import {
  extent,
  featuresAt,
  firstGroup,
  idAdjacency,
  idAt,
  lookupCheck,
  offDiagonal,
  oneHotDistances,
  pcaAt,
  pickD,
  PREFERRED_D,
  projected,
  rowDistances,
  sampleTokens,
  sampleWindows,
  spread,
  standardized,
  table,
  tabled,
  windowDistances,
} from "../src/model/act2";
import { distance, distanceMatrix, lookup, oneHot } from "../src/model/embed";
import { DOMAIN_IDS } from "../src/state";
import { byId, isVocab } from "./load";

const vocabCuts = () =>
  DOMAIN_IDS.flatMap((id) => byId.get(id)!.tokenizations.filter(isVocab).map((t) => ({ dom: byId.get(id)!, t })));
const windowCuts = () =>
  DOMAIN_IDS.flatMap((id) => byId.get(id)!.tokenizations.filter((t) => !isVocab(t)).map((t) => ({ dom: byId.get(id)!, t })));

describe("one-hot says nothing", () => {
  it("every pair of distinct one-hot rows is exactly √2 apart, in every vocabulary", () => {
    for (const { t } of vocabCuts()) {
      for (let stream = 0; stream < t.streams.length; stream++) {
        const ids = sampleTokens(t, stream, 0);
        const m = oneHotDistances(ids, t.vocab_size);
        const off = offDiagonal(m);
        expect(off.length).toBe(ids.length * (ids.length - 1));
        // the Act prints this spread and calls a non-zero one a bug
        expect(spread(off)).toBeLessThan(1e-12);
        for (const v of off) expect(v).toBeCloseTo(Math.SQRT2, 12);
      }
    }
  });

  it("and no choice of ids changes that: the whole vocabulary is equidistant", () => {
    const t = byId.get("dna")!.tokenizations.filter(isVocab).find((x) => x.name === "codons")!;
    const rows = Array.from({ length: t.vocab_size }, (_, i) => oneHot(i, t.vocab_size));
    for (let i = 0; i < rows.length; i++) {
      for (let j = 0; j < rows.length; j++) {
        expect(distance(rows[i], rows[j])).toBeCloseTo(i === j ? 0 : Math.SQRT2, 12);
      }
    }
  });

  it("a table's rows are not equidistant, which is the contrast the panel draws", () => {
    for (const { t } of vocabCuts()) {
      const E = table(t, PREFERRED_D);
      if (!E) continue;
      const ids = sampleTokens(t, 0, 0);
      const off = offDiagonal(rowDistances(E, ids));
      expect(spread(off)).toBeGreaterThan(0.01);
    }
  });
});

describe("the lookup is the matrix product", () => {
  it("they agree exactly — not nearly — for every row of every trained table", () => {
    for (const { t } of vocabCuts()) {
      for (const key of Object.keys(t.embedding?.trained ?? {})) {
        const E = table(t, Number(key))!;
        for (let i = 0; i < E.length; i++) {
          // the Act says "exactly" and calls anything else a bug, so test for 0
          expect(lookupCheck(E, i).maxDiff).toBe(0);
        }
      }
    }
  });

  it("every id a stream uses indexes a row of the table it is shown with", () => {
    for (const { t } of vocabCuts()) {
      const E = table(t, PREFERRED_D);
      if (!E) continue;
      expect(E.length).toBe(t.vocab_size);
      for (let stream = 0; stream < t.streams.length; stream++) {
        for (const id of t.streams[stream].ids) {
          expect(id).toBeGreaterThanOrEqual(0);
          expect(id).toBeLessThan(E.length);
        }
      }
    }
  });
});

describe("the dimension the Act shows", () => {
  it("is 8, and every trained table and every PCA has it", () => {
    for (const { t } of vocabCuts()) {
      const keys = Object.keys(t.embedding?.trained ?? {});
      if (keys.length) expect(pickD(keys)).toBe(PREFERRED_D);
    }
    for (const { t } of windowCuts()) {
      expect(pickD(Object.keys(t.pca))).toBe(PREFERRED_D);
      expect(pcaAt(t, PREFERRED_D)).not.toBeNull();
    }
  });

  it("falls back to the largest stop there is when 8 is missing", () => {
    expect(pickD(["2", "4"])).toBe(4);
    expect(pickD([])).toBe(0);
    expect(pickD(["2", "4", "8", "16"])).toBe(8);
  });
});

describe("which cuts ship a table", () => {
  it("the discrete domains have some and the continuous ones none", () => {
    expect(tabled(byId.get("text")!).map((t) => t.name)).toEqual(["bpe_half", "words"]);
    expect(tabled(byId.get("dna")!).map((t) => t.name)).toEqual(["codons", "codons1", "codons2"]);
    expect(tabled(byId.get("audio")!)).toEqual([]);
    expect(tabled(byId.get("image")!)).toEqual([]);
  });

  it("never lists a cut that is only another cut under a second name", () => {
    for (const id of DOMAIN_IDS) {
      for (const t of tabled(byId.get(id)!)) expect(t.same_as).toBeUndefined();
    }
  });

  it("a cut without one still has ids and a vocabulary, so the first two panels hold", () => {
    const chars = byId.get("text")!.tokenizations.filter(isVocab).find((t) => t.name === "chars")!;
    expect(table(chars, PREFERRED_D)).toBeNull();
    expect(chars.vocab_size).toBeGreaterThan(0);
    expect(idAt(chars, 0, 0)).toBeGreaterThanOrEqual(0);
  });
});

describe("the sentence about id order", () => {
  it("is measured against chance, and both discrete domains beat it", () => {
    for (const id of ["text", "dna"] as const) {
      const dom = byId.get(id)!;
      for (const t of tabled(dom)) {
        const group = firstGroup(t)!;
        const adj = idAdjacency(t, group)!;
        expect(adj.pairs).toBeGreaterThan(0);
        expect(adj.same / adj.pairs).toBeGreaterThan(adj.chance);
      }
    }
  });

  it("gives nothing for a cut that carries no groups", () => {
    const bases = byId.get("dna")!.tokenizations.filter(isVocab).find((t) => t.name === "bases")!;
    expect(firstGroup(bases)).toBeNull();
    expect(idAdjacency(bases, "amino")).toBeNull();
  });
});

describe("the handful of tokens the matrices use", () => {
  it("starts at the selected one, never repeats, and fits", () => {
    const t = byId.get("text")!.tokenizations.filter(isVocab).find((x) => x.name === "words")!;
    for (let j = 0; j < t.streams[0].ids.length; j++) {
      const ids = sampleTokens(t, 0, j, 5);
      expect(ids[0]).toBe(idAt(t, 0, j));
      expect(new Set(ids).size).toBe(ids.length);
      expect(ids.length).toBeLessThanOrEqual(5);
    }
  });

  it("clamps a token index past the end of the stream", () => {
    const t = byId.get("dna")!.tokenizations.filter(isVocab).find((x) => x.name === "codons")!;
    const n = t.streams[0].ids.length;
    expect(idAt(t, 0, n + 99)).toBe(t.streams[0].ids[n - 1]);
  });

  it("window samples likewise, and stay inside the stream", () => {
    for (const { t } of windowCuts()) {
      const idx = sampleWindows(t, 2);
      expect(idx[0]).toBe(Math.min(2, t.n_tokens - 1));
      expect(new Set(idx).size).toBe(idx.length);
      for (const j of idx) expect(j).toBeLessThan(t.n_tokens);
    }
  });
});

describe("the continuous route", () => {
  it("standardising then projecting gives d numbers from n_features", () => {
    for (const { t } of windowCuts()) {
      const pca = pcaAt(t, PREFERRED_D)!;
      const f = featuresAt(t, 0, 0);
      expect(f.length).toBe(t.n_features);
      expect(standardized(pca, f).length).toBe(t.n_features);
      expect(projected(pca, f).length).toBe(PREFERRED_D);
      expect(extent(pca.components)).toMatchObject({ rows: t.n_features, cols: PREFERRED_D });
    }
  });

  it("windows are not equidistant: the panel's whole point against one-hot", () => {
    for (const { t } of windowCuts()) {
      const pca = pcaAt(t, PREFERRED_D)!;
      const idx = sampleWindows(t, 0);
      const off = offDiagonal(windowDistances(pca, t, 0, idx));
      expect(spread(off)).toBeGreaterThan(0.01);
    }
  });

  it("standardising is exactly what project does first", () => {
    const t = byId.get("audio")!.tokenizations.filter((x) => !isVocab(x))[0];
    const pca = pcaAt(t, PREFERRED_D)!;
    const f = featuresAt(t, 0, 0);
    const z = standardized(pca, f);
    const byHand = pca.components[0].map((_, c) => z.reduce((acc, zf, r) => acc + zf * pca.components[r][c], 0));
    projected(pca, f).forEach((v, c) => expect(v).toBeCloseTo(byHand[c], 10));
  });
});

describe("distances as a matrix", () => {
  it("are symmetric with a zero diagonal", () => {
    const m = distanceMatrix(lookup(table(byId.get("dna")!.tokenizations.filter(isVocab)[1], PREFERRED_D)!, [0, 1, 2, 3]));
    for (let i = 0; i < m.length; i++) {
      expect(m[i][i]).toBe(0);
      for (let j = 0; j < m.length; j++) expect(m[i][j]).toBeCloseTo(m[j][i], 12);
    }
  });
});
