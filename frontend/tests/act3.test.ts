// Act 3's claims, checked against the snapshot and the PyTorch goldens.
//
// The Act lets a student change the table, so every number it shows is computed
// in the browser rather than read off. These tests pin the four that matter: the
// map's projection against numpy's, purity against the pipeline's, a gradient
// step against autograd's, and the frame proof's shape — frame 0 far above
// chance, frames 1 and 2 at it.

import { describe, expect, it } from "vitest";
import {
  agreement,
  CURVE_FLOOR,
  curveShare,
  isScored,
  rowAgreement,
  describeProvenance,
  editCell,
  frameProof,
  groupSize,
  hasLearned,
  judge,
  neighbourhood,
  pretrained,
  randomStart,
  restore,
  step,
  stops,
  tokenMap,
} from "../src/model/act3";
import { covariance, map2, symmetricEigen } from "../src/model/pca";
import { DOMAIN_IDS } from "../src/state";
import { byId, goldens, isVocab, mismatches } from "./load";
import type { VocabTokenization } from "../src/model/types";

const tabled = () =>
  DOMAIN_IDS.flatMap((id) =>
    byId
      .get(id)!
      .tokenizations.filter((t): t is VocabTokenization => isVocab(t) && !t.same_as && !!t.embedding)
      .map((t) => ({ id, t })),
  );

describe("the map's projection", () => {
  it("matches numpy, coordinate for coordinate, at every d", () => {
    for (const { id, t } of tabled()) {
      const want = goldens[id].tokenizations.find((g: { name: string }) => g.name === t.name);
      for (const key of Object.keys(t.embedding!.trained)) {
        const got = map2(t.embedding!.trained[key]);
        const bad = mismatches(got.xy, want.per_d[key].map.xy, 1e-5, `${id}/${t.name}/d${key}`);
        expect(bad).toEqual([]);
        expect(got.variance).toBeCloseTo(want.per_d[key].map.variance, 5);
      }
    }
  });

  it("keeps everything at d = 2, where the plane is the embedding", () => {
    for (const { t } of tabled()) {
      const got = map2(t.embedding!.trained["2"]);
      expect(got.exact).toBe(true);
      expect(got.variance).toBe(1);
    }
  });

  it("keeps less as d grows, and never more than all of it", () => {
    for (const { t } of tabled()) {
      for (const key of Object.keys(t.embedding!.trained)) {
        const v = map2(t.embedding!.trained[key]).variance;
        expect(v).toBeGreaterThan(0);
        expect(v).toBeLessThanOrEqual(1 + 1e-12);
      }
    }
  });

  it("is centred: the points have mean zero", () => {
    const t = byId.get("text")!.tokenizations.filter(isVocab).find((x) => x.name === "words")!;
    for (const key of ["2", "8"]) {
      const { xy } = map2(t.embedding!.trained[key]);
      const mx = xy.reduce((s, p) => s + p[0], 0) / xy.length;
      const my = xy.reduce((s, p) => s + p[1], 0) / xy.length;
      expect(mx).toBeCloseTo(0, 8);
      expect(my).toBeCloseTo(0, 8);
    }
  });
});

describe("the eigensolver underneath it", () => {
  it("reproduces a matrix it has decomposed", () => {
    const a = [
      [4, 1, -2],
      [1, 3, 0.5],
      [-2, 0.5, 6],
    ];
    const { values, vectors } = symmetricEigen(a);
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        const got = values.reduce((s, lam, k) => s + lam * vectors[i][k] * vectors[j][k], 0);
        expect(got).toBeCloseTo(a[i][j], 9);
      }
    }
  });

  it("returns orthonormal vectors", () => {
    const { vectors } = symmetricEigen(covariance([[1, 2, 3], [4, 1, 0], [-2, 3, 1], [0, 0, 5]]));
    for (let p = 0; p < 3; p++) {
      for (let q = 0; q < 3; q++) {
        const dot = vectors.reduce((s, row) => s + row[p] * row[q], 0);
        expect(dot).toBeCloseTo(p === q ? 1 : 0, 9);
      }
    }
  });
});

describe("purity of the table on screen", () => {
  it("is the pipeline's number when the table is the pipeline's", () => {
    for (const { t } of tabled()) {
      const group = Object.keys(t.groups ?? {})[0];
      if (!group) continue;
      for (const key of Object.keys(t.embedding!.trained)) {
        const j = judge(t, group, t.embedding!.trained[key], Number(key))!;
        expect(j.now).toBeCloseTo(j.shipped!, 3);
      }
    }
  });

  it("falls to about chance on the random table, for every shipping cut", () => {
    for (const { t } of tabled()) {
      const group = Object.keys(t.groups ?? {})[0];
      if (!group) continue;
      const j = judge(t, group, t.embedding!.random["8"], 8)!;
      expect(j.random).toBeLessThan(j.chance + 12);
    }
  });

  it("calls the random table unlearned and the trained one learned, in every shipping cut", () => {
    for (const { t } of tabled()) {
      const group = Object.keys(t.groups ?? {})[0];
      if (!group) continue;
      for (const key of Object.keys(t.embedding!.trained)) {
        const d = Number(key);
        const rand = judge(t, group, t.embedding!.random[key], d)!;
        // a random table scores a point or two above chance by luck; that is
        // not learning, and the map's copy depends on the distinction
        expect(hasLearned(rand)).toBe(false);
      }
      // the shipped table has learned wherever Stage 0 said it had
      const trained = judge(t, group, t.embedding!.trained["8"], 8)!;
      if (trained.shipped! > trained.chance + 20) expect(hasLearned(trained)).toBe(true);
    }
  });

  it("names one-hot at chance rather than measuring a tie-break", () => {
    const t = byId.get("dna")!.tokenizations.filter(isVocab).find((x) => x.name === "codons")!;
    const j = judge(t, "amino", t.embedding!.trained["8"], 8)!;
    // the snapshot rounds to four decimals; the browser computes in full
    expect(j.chance).toBeCloseTo(t.embedding!.chance.amino, 3);
  });
});

describe("one gradient step", () => {
  it("moves the table the way PyTorch's autograd says, at every rate", () => {
    for (const { id, t } of tabled()) {
      const want = goldens[id].tokenizations.find((g: { name: string }) => g.name === t.name);
      for (const key of Object.keys(t.embedding!.trained)) {
        const w = pretrained(t, Number(key))!;
        for (const lr of byId.get(id)!.learning_rates!) {
          const r = step(w, t.step!, lr);
          const wanted = want.step[key].after[String(lr)];
          expect(r.before).toBeCloseTo(want.step[key].loss, 6);
          expect(r.after).toBeCloseTo(wanted.loss, 6);
          expect(mismatches(r.working.V, wanted.table, 1e-5, `${id}/${t.name}/d${key}/lr${lr}`)).toEqual([]);
        }
      }
    }
  });

  it("leaves the table it stepped from untouched", () => {
    const t = byId.get("text")!.tokenizations.filter(isVocab).find((x) => x.name === "words")!;
    const w = pretrained(t, 8)!;
    const before = w.V.map((r) => r.slice());
    step(w, t.step!, 0.1);
    expect(w.V).toEqual(before);
  });
});

describe("provenance", () => {
  it("reads as a chain, in ../nnintro's wording", () => {
    const t = byId.get("dna")!.tokenizations.filter(isVocab).find((x) => x.name === "codons")!;
    let w = pretrained(t, 8)!;
    expect(describeProvenance(w.prov)).toBe("Pre-trained");
    w = randomStart(t, 8)!;
    expect(describeProvenance(w.prov)).toBe(`Random, seed ${t.embedding!.random_seed}`);
    w = step(w, t.step!, 0.03).working;
    expect(describeProvenance(w.prov)).toBe(`Random, seed ${t.embedding!.random_seed}, then 1 gradient step`);
    w = step(w, t.step!, 0.03).working;
    w = editCell(w, 0, 0, 0.5);
    expect(describeProvenance(w.prov)).toBe(`Random, seed ${t.embedding!.random_seed}, then 2 gradient steps, then 1 edit`);
    expect(w.V[0][0]).toBe(0.5);
  });

  it("Restore puts back what was loaded, numbers and wording alike", () => {
    const t = byId.get("dna")!.tokenizations.filter(isVocab).find((x) => x.name === "codons")!;
    const w = step(editCell(pretrained(t, 8)!, 3, 1, 9), t.step!, 0.1).working;
    const back = restore(w);
    expect(back.V).toEqual(t.embedding!.trained["8"]);
    expect(describeProvenance(back.prov)).toBe("Pre-trained");
  });
});

describe("neighbours", () => {
  it("match the pipeline's, for the probed tokens of every table", () => {
    for (const { id, t } of tabled()) {
      const want = goldens[id].tokenizations.find((g: { name: string }) => g.name === t.name);
      const group = Object.keys(t.groups ?? {})[0];
      const labels = group ? t.groups![group].labels : null;
      for (const key of Object.keys(t.embedding!.trained)) {
        const V = t.embedding!.trained[key];
        for (const [idx, wanted] of Object.entries(want.per_d[key].neighbours as Record<string, number[]>)) {
          const got = neighbourhood(V, labels, Number(idx), wanted.length);
          expect(got.rows.map((r) => r.index)).toEqual(wanted);
        }
      }
    }
  });

  it("name an intruder only when one is actually there", () => {
    const t = byId.get("dna")!.tokenizations.filter(isVocab).find((x) => x.name === "codons")!;
    const labels = t.groups!.amino.labels;
    for (let i = 0; i < t.vocab_size; i++) {
      const k = Math.max(1, groupSize(labels, labels[i]) - 1);
      const n = neighbourhood(t.embedding!.trained["8"], labels, i, k);
      const wrong = n.rows.find((r) => !r.same && r.label >= 0);
      expect(n.intruder).toBe(wrong ? wrong.label : null);
    }
  });

  it("at d = 8 every codon's neighbourhood is its own amino acid, which is why purity is 100", () => {
    const t = byId.get("dna")!.tokenizations.filter(isVocab).find((x) => x.name === "codons")!;
    const labels = t.groups!.amino.labels;
    expect(t.embedding!.purity.amino["8"]).toBe(100);
    for (let i = 0; i < t.vocab_size; i++) {
      if (labels[i] < 0 || groupSize(labels, labels[i]) < 2) continue;
      expect(neighbourhood(t.embedding!.trained["8"], labels, i, groupSize(labels, labels[i]) - 1).intruder).toBeNull();
    }
  });
});

describe("the frame proof", () => {
  it("is frame 0 far above chance and frames 1 and 2 at it", () => {
    const rows = frameProof(byId.get("dna")!, "amino", 8, "codons")!;
    expect(rows.map((r) => r.name)).toEqual(["codons", "codons1", "codons2"]);
    const [f0, f1, f2] = rows;
    expect(f0.purity).toBeGreaterThan(f0.chance + 30);
    expect(f1.purity).toBeLessThan(f1.chance + 2);
    expect(f2.purity).toBeLessThan(f2.chance + 2);
  });

  it("holds at every d the pipeline trained", () => {
    for (const d of byId.get("dna")!.tokenizations.filter(isVocab)[1].embedding!.d_stops) {
      const rows = frameProof(byId.get("dna")!, "amino", d, "codons")!;
      expect(rows[0].purity).toBeGreaterThan(rows[1].purity);
      expect(rows[0].purity).toBeGreaterThan(rows[2].purity);
    }
  });

  it("has nothing to say about a domain with one trained cut", () => {
    expect(frameProof(byId.get("audio")!, "amino", 8, "frames1600")).toBeNull();
  });
});

describe("the agreement card", () => {
  it("exists only where ../attention's own text table does", () => {
    expect(agreement(byId.get("text")!.tokenizations.find((t) => t.name === "words")!, 8)).not.toBeNull();
    expect(agreement(byId.get("text")!.tokenizations.find((t) => t.name === "bpe_half")!, 8)).toBeNull();
    expect(agreement(byId.get("dna")!.tokenizations.find((t) => t.name === "codons")!, 8)).toBeNull();
  });

  it("agrees far better after the rotation than before it, which is why the card explains one", () => {
    const words = byId.get("text")!.tokenizations.find((t) => t.name === "words")!;
    for (const d of [2, 4, 8, 16]) {
      const a = agreement(words, d)!;
      expect(a.procrustes, `d=${d}`).toBeGreaterThan(a.asIs + 0.1);
    }
  });

  it("reports the pipeline's Procrustes number, and it climbs with d", () => {
    const t = byId.get("text")!.tokenizations.find((x) => x.name === "words")!;
    const at = (d: number) => agreement(t, d)!.procrustes;
    expect(at(8)).toBeCloseTo((t as VocabTokenization).embedding!.procrustes!["8"], 9);
    expect(at(8)).toBeGreaterThan(at(2));
    expect(at(8)).toBeGreaterThan(0.8);
  });
});

describe("the d control", () => {
  it("offers exactly the stops each cut was fitted at", () => {
    expect(stops(byId.get("text")!.tokenizations.find((t) => t.name === "words")!)).toEqual([2, 4, 8, 16]);
    expect(stops(byId.get("audio")!.tokenizations.find((t) => t.name === "frames1600")!)).toEqual([2, 4, 8]);
    expect(stops(byId.get("image")!.tokenizations.find((t) => t.name === "patches8")!)).toEqual([2, 4, 8, 16]);
    expect(stops(byId.get("text")!.tokenizations.find((t) => t.name === "chars")!)).toEqual([]);
  });
});

describe("the map's points", () => {
  it("are one per vocabulary entry, carrying their group", () => {
    const t = byId.get("dna")!.tokenizations.filter(isVocab).find((x) => x.name === "codons")!;
    const m = tokenMap(t.embedding!.trained["8"], t.groups!.amino.labels);
    expect(m.points.length).toBe(t.vocab_size);
    expect(m.points.map((p) => p.label)).toEqual(t.groups!.amino.labels);
    expect(m.exact).toBe(false);
  });
});

describe("the d = 2 curve the map explains", () => {
  const cut = (dom: "text" | "dna", name: string) => byId.get(dom)!.tokenizations.find((t) => t.name === name) as VocabTokenization;
  const share = (V: number[][]) => curveShare(tokenMap(V, null).points);

  it("scores a parabola at 1 however it is turned, and a square of points at 0", () => {
    const [c, s] = [Math.cos(0.7), Math.sin(0.7)];
    const bent = Array.from({ length: 21 }, (_, i) => (i - 10) / 10).map((u) => [u, 0.3 * u * u]);
    expect(curveShare(bent.map(([u, v]) => ({ x: c * u - s * v, y: s * u + c * v })))).toBeCloseTo(1, 6);
    expect(curveShare([[0, 0], [0, 1], [1, 0], [1, 1]].map(([x, y]) => ({ x, y })))).toBeCloseTo(0, 6);
  });

  it("is there in the trained tables at d = 2, and gone by d = 4", () => {
    for (const t of [cut("text", "words"), cut("text", "bpe_half"), cut("dna", "codons")]) {
      expect(share(pretrained(t, 2)!.V), t.name).toBeGreaterThan(CURVE_FLOOR);
      expect(share(pretrained(t, 4)!.V), t.name).toBeLessThan(0.5);
    }
  });

  it("is not in the random tables, so training put it there", () => {
    for (const t of [cut("text", "words"), cut("text", "bpe_half"), cut("dna", "codons")])
      expect(share(randomStart(t, 2)!.V), t.name).toBeLessThan(0.2);
  });

  it("is not meaning: frame 2 has the curve and learned no amino acid", () => {
    const t = cut("dna", "codons2");
    expect(share(pretrained(t, 2)!.V)).toBeGreaterThan(CURVE_FLOOR);
    expect(t.embedding!.purity.amino["2"]).toBeLessThan(t.embedding!.chance.amino + 5);
  });
});

describe("a token purity leaves out", () => {
  const labels = (dom: "text" | "dna", name: string, group: string) => {
    const t = byId.get(dom)!.tokenizations.find((x) => x.name === name) as VocabTokenization;
    return { t, L: t.groups![group].labels };
  };

  it("is one with no group, or alone in its group: neither has a score of 0", () => {
    const words = labels("text", "words", "category");
    for (const w of [...byId.get("text")!.corpus!.ambiguous, "the"]) expect(isScored(words.L, words.t.vocab.indexOf(` ${w}`)), w).toBe(false);
    expect(isScored(words.L, words.t.vocab.indexOf(" soprano"))).toBe(true);
    const codons = labels("dna", "codons", "amino");
    for (const c of ["ATG", "TGG", "TAA"]) expect(isScored(codons.L, codons.t.vocab.indexOf(c)), c).toBe(false);
    expect(isScored(codons.L, codons.t.vocab.indexOf("CGC"))).toBe(true);
  });
});

describe("the rotation switch", () => {
  const words = byId.get("text")!.tokenizations.find((t) => t.name === "words") as VocabTokenization;
  it.each([2, 4, 8, 16])("turning the table here reaches the agreement numpy found, d = %i", (d) => {
    const a = agreement(words, d)!;
    expect(rowAgreement(a.turned, a.ppmi)).toBeCloseTo(a.procrustes, 5);
  });
  it("moves no token relative to another", () => {
    const a = agreement(words, 8)!;
    const dist = (M: number[][], i: number, j: number) => Math.hypot(...M[i].map((x, k) => x - M[j][k]));
    for (const [i, j] of [[18, 19], [5, 70], [0, 97]]) expect(dist(a.turned, i, j)).toBeCloseTo(dist(a.trained, i, j), 9);
  });
});
