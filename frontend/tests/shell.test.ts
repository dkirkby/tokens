// The DOM-free parts of the shell: the state rules, the URL hash, the WAV
// reader, the sky field's display stretch and the span layout the cut marks use.

import { describe, expect, it } from "vitest";
import { envelope, parseWav } from "../src/model/wav";
import { isVocab as isVocabSnap } from "../src/model/snapshot";
import {
  DEFAULT_STATE,
  DOMAIN_IDS,
  formatHash,
  OPENING_CUT,
  parseHash,
  reduce,
  Store,
  type Bounds,
  type DomainId,
  type State,
} from "../src/state";
import { grayLevels, whiteLevel } from "../src/view/tokens/image";
import { lowInCell, objectText, type ImagePayload } from "../src/view/tokens/image";
import { spanRows, tokenAt } from "../src/view/tokens/sequence";
import { shippedCut } from "../src/model/act1";
import { byId, domains, manifest, readBytes } from "./load";

const bounds: Bounds = {
  streams: Object.fromEntries(DOMAIN_IDS.map((d) => [d, byId.get(d)!.streams.length])) as Record<DomainId, number>,
  cuts: Object.fromEntries(DOMAIN_IDS.map((d) => [d, byId.get(d)!.tokenizations.map((t) => t.name)])) as Record<DomainId, string[]>,
  tokens: (domain, cut, stream) => {
    const t = byId.get(domain)!.tokenizations.find((x) => x.name === cut)!;
    return isVocabSnap(t) ? t.streams[stream].ids.length : t.n_tokens;
  },
};

describe("URL hash", () => {
  it("round-trips every state the shell can reach", () => {
    for (const domain of DOMAIN_IDS) {
      for (const act of [1, 2, 3] as const) {
        for (let stream = 0; stream < bounds.streams[domain]; stream++) {
          for (const cut of bounds.cuts[domain]) {
            const last = bounds.tokens(domain, cut, stream) - 1;
            for (const token of [null, 0, last]) {
              const s: State = { act, domain, stream, cut, token, merges: null };
              expect(parseHash(formatHash(s), bounds)).toEqual(s);
            }
          }
        }
      }
    }
  });

  it("reads the numbers that are on screen, counting from 1", () => {
    expect(formatHash({ act: 2, domain: "dna", stream: 1, cut: "codons", token: 4, merges: null })).toBe("#act2/dna/s2/t5");
    expect(parseHash("#act2/dna/s2/t5", bounds)).toEqual({ act: 2, domain: "dna", stream: 1, cut: "codons", token: 4, merges: null });
    expect(parseHash("#act1/dna/s2/kmers/t5", bounds).cut).toBe("kmers");
  });

  // PLAN §8's manual QA checklist asks the user to paste these. A renamed cut
  // or a shortened stream would leave them pointing somewhere else in silence,
  // and the checklist would quietly stop testing what it says it tests.
  it("round-trips the hashes the QA checklist quotes", () => {
    for (const h of ["#act1/dna/s2/codons1", "#act2/text/s1/bpe_half/t3", "#act3/image/s4/patches16/t3"]) {
      expect(formatHash(parseHash(h, bounds))).toBe(h);
    }
  });

  it("leaves out the opening cut, and names any other", () => {
    for (const domain of DOMAIN_IDS) {
      expect(formatHash({ ...DEFAULT_STATE, domain, cut: OPENING_CUT[domain] })).not.toContain(OPENING_CUT[domain]);
      const other = bounds.cuts[domain].find((c) => c !== OPENING_CUT[domain])!;
      expect(formatHash({ ...DEFAULT_STATE, domain, cut: other })).toContain(`/${other}`);
    }
  });

  it("falls back part by part, so a hand-edited link still opens", () => {
    expect(parseHash("", bounds)).toEqual(DEFAULT_STATE);
    expect(parseHash("#act9/text", bounds)).toEqual({ ...DEFAULT_STATE, act: DEFAULT_STATE.act });
    expect(parseHash("#act2/nope/s3", bounds)).toEqual({ ...DEFAULT_STATE, act: 2 }); // no domain: nothing after it counts
    expect(parseHash("#act1/text/s99", bounds).stream).toBe(0);
    expect(parseHash("#act1/text/woof", bounds).cut).toBe(OPENING_CUT.text);
    expect(parseHash("#act1/text/t9999", bounds).token).toBe(null);
  });

  it("reads a token against the cut it lands in, whatever the order", () => {
    // chars gives far more tokens than words, so t30 is valid under one and not the other
    const chars = parseHash("#act1/text/s1/t30/chars", bounds);
    expect(chars.token).toBe(29);
    expect(parseHash("#act1/text/s1/t30/words", bounds).token).toBe(null);
  });
});

describe("the state rules", () => {
  it("clears the token whenever the pieces change under it", () => {
    const base: State = { act: 1, domain: "text", stream: 0, cut: "words", token: 3, merges: null };
    expect(reduce(base, { cut: "chars" }).token).toBe(null);
    expect(reduce(base, { stream: 2 }).token).toBe(null);
    expect(reduce(base, { domain: "dna" }).token).toBe(null);
    expect(reduce(base, { act: 3 }).token).toBe(3); // a tab change keeps the token
    expect(reduce(base, { cut: "chars", token: 7 }).token).toBe(7); // unless one is asked for
  });

  it("a new domain starts at its first stream, on its opening cut", () => {
    const s = reduce({ act: 2, domain: "text", stream: 4, cut: "chars", token: 1, merges: 20 }, { domain: "image" });
    expect(s).toEqual({ act: 2, domain: "image", stream: 0, cut: OPENING_CUT.image, token: null, merges: null });
  });

  it("the opening cut of audio and image is the one ../attention attends over", () => {
    for (const d of ["audio", "image"] as const) {
      const tok = byId.get(d)!.tokenizations.find((t) => t.name === OPENING_CUT[d])!;
      expect(isVocabSnap(tok)).toBe(false);
      expect((tok as { handoff: boolean }).handoff).toBe(true);
    }
  });

  it("every opening cut names a tokenization the snapshot ships", () => {
    for (const d of DOMAIN_IDS) expect(bounds.cuts[d]).toContain(OPENING_CUT[d]);
  });

  it("the store notifies only on a real change", () => {
    const store = new Store(DEFAULT_STATE);
    let calls = 0;
    store.subscribe(() => calls++);
    store.set({ act: 1 });
    expect(calls).toBe(0);
    store.set({ act: 2 });
    expect(calls).toBe(1);
  });
});

describe("what the strip draws", () => {
  it("a partition needs one row of marks; overlapping k-mers need three", () => {
    const dna = byId.get("dna")!;
    for (const cut of ["codons", "kmers"] as const) {
      const tok = dna.tokenizations.find((t) => t.name === cut)!;
      if (!isVocabSnap(tok)) throw new Error("expected a vocabulary cut");
      const { ids, starts } = tok.streams[0];
      const rows = spanRows(starts, ids.map((i) => tok.vocab[i].length));
      expect(Math.max(...rows) + 1).toBe(cut === "codons" ? 1 : 3);
    }
  });

  it("a click on the stream means the piece under it, or where pieces overlap the one that starts there", () => {
    for (const d of domains) {
      for (const t of d.tokenizations) {
        if (!isVocabSnap(t)) continue;
        const cut = shippedCut(t, 0);
        const n = (d.streams[0].payload as string).length;
        for (let at = 0; at < n; at++) {
          const j = tokenAt(cut.starts, cut.lengths, at)!;
          expect(cut.starts[j], `${t.name} ${at}`).toBeLessThanOrEqual(at);
          expect(cut.starts[j] + cut.lengths[j], `${t.name} ${at}`).toBeGreaterThan(at);
          if (!t.partition && at < cut.n) expect(j).toBe(at);
        }
        expect(tokenAt(cut.starts, cut.lengths, n)).toBeNull();
      }
    }
  });

  it("the sky field's gray ramp is monotone and uses the full range", () => {
    const pay = byId.get("image")!.streams[0].payload as ImagePayload;
    const g = grayLevels(pay.pixels, whiteLevel(pay.pixels, pay.objects), byId.get("image")!.stretch!);
    const flat = pay.pixels.flat();
    expect(Math.min(...g)).toBe(0);
    expect(Math.max(...g)).toBe(255);
    for (let i = 1; i < flat.length; i++) {
      if (flat[i] > flat[i - 1]) expect(g[i]).toBeGreaterThanOrEqual(g[i - 1]);
    }
  });

  it("every galaxy stands out from the empty sky", () => {
    const image = byId.get("image")!;
    for (const s of image.streams) {
      const pay = s.payload as ImagePayload;
      const g = grayLevels(pay.pixels, whiteLevel(pay.pixels, pay.objects), image.stretch!);
      const cell = (j: number) => [...g].filter((_, i) => Math.floor(Math.floor(i / 32) / 8) * 4 + Math.floor((i % 32) / 8) === j);
      const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
      const sky = mean(pay.objects.flatMap((o, j) => (o === null ? cell(j) : [])));
      pay.objects.forEach((o, j) => {
        if (o === "galaxy") expect(Math.max(...cell(j)) - sky, `${s.id} patch ${j + 1}`).toBeGreaterThan(60);
      });
    }
  });

  it("a star or a galaxy sets white in every field, never a cosmic ray", () => {
    for (const s of byId.get("image")!.streams) {
      const pay = s.payload as ImagePayload;
      for (const px of [pay.pixels, pay.sharp]) {
        const white = whiteLevel(px, pay.objects);
        const at = px.flat().indexOf(white);
        const cell = Math.floor(Math.floor(at / 32) / 8) * 4 + Math.floor((at % 32) / 8);
        expect(["star", "galaxy"]).toContain(pay.objects[cell]);
      }
    }
  });

  it("the clips parse as the WAVs the snapshot says they are", () => {
    for (const stream of byId.get("audio")!.streams) {
      const pay = stream.payload as { wav: string; sample_rate: number; samples: number };
      const pcm = parseWav(readBytes(`public/data/${pay.wav}`).buffer as ArrayBuffer);
      expect(pcm.sampleRate).toBe(pay.sample_rate);
      expect(pcm.samples.length).toBe(pay.samples);
      expect(Math.max(...pcm.samples.map(Math.abs))).toBeGreaterThan(0.05); // not silence
      const { lo, hi } = envelope(pcm.samples, 64);
      expect(hi.every((v, i) => v >= lo[i])).toBe(true);
    }
  });

  it("every WAV the manifest lists is one of the streams", () => {
    const listed = Object.keys(manifest.files).filter((f) => f.endsWith(".wav"));
    const used = byId.get("audio")!.streams.map((s) => (s.payload as { wav: string }).wav);
    expect(listed.sort()).toEqual(used.sort());
  });
});

describe("the labelled sky", () => {
  const fields = byId.get("image")!.streams.map((s) => s.payload as ImagePayload);
  it("counts its objects in words", () => {
    expect(objectText(fields[1])).toBe("9 galaxies, 2 cosmic rays, 2 stars");
  });
  it("moves a name only off a cosmic ray", () => {
    const low = fields.flatMap((p) => p.objects.filter((_, j) => lowInCell(p, j)));
    expect(low.length).toBeGreaterThan(0);
    expect(new Set(low)).toEqual(new Set(["cosmic ray"]));
  });
});
