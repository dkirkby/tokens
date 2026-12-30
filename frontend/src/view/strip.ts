// The token strip: the one view shared across the three Acts, as `stream.ts`
// is in ../attention. The raw stream on top, drawn as the domain wants it, with
// the current cut marked on it; the pieces that cut produces below, as a row of
// clickable tokens. Clicking either selects; the arrow keys move the selection.
//
// There is one instance. Each Act mounts it where its layout wants it, so the
// stream never reloads when a tab changes.
//
// The strip shows *the cut*. It never shows a vector: that is Act 2's job, and
// the arrow between them is the question Act 2 answers.

import { isVocab, tokenization } from "../model/snapshot";
import type { Domain, WindowTokenization } from "../model/types";
import type { Cause, State, Store } from "../state";
import { h, s } from "./dom";
import { audioBackdrop, loadPcm, Player, wavePath, WAVE_H, WAVE_W, type AudioPayload } from "./tokens/audio";
import { drawField, imageBackdrop, type ImagePayload } from "./tokens/image";
import { tokenLabel, tokenName, tokenNoun } from "./tokens/names";
import { sequenceBackdrop, spanRows } from "./tokens/sequence";

export class Strip {
  readonly el: HTMLElement;
  private view = h("div", { class: "token-view" });
  private pieces = h("div", { class: "piece-row", role: "listbox", "aria-label": "Tokens" });
  private controls = h("div", { class: "strip-controls" });
  private caption = h("p", { class: "strip-caption" });
  private buttons: HTMLButtonElement[] = [];
  private marks: (HTMLElement | SVGElement)[] = [];
  private player = new Player();
  private shown: { domain: string; stream: number; cut: string } | null = null;

  constructor(
    private store: Store,
    private domains: Map<string, Domain>,
  ) {
    this.el = h(
      "section",
      { class: "strip" },
      this.view,
      this.controls,
      h("p", { class: "strip-arrow", "aria-hidden": "true" }, "↓ the stream, cut into tokens"),
      this.pieces,
      this.caption,
    );
    store.subscribe((st, prev, cause) => this.update(st, prev, cause));
    this.update(store.get(), null, "init");
  }

  private dom(st: State): Domain {
    return this.domains.get(st.domain)!;
  }

  private update(st: State, _prev: State | null, _cause: Cause): void {
    const same = this.shown && this.shown.domain === st.domain && this.shown.stream === st.stream && this.shown.cut === st.cut;
    if (!same) {
      this.player.stop();
      this.build(st);
      this.shown = { domain: st.domain, stream: st.stream, cut: st.cut };
    }
    this.mark(st);
  }

  /** Which token is selected: null means the first, as the hash defines it. */
  private selected(st: State): number {
    return Math.min(st.token ?? 0, Math.max(0, this.buttons.length - 1));
  }

  // ---- building ----------------------------------------------------------

  private build(st: State): void {
    const dom = this.dom(st);
    const tok = tokenization(dom, st.cut);
    const payload = dom.streams[st.stream].payload;
    this.view.replaceChildren();
    this.controls.replaceChildren();
    this.marks = [];

    const n = isVocab(tok) ? tok.streams[st.stream].ids.length : tok.n_tokens;
    const starts = isVocab(tok) ? tok.streams[st.stream].starts : tok.starts;
    const lengths = isVocab(tok)
      ? tok.streams[st.stream].ids.map((id) => tok.vocab[id].length)
      : new Array<number>(n).fill((tok as WindowTokenization).size);

    if (dom.kind === "text" || dom.kind === "dna") this.buildSequence(payload as string, starts, lengths, dom.kind);
    else if (dom.kind === "audio") this.buildAudio(dom, payload as AudioPayload, tok as WindowTokenization);
    else this.buildImage(payload as ImagePayload, tok as WindowTokenization);

    // the pieces this cut produces
    this.buttons = [];
    const chips = Array.from({ length: n }, (_, j) => {
      const b = h(
        "button",
        {
          type: "button",
          class: "piece",
          role: "option",
          "aria-label": tokenName(dom, st.cut, st.stream, j),
          title: tokenName(dom, st.cut, st.stream, j),
        },
        tokenLabel(dom, st.cut, st.stream, j),
      );
      b.addEventListener("click", () => this.store.set({ token: j }));
      b.addEventListener("keydown", (e) => this.arrows(e, j, n));
      this.buttons.push(b);
      return b;
    });
    this.pieces.replaceChildren(...chips);
    this.pieces.classList.toggle("piece-row-wide", n <= 16);

    const noun = tokenNoun(dom, st.cut);
    const overlap = isVocab(tok) && !tok.partition;
    this.caption.textContent = overlap
      ? `${n} ${noun}s, one per position: they overlap, so this is lossless but it is not a partition of the stream.`
      : `${n} ${noun}s, laid end to end: together they are the stream again, exactly.`;
  }

  private arrows(e: KeyboardEvent, j: number, n: number): void {
    const k = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (!k) return;
    e.preventDefault();
    const next = (j + k + n) % n;
    this.store.set({ token: next });
    this.buttons[next]?.focus();
  }

  private buildSequence(stream: string, starts: number[], lengths: number[], kind: string): void {
    const { el, spans } = sequenceBackdrop(stream, `tokens-${kind}`);
    const rows = spanRows(starts, lengths);
    const nRows = Math.max(...rows) + 1;
    const layers = Array.from({ length: nRows }, () => h("div", { class: "span-row" }));
    starts.forEach((at, j) => {
      const mark = h("span", {
        class: "span-mark",
        style: `--from:${at};--len:${lengths[j]}`,
        "aria-hidden": "true",
      });
      this.marks[j] = mark;
      layers[rows[j]].append(mark);
    });
    spans.replaceChildren(...layers);
    this.view.append(el);
  }

  private buildAudio(dom: Domain, pay: AudioPayload, tok: WindowTokenization): void {
    const { el, wave, cuts, playhead } = audioBackdrop();
    this.view.append(el);
    const status = h("span", { class: "status" });
    const clip = h("button", { type: "button", class: "play" }, "▶ Play clip");
    const one = h("button", { type: "button", class: "play" }, `▶ Play selected ${tokenNoun(dom, tok.name)}`);
    this.controls.append(clip, one, status);

    // the frame boundaries, in the waveform's own coordinates
    const marks = tok.starts.map((at, j) => {
      const x = (at / pay.samples) * WAVE_W;
      const w = (tok.size / pay.samples) * WAVE_W;
      const g = s("g", { class: "frame-mark" }, s("rect", { x, y: 0, width: w, height: WAVE_H }), s("line", { x1: x, x2: x, y1: 0, y2: WAVE_H }));
      this.marks[j] = g;
      return g;
    });
    cuts.replaceChildren(...marks);

    const pending = loadPcm(pay);
    status.textContent = "loading…";
    pending
      .then((pcm) => {
        status.textContent = `${(pcm.samples.length / pcm.sampleRate).toFixed(1)} s`;
        wave.setAttribute("d", wavePath(pcm, WAVE_W, WAVE_H));
        this.player.onProgress = (f) => {
          if (f === null) playhead.setAttribute("visibility", "hidden");
          else {
            playhead.setAttribute("visibility", "visible");
            playhead.setAttribute("x1", String(f * WAVE_W));
            playhead.setAttribute("x2", String(f * WAVE_W));
          }
        };
        clip.addEventListener("click", () => this.player.play(pcm));
        one.addEventListener("click", () => {
          const j = this.selected(this.store.get());
          this.player.play(pcm, tok.starts[j], tok.starts[j] + tok.size);
        });
      })
      .catch((err: unknown) => {
        status.textContent = `could not load the clip: ${String(err)}`;
        clip.disabled = one.disabled = true;
      });
  }

  private buildImage(pay: ImagePayload, tok: WindowTokenization): void {
    const { el, canvas } = imageBackdrop();
    drawField(canvas, pay);
    const [rows, cols] = tok.grid ?? [1, 1];
    const grid = h("div", { class: "patch-grid", style: `--cols:${cols};--rows:${rows}` });
    for (let j = 0; j < tok.n_tokens; j++) {
      const cell = h("div", { class: "patch-mark", "aria-hidden": "true" });
      this.marks[j] = cell;
      grid.append(cell);
    }
    el.append(grid);
    this.view.append(el);
  }

  // ---- selection ---------------------------------------------------------

  private mark(st: State): void {
    const sel = this.selected(st);
    this.buttons.forEach((b, j) => {
      const on = j === sel;
      b.setAttribute("aria-selected", String(on));
      b.tabIndex = on ? 0 : -1;
    });
    this.marks.forEach((m, j) => m.classList.toggle("is-selected", j === sel));
    this.pieces.setAttribute("aria-activedescendant", String(sel));
  }
}
