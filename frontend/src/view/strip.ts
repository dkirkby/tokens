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
//
// Usually the cut is the one the snapshot ships. An Act may instead hand the
// strip a cut it has just computed — Act 1 does, so that pressing Merge moves
// the boundaries in the stream itself — by registering a source for its own
// tab. The source also returns a key, and the strip rebuilds when that changes.

import { shippedCut, type Cut } from "../model/act1";
import { isVocab, tokenization } from "../model/snapshot";
import type { Domain, WindowTokenization } from "../model/types";
import type { Act, Cause, DomainId, State, Store } from "../state";
import { em, h, s } from "./dom";
import { audioBackdrop, eventRows, eventText, loadPcm, Player, wavePath, WAVE_H, WAVE_W, type AudioPayload } from "./tokens/audio";
import { drawField, imageBackdrop, objectLabels, objectText, STRETCH_NOTE, type ImagePayload } from "./tokens/image";
import { plural, tokenNoun, TRUTH_LABEL } from "./tokens/names";
import { sequenceBackdrop, spanRows, tokenAt } from "./tokens/sequence";

/** A cut an Act computed itself, with a key that changes when the cut does. */
export type CutSource = (st: State) => { cut: Cut; key: string } | null;

/** Where these sentences came from, and where the training ones did. A student
 *  reads a sentence expecting its order to matter; to this tool it does not. */
function corpusNote(dom: Domain): HTMLElement[] {
  if (!dom.corpus) return [];
  const { sentences, example, ambiguous, filler } = dom.corpus;
  const total = tokenization(dom, "words");
  if (!isVocab(total)) return [];
  const cues = total.vocab_size - ambiguous.length - filler;
  return [
    h(
      "p",
      { class: "panel-sub" },
      h("strong", {}, "Where the sentences come from. "),
      ...em(
        `These ${dom.streams.length} were written for this page, using only the ${total.vocab_size} words this tool knows: ` +
          `${ambiguous.length} ambiguous ones (*${ambiguous.join(", ")}*), ${cues} cue words that settle which sense is meant, and ${filler} everyday words.`,
      ),
    ),
    h(
      "p",
      { class: "panel-sub" },
      ...em(
        `Training used ${sentences.toLocaleString("en-US")} others, thrown together by a program from the same words, such as “*${example.trim()}*”. ` +
          "Their word order means nothing, and nothing here uses it: training sees only which words share a sentence.",
      ),
    ),
  ];
}

export class Strip {
  readonly el: HTMLElement;
  private view = h("div", { class: "token-view" });
  private pieces = h("div", { class: "piece-row", role: "listbox", "aria-label": "Tokens" });
  private controls = h("div", { class: "strip-controls" });
  private caption = h("p", { class: "strip-caption" });
  private note = h("div", { class: "strip-note" });
  private buttons: HTMLButtonElement[] = [];
  private marks: (HTMLElement | SVGElement)[] = [];
  private chars: { el: HTMLElement; tokens: Set<number> }[] = [];
  private player = new Player();
  /** The domains whose hidden answers are on show. Kept across streams and Acts,
   *  but not in the hash, like Act 1's merge counter. */
  private truth = new Set<DomainId>();
  private shown: string | null = null;
  private cutSources = new Map<Act, CutSource>();

  constructor(
    private store: Store,
    private domains: Map<string, Domain>,
  ) {
    this.el = h(
      "section",
      { class: "strip" },
      this.view,
      this.controls,
      h("p", { class: "strip-arrow", "aria-hidden": "true" }, "↓ the stream, cut into tokens: click one here or in the stream itself"),
      this.pieces,
      this.caption,
      this.note,
    );
    store.subscribe((st, prev, cause) => this.update(st, prev, cause));
    this.update(store.get(), null, "init");
  }

  private dom(st: State): Domain {
    return this.domains.get(st.domain)!;
  }

  /** The cut this Act wants drawn while it is showing. Call `refresh` after
   *  changing anything the source reads. */
  setCutSource(act: Act, fn: CutSource): void {
    this.cutSources.set(act, fn);
    this.refresh();
  }

  refresh(): void {
    this.update(this.store.get(), null, "click");
  }

  /** The cut on screen: the Act's own if it has one, else the snapshot's. */
  private resolve(st: State): { cut: Cut; key: string } {
    const own = this.cutSources.get(st.act)?.(st);
    if (own) return own;
    const cut = shippedCut(tokenization(this.dom(st), st.cut), st.stream);
    return { cut, key: `snapshot/${st.cut}` };
  }

  private update(st: State, _prev: State | null, _cause: Cause): void {
    const { cut, key } = this.resolve(st);
    const full = `${st.domain}/${st.stream}/${key}`;
    if (this.shown !== full) {
      this.player.stop();
      this.build(st, cut);
      this.shown = full;
    }
    // where the text came from matters once, where the streams are introduced
    this.note.hidden = st.act !== 1 || !this.dom(st).corpus;
    this.mark(st);
  }

  /** Which token is selected: null means the first, as the hash defines it. */
  private selected(st: State): number {
    return Math.min(st.token ?? 0, Math.max(0, this.buttons.length - 1));
  }

  // ---- building ----------------------------------------------------------

  private build(st: State, cut: Cut): void {
    const dom = this.dom(st);
    const tok = tokenization(dom, st.cut);
    const payload = dom.streams[st.stream].payload;
    this.view.replaceChildren();
    this.controls.replaceChildren();
    this.marks = [];
    this.chars = [];

    const { n, starts, lengths, pieces } = cut;
    if (dom.kind === "text" || dom.kind === "dna") this.buildSequence(payload as string, starts, lengths, dom.kind);
    else if (dom.kind === "audio") this.buildAudio(dom, payload as AudioPayload, tok as WindowTokenization, cut);
    else this.buildImage(dom, payload as ImagePayload, tok as WindowTokenization, cut);

    const noun = tokenNoun(dom, st.cut);
    const ids = isVocab(tok) && pieces ? tok.streams[st.stream].ids : null;

    this.note.replaceChildren(...corpusNote(dom));

    // the pieces this cut produces
    this.buttons = [];
    const chips = Array.from({ length: n }, (_, j) => {
      const text = pieces ? (dom.kind === "text" ? pieces[j].replace(/ /g, "␣") : pieces[j]) : `#${j + 1}`;
      // a live cut has no vocabulary yet, so it has no ids to name
      const name = pieces
        ? `${noun} ${j + 1}: “${text}”${ids ? `, id ${ids[j]}` : ""}`
        : `${noun} ${j + 1}`;
      const b = h("button", { type: "button", class: "piece", role: "option", "aria-label": name, title: name }, text);
      b.addEventListener("click", () => this.store.set({ token: j }));
      b.addEventListener("keydown", (e) => this.arrows(e, j, n));
      this.buttons.push(b);
      return b;
    });
    this.pieces.replaceChildren(...chips);
    this.pieces.classList.toggle("piece-row-wide", n <= 16);

    this.caption.textContent = cut.partition
      ? `${n} ${plural(noun)}, laid end to end: together they are the stream again, exactly.`
      : `${n} ${plural(noun)}, one per position: they overlap, so this is lossless but it is not a partition of the stream.`;
  }

  private arrows(e: KeyboardEvent, j: number, n: number): void {
    const k = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
    if (!k) return;
    e.preventDefault();
    const next = (j + k + n) % n;
    this.store.set({ token: next });
    this.buttons[next]?.focus();
  }

  /** Clicking a piece of the stream selects its token, as clicking its button
   *  does. The buttons stay the keyboard's way in, so focus goes there. */
  private pick(el: Element, j: number): void {
    el.addEventListener("click", () => {
      this.store.set({ token: j });
      this.buttons[j]?.focus({ preventScroll: true });
    });
  }

  private buildSequence(stream: string, starts: number[], lengths: number[], kind: string): void {
    const { el, chars, spans } = sequenceBackdrop(stream, `tokens-${kind}`);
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
      this.pick(mark, j);
      layers[rows[j]].append(mark);
    });
    spans.replaceChildren(...layers);
    chars.forEach((c, at) => {
      const j = tokenAt(starts, lengths, at);
      if (j !== null) this.pick(c, j);
      this.chars.push({ el: c, tokens: new Set(starts.flatMap((from, k) => (from <= at && at < from + lengths[k] ? [k] : []))) });
    });
    this.view.append(el);
  }

  private buildAudio(dom: Domain, pay: AudioPayload, tok: WindowTokenization, cut: Cut): void {
    const { el, wave, cuts, playhead } = audioBackdrop();
    this.view.append(el);
    const status = h("span", { class: "status" });
    const clip = h("button", { type: "button", class: "play" }, "▶ Play clip");
    const one = h("button", { type: "button", class: "play" }, `▶ Play selected ${tokenNoun(dom, tok.name)}`);
    this.controls.append(clip, one, status);

    const rows = eventRows(pay);
    el.append(rows);
    this.truthSwitch(
      dom,
      TRUTH_LABEL.audio,
      "Each letter is one note. Filled: the note starts here. Dashed: its echo, quieter, at the same pitch but without the overtones. " +
        `An echo that would come after the end of the clip is missing. ${eventText(pay)}`,
      (on) => rows.classList.toggle("is-off", !on), // keeps its room, so the button stays put
    );

    // the frame boundaries, in the waveform's own coordinates
    const marks = cut.starts.map((at, j) => {
      const x = (at / pay.samples) * WAVE_W;
      const w = (cut.lengths[j] / pay.samples) * WAVE_W;
      const g = s("g", { class: "frame-mark" }, s("rect", { x, y: 0, width: w, height: WAVE_H }), s("line", { x1: x, x2: x, y1: 0, y2: WAVE_H }));
      this.marks[j] = g;
      this.pick(g, j);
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
          this.player.play(pcm, cut.starts[j], cut.starts[j] + cut.lengths[j]);
        });
      })
      .catch((err: unknown) => {
        status.textContent = `could not load the clip: ${String(err)}`;
        clip.disabled = one.disabled = true;
      });
  }

  /** A button that shows what the program that made this stream put in it. It
   *  changes what is drawn over the stream and never the tokens. */
  private truthSwitch(dom: Domain, label: string, note: string, apply: (on: boolean) => void): void {
    const button = h("button", { type: "button", class: "truth" }, label);
    const text = h("p", { class: "panel-sub truth-note" }, ...em(note));
    const show = (on: boolean) => {
      button.setAttribute("aria-pressed", String(on));
      text.hidden = !on;
      apply(on);
    };
    button.addEventListener("click", () => {
      if (!this.truth.delete(dom.id)) this.truth.add(dom.id);
      show(this.truth.has(dom.id));
    });
    this.controls.append(button, text);
    show(this.truth.has(dom.id));
  }

  private buildImage(dom: Domain, pay: ImagePayload, tok: WindowTokenization, cut: Cut): void {
    const { el, canvas } = imageBackdrop();
    const [rows, cols] = tok.grid ?? [1, 1];
    const grid = h("div", { class: "patch-grid", style: `--cols:${cols};--rows:${rows}` });
    for (let j = 0; j < cut.n; j++) {
      const cell = h("div", { class: "patch-mark", "aria-hidden": "true" });
      this.marks[j] = cell;
      this.pick(cell, j);
      grid.append(cell);
    }
    const labels = objectLabels(pay);
    el.append(grid, labels);
    this.view.append(el);
    const plain = h("p", { class: "panel-sub truth-note" }, STRETCH_NOTE);
    this.truthSwitch(
      dom,
      TRUTH_LABEL.image,
      `The same objects with no noise and almost no blur: ${objectText(pay)}. ` +
        `In the real image the air blurs every point of light, here with a width (sigma) of ${pay.seeing.toFixed(2)} pixels. ` +
        "Cosmic rays hit the camera itself, so they are never blurred. *The tokens are still cut from the blurred, noisy image.*",
      (on) => {
        labels.hidden = !on;
        drawField(canvas, on ? pay.sharp : pay.pixels, pay.objects, dom.stretch!);
        plain.hidden = on;
      },
    );
    this.controls.append(plain);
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
    this.chars.forEach((c) => c.el.classList.toggle("is-selected", c.tokens.has(sel)));
    this.pieces.setAttribute("aria-activedescendant", String(sel));
  }
}
