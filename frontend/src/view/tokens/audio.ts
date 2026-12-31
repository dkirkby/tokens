// The clip: a waveform strip with the current cut's frame boundaries, drawn
// from the WAV that plays, and playback of the whole clip or the selected
// frame. Nothing plays unless clicked.
//
// Adapted from ../attention/src/view/tokens/audio.ts: there the frame length
// was fixed, here it is the choice under study, so the boundaries move.

import { dataUrl } from "../../model/snapshot";
import { envelope, parseWav, type Pcm } from "../../model/wav";
import { h, s } from "../dom";

export const WAVE_W = 680;
export const WAVE_H = 96;

export interface AudioPayload {
  wav: string;
  sample_rate: number;
  samples: number;
  /** What the generator put in the clip. An echo carries its note's number. */
  events: { kind: "note" | "echo"; note: number; start: number; length: number }[];
}

const cache = new Map<string, Promise<Pcm>>();

export function loadPcm(pay: AudioPayload): Promise<Pcm> {
  let p = cache.get(pay.wav);
  if (!p) {
    p = fetch(dataUrl(pay.wav))
      .then((r) => {
        if (!r.ok) throw new Error(`${pay.wav}: HTTP ${r.status}`);
        return r.arrayBuffer();
      })
      .then(parseWav);
    cache.set(pay.wav, p);
  }
  return p;
}

/** A note's name on screen: A for the first one heard. */
export const noteName = (note: number): string => String.fromCharCode(65 + note);

/** Two rows under the waveform: where each note starts, and where its echo lands.
 *  In rows, because a frame can hold one note and the echo of another. */
export function eventRows(pay: AudioPayload): HTMLElement {
  const row = (kind: "note" | "echo") =>
    h(
      "div",
      { class: "event-row" },
      ...pay.events
        .filter((ev) => ev.kind === kind)
        .map((ev) => {
          const name = kind === "note" ? `note ${noteName(ev.note)}` : `echo of note ${noteName(ev.note)}`;
          return h(
            "span",
            {
              class: `event event-${kind}`,
              style: `left:${(100 * ev.start) / pay.samples}%;width:${(100 * ev.length) / pay.samples}%`,
              title: `${name}, at ${(ev.start / pay.sample_rate).toFixed(1)} s`,
            },
            h("span", { class: "event-tag" }, noteName(ev.note)),
          );
        }),
    );
  return h("div", { class: "event-rows", "aria-hidden": "true" }, row("note"), row("echo"));
}

/** The same two rows in words. */
export function eventText(pay: AudioPayload): string {
  const at = (kind: "note" | "echo") =>
    pay.events.filter((ev) => ev.kind === kind).map((ev) => `${noteName(ev.note)} at ${(ev.start / pay.sample_rate).toFixed(1)} s`).join(", ");
  return `Notes: ${at("note")}. Echoes: ${at("echo")}.`;
}

/** The waveform as one SVG path of min/max columns. */
export function wavePath(pcm: Pcm, width: number, height: number): string {
  const { lo, hi } = envelope(pcm.samples, width);
  const mid = height / 2;
  const amp = height / 2 - 2;
  const parts: string[] = [];
  for (let x = 0; x < width; x++) {
    parts.push(`M${x + 0.5} ${(mid - hi[x] * amp).toFixed(1)}V${(mid - lo[x] * amp + 0.01).toFixed(1)}`);
  }
  return parts.join("");
}

export interface Backdrop {
  el: HTMLElement;
  svg: SVGSVGElement;
  wave: SVGPathElement;
  cuts: SVGGElement;
  playhead: SVGLineElement;
}

export function audioBackdrop(): Backdrop {
  const wave = s("path", { class: "wave" });
  const cuts = s("g", { class: "cut-marks" });
  const playhead = s("line", { class: "playhead", y1: 0, y2: WAVE_H, visibility: "hidden" });
  const svg = s(
    "svg",
    { class: "wave-strip", viewBox: `0 0 ${WAVE_W} ${WAVE_H}`, preserveAspectRatio: "none", "aria-hidden": "true" },
    wave,
    cuts,
    playhead,
  );
  const el = h("div", { class: "tokens tokens-audio", style: `--wave-w:${WAVE_W}px;--wave-h:${WAVE_H}px` }, svg);
  return { el, svg, wave, cuts, playhead };
}

/** One shared player: a new play stops the last one. */
export class Player {
  private ctx: AudioContext | null = null;
  private src: AudioBufferSourceNode | null = null;
  private raf = 0;
  onProgress: ((frac: number | null) => void) | null = null;

  play(pcm: Pcm, from = 0, to = pcm.samples.length): void {
    this.stop();
    this.ctx ??= new AudioContext();
    const n = to - from;
    const buf = this.ctx.createBuffer(1, n, pcm.sampleRate);
    buf.copyToChannel(pcm.samples.slice(from, to), 0);
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.ctx.destination);
    const t0 = this.ctx.currentTime;
    const dur = n / pcm.sampleRate;
    src.onended = () => {
      if (this.src === src) this.stop();
    };
    src.start();
    this.src = src;
    const tick = () => {
      if (this.src !== src || !this.ctx) return;
      const f = Math.min(1, (this.ctx.currentTime - t0) / dur);
      this.onProgress?.((from + f * n) / pcm.samples.length);
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  }

  stop(): void {
    cancelAnimationFrame(this.raf);
    if (this.src) {
      this.src.onended = null;
      try {
        this.src.stop();
      } catch {
        /* already stopped */
      }
      this.src = null;
    }
    this.onProgress?.(null);
  }
}
