// Reads the 16-bit mono PCM WAV files the pipeline writes (export.py), so the
// waveform drawn is the clip that plays. No DOM: the bytes come from fetch.

export interface Pcm {
  sampleRate: number;
  samples: Float32Array; // in [-1, 1)
}

export function parseWav(buf: ArrayBuffer): Pcm {
  const v = new DataView(buf);
  const tag = (off: number) => String.fromCharCode(v.getUint8(off), v.getUint8(off + 1), v.getUint8(off + 2), v.getUint8(off + 3));
  if (tag(0) !== "RIFF" || tag(8) !== "WAVE") throw new Error("not a WAV file");
  let off = 12;
  let sampleRate = 0;
  let fmtSeen = false;
  while (off + 8 <= v.byteLength) {
    const id = tag(off);
    const size = v.getUint32(off + 4, true);
    const body = off + 8;
    if (id === "fmt ") {
      const format = v.getUint16(body, true);
      const channels = v.getUint16(body + 2, true);
      const bits = v.getUint16(body + 14, true);
      if (format !== 1 || channels !== 1 || bits !== 16) {
        throw new Error(`expected 16-bit mono PCM, got format ${format}, ${channels} channels, ${bits} bits`);
      }
      sampleRate = v.getUint32(body + 4, true);
      fmtSeen = true;
    } else if (id === "data") {
      if (!fmtSeen) throw new Error("WAV data before fmt");
      const n = Math.floor(Math.min(size, v.byteLength - body) / 2);
      const samples = new Float32Array(n);
      for (let i = 0; i < n; i++) samples[i] = v.getInt16(body + 2 * i, true) / 32768;
      return { sampleRate, samples };
    }
    off = body + size + (size % 2);
  }
  throw new Error("WAV has no data chunk");
}

/** Min and max of each of `width` equal bins: what a waveform strip draws. */
export function envelope(samples: Float32Array, width: number): { lo: Float32Array; hi: Float32Array } {
  const lo = new Float32Array(width);
  const hi = new Float32Array(width);
  for (let b = 0; b < width; b++) {
    const a = Math.floor((b * samples.length) / width);
    const z = Math.max(a + 1, Math.floor(((b + 1) * samples.length) / width));
    let mn = Infinity;
    let mx = -Infinity;
    for (let i = a; i < z && i < samples.length; i++) {
      if (samples[i] < mn) mn = samples[i];
      if (samples[i] > mx) mx = samples[i];
    }
    lo[b] = mn === Infinity ? 0 : mn;
    hi[b] = mx === -Infinity ? 0 : mx;
  }
  return { lo, hi };
}
