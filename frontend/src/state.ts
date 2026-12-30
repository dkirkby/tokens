// The one session state, and its URL hash.
//
// Views render the state and own no math; they never talk to each other, only
// to this store. The domain, stream, tokenization and selected token are shared
// across the three Acts, so switching tab never loses what the class is looking
// at — and a cut chosen in Act 1 is the cut Act 2 reads a token from.
//
// The hash carries act, domain, stream, tokenization and token, e.g.
// `#act1/dna/s2/codons/t5`, so a lecture slide can link straight to a state.
// After the domain each part is read by its form, so any of them may be left
// out: no tokenization means the domain's opening cut, no token means the
// first. It uses the numbers shown on screen, which count from 1; code and the
// snapshot count from 0. Anything unreadable falls back to the default for that
// part alone, so a hand-edited link still opens.
//
// The embedding dimension d and the merge count are *view* state and are not in
// the hash, as ../attention keeps its drag and break toggles out of it.

export const ACTS = [1, 2, 3] as const;
export type Act = (typeof ACTS)[number];

export const DOMAIN_IDS = ["text", "dna", "audio", "image"] as const;
export type DomainId = (typeof DOMAIN_IDS)[number];

export interface State {
  act: Act;
  domain: DomainId;
  stream: number; // index into the domain's display streams
  cut: string; // a tokenization's name, within this domain
  token: number | null; // null: the first token
  /** How many BPE merges are applied, when a BPE cut is showing. Not in the
   *  hash — it is a thing you do, not a place you are, as ../attention keeps
   *  its drag out of the hash — but it lives here because the shell, the strip
   *  and Act 1 all read it and must agree. null means the domain's halfway
   *  default, which is the stop the snapshot's tables were trained at. */
  merges: number | null;
}

/** Where each domain opens: the cut a student already half-believes in — words
 *  for text, codons for DNA — and for the continuous pair the cut `../attention`
 *  attends over, so the handoff is what is on screen first. */
export const OPENING_CUT: Record<DomainId, string> = {
  text: "words",
  dna: "codons",
  audio: "frames1600",
  image: "patches8",
};

// Text first: everyone arrives believing they know what a token of text is.
export const DEFAULT_STATE: State = { act: 1, domain: "text", stream: 0, cut: OPENING_CUT.text, token: null, merges: null };

/** What the hash may name, taken from the snapshot at startup. */
export interface Bounds {
  streams: Record<DomainId, number>;
  cuts: Record<DomainId, string[]>;
  /** How many tokens this cut gives this stream. */
  tokens: (domain: DomainId, cut: string, stream: number) => number;
}

export function parseHash(hash: string, bounds: Bounds): State {
  const parts = hash.replace(/^#/, "").split("/");
  const s: State = { ...DEFAULT_STATE };
  const act = /^act([123])$/.exec(parts[0] ?? "");
  if (act) s.act = Number(act[1]) as Act;
  if ((DOMAIN_IDS as readonly string[]).includes(parts[1] ?? "")) s.domain = parts[1] as DomainId;
  else return s; // without a domain, a stream, cut or token means nothing
  s.cut = OPENING_CUT[s.domain];
  // the stream comes first: a token number is read against the cut and stream it lands in
  for (const part of parts.slice(2)) {
    const st = /^s(\d+)$/.exec(part);
    if (st && Number(st[1]) >= 1 && Number(st[1]) <= bounds.streams[s.domain]) s.stream = Number(st[1]) - 1;
    else if (bounds.cuts[s.domain].includes(part)) s.cut = part;
  }
  for (const part of parts.slice(2)) {
    const tok = /^t(\d+)$/.exec(part);
    if (tok && Number(tok[1]) >= 1 && Number(tok[1]) <= bounds.tokens(s.domain, s.cut, s.stream)) s.token = Number(tok[1]) - 1;
  }
  return s;
}

export function formatHash(s: State): string {
  const cut = s.cut === OPENING_CUT[s.domain] ? "" : `/${s.cut}`;
  const tok = s.token === null ? "" : `/t${s.token + 1}`;
  return `#act${s.act}/${s.domain}/s${s.stream + 1}${cut}${tok}`;
}

/**
 * Keeps a patch consistent. A new domain starts at its first stream, on its
 * opening cut; a new stream, cut or domain clears the selected token, because
 * token 5 of one cut is not token 5 of another — that is the tool's whole
 * point, and carrying an index across would quietly imply otherwise.
 */
export function reduce(s: State, patch: Partial<State>): State {
  const next: State = { ...s, ...patch };
  if (patch.domain !== undefined && patch.domain !== s.domain) {
    if (patch.stream === undefined) next.stream = 0;
    if (patch.cut === undefined) next.cut = OPENING_CUT[next.domain];
  }
  const moved = next.domain !== s.domain || next.stream !== s.stream || next.cut !== s.cut;
  if (moved && patch.token === undefined) next.token = null;
  // merge counts are not comparable across domains: 166 merges of text is not 166 of DNA
  if (next.domain !== s.domain && patch.merges === undefined) next.merges = null;
  return next;
}

export function sameState(a: State, b: State): boolean {
  return (
    a.act === b.act && a.domain === b.domain && a.stream === b.stream && a.cut === b.cut && a.token === b.token && a.merges === b.merges
  );
}

/** Why the state changed: views animate only on a deliberate click. */
export type Cause = "click" | "hash" | "init";

export type Listener = (s: State, prev: State, cause: Cause) => void;

export class Store {
  private s: State;
  private listeners: Listener[] = [];

  constructor(initial: State) {
    this.s = initial;
  }

  get(): State {
    return this.s;
  }

  set(patch: Partial<State>, cause: Cause = "click"): void {
    const prev = this.s;
    const next = reduce(prev, patch);
    if (sameState(prev, next)) return;
    this.s = next;
    for (const fn of this.listeners) fn(next, prev, cause);
  }

  subscribe(fn: Listener): () => void {
    this.listeners.push(fn);
    return () => {
      this.listeners = this.listeners.filter((f) => f !== fn);
    };
  }
}
