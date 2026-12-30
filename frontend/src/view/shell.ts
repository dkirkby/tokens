// The shell: title, the three Act tabs, the theme toggle, and the domain strip
// (domain, stream, a one-line summary of what the current cut gives). It
// renders the state and sets it; it knows nothing about what the Acts draw.

import { isLive, mergeCount, mergedCut } from "../model/act1";
import { isVocab, tokenization } from "../model/snapshot";
import type { Domain } from "../model/types";
import { ACTS, DOMAIN_IDS, type Act, type DomainId, type Store } from "../state";
import { h } from "./dom";
import { plural, tokenNoun } from "./tokens/names";

export const ACT_TITLES: Record<Act, string> = {
  1: "1 · Cutting the stream",
  2: "2 · Token to vector",
  3: "3 · What is learned?",
};

/** The student guide, on GitHub where its links and math render. */
export const WALKTHROUGH_URL = "https://github.com/dkirkby/tokens/blob/main/WALKTHROUGH.md";

const DOMAIN_LABELS: Record<DomainId, string> = { text: "Text", dna: "DNA", audio: "Audio", image: "Image" };

// ---- theme ------------------------------------------------------------------

type Theme = "light" | "dark";
const THEME_KEY = "tokens-theme";

function systemTheme(): Theme {
  return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function storedTheme(): Theme | null {
  try {
    const t = localStorage.getItem(THEME_KEY);
    return t === "light" || t === "dark" ? t : null;
  } catch {
    return null;
  }
}

/** Follows the system until toggled; the toggle is remembered on this browser. */
function themeToggle(): HTMLButtonElement {
  const btn = h("button", { type: "button", class: "theme-toggle" });
  const current = (): Theme => (document.documentElement.dataset.theme as Theme | undefined) ?? systemTheme();
  const paint = () => {
    const t = current();
    btn.textContent = t === "dark" ? "☾ Dark" : "☀ Light";
    btn.setAttribute("aria-label", `Theme: ${t}. Switch to ${t === "dark" ? "light" : "dark"}.`);
  };
  const saved = storedTheme();
  if (saved) document.documentElement.dataset.theme = saved;
  btn.addEventListener("click", () => {
    const next: Theme = current() === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem(THEME_KEY, next);
    } catch {
      /* private mode: the toggle still works for this page */
    }
    paint();
  });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", paint);
  paint();
  return btn;
}

// ---- the line under the strip -----------------------------------------------

/** What this domain, stream and cut currently are, in numbers that are read
 *  from the snapshot rather than written here. */
export function summaryLine(dom: Domain, st: { act: number; cut: string; stream: number; merges: number | null }): string {
  const tok = tokenization(dom, st.cut);
  const noun = tokenNoun(dom, st.cut);
  // The merge counter is Act 1's. Acts 2 and 3 read a vocabulary and a trained
  // table, which exist only at the stop the snapshot ships, so there they show
  // that stop however far Act 1's counter was wound.
  if (st.act === 1 && isLive(dom, st.cut)) {
    // the merge counter has moved: say what the stream is cut into now, and at
    // how many merges, rather than repeat the stop the snapshot happens to ship
    const at = mergeCount(dom, st.merges);
    const n = mergedCut(dom, st.stream, at).n;
    return `${dom.title}: ${dom.summary} · BPE after ${at} merges: ${n} pieces`;
  }
  if (isVocab(tok)) {
    const n = tok.streams[st.stream].ids.length;
    const kind = tok.partition ? "" : ", overlapping";
    return `${dom.title}: ${dom.summary} · ${tok.title}: ${n} ${plural(noun)} from a vocabulary of ${tok.vocab_size}${kind}`;
  }
  return `${dom.title}: ${dom.summary} · ${tok.title}: ${tok.n_tokens} ${plural(noun)}, ${tok.n_features} numbers each, no vocabulary`;
}

// ---- shell ------------------------------------------------------------------

export interface Shell {
  el: HTMLElement;
  panels: Record<Act, HTMLElement>;
}

export function buildShell(store: Store, domains: Map<string, Domain>): Shell {
  const tabs = ACTS.map((a) =>
    h("button", { type: "button", role: "tab", id: `tab-act${a}`, "aria-controls": `act${a}`, class: "tab" }, ACT_TITLES[a]),
  );
  const tablist = h("nav", { class: "tabs", role: "tablist", "aria-label": "Acts" }, ...tabs);
  tabs.forEach((t, i) => {
    t.addEventListener("click", () => store.set({ act: ACTS[i] }));
    t.addEventListener("keydown", (e) => {
      const k = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
      if (!k) return;
      e.preventDefault();
      const next = (i + k + ACTS.length) % ACTS.length;
      store.set({ act: ACTS[next] });
      tabs[next].focus();
    });
  });

  const header = h(
    "header",
    { class: "top" },
    h(
      "div",
      { class: "brand" },
      h("h1", {}, "Tokens Explorer"),
      h("p", { class: "subtitle" }, "How a stream becomes a sequence of vectors"),
    ),
    tablist,
    h(
      "div",
      { class: "top-tools" },
      h("a", { class: "guide-link", href: WALKTHROUGH_URL, target: "_blank", rel: "noopener" }, "Walkthrough ↗"),
      themeToggle(),
    ),
  );

  // domain strip
  const domainButtons = DOMAIN_IDS.map((id) => h("button", { type: "button", class: "seg", "data-domain": id }, DOMAIN_LABELS[id]));
  domainButtons.forEach((b, i) => b.addEventListener("click", () => store.set({ domain: DOMAIN_IDS[i] })));
  const prev = h("button", { type: "button", class: "step", "aria-label": "Previous stream" }, "‹");
  const next = h("button", { type: "button", class: "step", "aria-label": "Next stream" }, "›");
  const streamLabel = h("span", { class: "example-label", "aria-live": "polite" });
  const summary = h("p", { class: "summary" });
  const count = (id: string) => domains.get(id)!.streams.length;
  prev.addEventListener("click", () => {
    const st = store.get();
    store.set({ stream: (st.stream - 1 + count(st.domain)) % count(st.domain) });
  });
  next.addEventListener("click", () => {
    const st = store.get();
    store.set({ stream: (st.stream + 1) % count(st.domain) });
  });
  const strip = h(
    "div",
    { class: "domain-strip" },
    h("div", { class: "seg-group", role: "group", "aria-label": "Domain" }, ...domainButtons),
    h("div", { class: "example-stepper", role: "group", "aria-label": "Stream" }, prev, streamLabel, next),
    summary,
  );

  const panels = {} as Record<Act, HTMLElement>;
  for (const a of ACTS) {
    panels[a] = h("section", { class: "act", role: "tabpanel", id: `act${a}`, "aria-labelledby": `tab-act${a}`, tabindex: 0 });
  }

  const el = h("main", { id: "app" }, header, strip, ...ACTS.map((a) => panels[a]));

  const render = () => {
    const st = store.get();
    tabs.forEach((t, i) => {
      const on = ACTS[i] === st.act;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
    });
    for (const a of ACTS) panels[a].hidden = a !== st.act;
    domainButtons.forEach((b, i) => b.setAttribute("aria-pressed", String(DOMAIN_IDS[i] === st.domain)));
    const dom = domains.get(st.domain)!;
    streamLabel.textContent = `Stream ${st.stream + 1} of ${dom.streams.length}`;
    summary.textContent = summaryLine(dom, st);
  };
  store.subscribe(render);
  render();
  return { el, panels };
}
