// The three Acts' frames: each Act's heading and panel layout, with the shared
// token strip mounted in its first panel. A panel with a stage number is still
// a placeholder; the others are filled by their Act's view (PLAN.md §5.2–5.4).

import { ACTS, type Act, type DomainId, type Store } from "../state";
import { h } from "./dom";
import { ACT_TITLES, WALKTHROUGH_URL, type Shell } from "./shell";
import type { Strip } from "./strip";

interface Frame {
  title: string;
  question: string;
  panels: { title: string; stage?: number }[];
  /** Whether the Act has a row of cards under its panels: Act 3 does, for the
   *  agreement check and the frame proof, which are claims about the whole
   *  domain rather than about the selected token. */
  cards?: boolean;
  /** The bridge to what comes next: a sentence, and the Act it leads to, if any.
   *  Some bridges are not true of every domain — nothing is learned about a
   *  window of sound — so a domain may replace the sentence with its own. */
  next: { text: string; act?: Act; byDomain?: Partial<Record<DomainId, string>> };
}

const FRAMES: Record<Act, Frame> = {
  1: {
    title: "Act 1 · Cutting the stream",
    question: "A stream is not a sequence until you cut it. Where do the pieces come from, and who decides?",
    panels: [{ title: "The stream" }, { title: "Ways to cut it" }, { title: "What each cut costs" }],
    next: { text: "Every one of these cuts rebuilds the stream exactly. But a piece is still a piece — how does it become numbers?", act: 2 },
  },
  2: {
    title: "Act 2 · From token to vector",
    question: "A token is a name, not a number. How does a piece of a stream become a vector a network can use?",
    panels: [{ title: "The stream" }, { title: "Ids" }, { title: "One-hot" }, { title: "The table" }],
    next: {
      text: "The table is the only thing here that is learned. What ends up written in it?",
      act: 3,
      byDomain: {
        audio:
          "Nothing on this route is learned: the projection is fixed as soon as the corpus has been measured. Act 3 shows what a table that is learned ends up holding.",
        image:
          "Nothing on this route is learned: the projection is fixed as soon as the corpus has been measured. Act 3 shows what a table that is learned ends up holding.",
      },
    },
  },
  3: {
    title: "Act 3 · What the embedding learns",
    question: "Nothing told it what these tokens mean. Why do the ones that keep the same company end up near each other?",
    panels: [{ title: "The stream" }, { title: "The table" }, { title: "The map" }, { title: "Neighbours" }],
    cards: true,
    next: { text: "Each token now has a vector, and no token knows about any other. Giving them context is what the attention explorer does next." },
  },
};

/** Builds the frames; returns each Act's panel bodies, in FRAMES order. */
export interface ActFrame {
  panels: HTMLElement[];
  /** The row under the panels, empty unless the Act asked for one. */
  cards: HTMLElement;
}

export function mountActs(shell: Shell, strip: Strip, store: Store): Record<Act, ActFrame> {
  const slots = {} as Record<Act, HTMLElement>;
  const bodies = {} as Record<Act, ActFrame>;
  const bridges = {} as Record<Act, HTMLElement>;
  for (const a of ACTS) {
    const f = FRAMES[a];
    const panels = f.panels.map((p, i) => {
      const body = h("div", { class: "panel-body" });
      if (i === 0) slots[a] = body;
      else if (p.stage) body.append(h("p", { class: "placeholder" }, `Built in Stage ${p.stage}.`));
      return h("article", { class: `panel${i === 0 ? " panel-strip" : ""}` }, h("h2", {}, p.title), body);
    });
    const cards = h("div", { class: "act-cards" });
    bodies[a] = { panels: panels.map((el) => el.querySelector(".panel-body") as HTMLElement), cards };
    const go = f.next.act;
    const nextBtn = go
      ? h("button", { type: "button", class: "next-act" }, `Next: ${ACT_TITLES[go]} →`)
      : h("a", { class: "next-act", href: WALKTHROUGH_URL, target: "_blank", rel: "noopener" }, "The guided walkthrough ↗");
    if (go)
      nextBtn.addEventListener("click", () => {
        store.set({ act: go });
        window.scrollTo(0, 0); // instant: nothing animates
        document.getElementById(`tab-act${go}`)?.focus({ preventScroll: true });
      });
    const nextText = h("p", {}, f.next.text);
    bridges[a] = nextText;
    shell.panels[a].append(h("header", { class: "act-head" }, h("h2", {}, f.title), h("p", { class: "question" }, f.question)));
    shell.panels[a].append(h("div", { class: `panels panels-act${a}` }, ...panels));
    if (f.cards) shell.panels[a].append(cards);
    shell.panels[a].append(h("footer", { class: "act-next" }, nextText, nextBtn));
  }
  const place = () => {
    const st = store.get();
    const slot = slots[st.act];
    if (strip.el.parentElement !== slot) slot.append(strip.el);
    for (const a of ACTS) {
      const f = FRAMES[a];
      bridges[a].textContent = f.next.byDomain?.[st.domain] ?? f.next.text;
    }
  };
  store.subscribe(place);
  place();
  return bodies;
}

/** Renames a panel. Act 2's panels are named for the route the current domain
 *  takes: a stream with a vocabulary has ids and a table, one without has
 *  measurements and a projection. */
export function setPanelTitle(body: HTMLElement, text: string): void {
  const heading = body.parentElement?.querySelector("h2");
  if (heading && heading.textContent !== text) heading.textContent = text;
}
