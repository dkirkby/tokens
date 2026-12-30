// The three Acts' frames: each Act's heading and panel layout, with the shared
// token strip mounted in its first panel. A panel with a stage number is still
// a placeholder; the others are filled by their Act's view (PLAN.md §5.2–5.4).

import { ACTS, type Act, type Store } from "../state";
import { h } from "./dom";
import { ACT_TITLES, WALKTHROUGH_URL, type Shell } from "./shell";
import type { Strip } from "./strip";

interface Frame {
  title: string;
  question: string;
  panels: { title: string; stage?: number }[];
  /** The bridge to what comes next: a sentence, and the Act it leads to, if any. */
  next: { text: string; act?: Act };
}

const FRAMES: Record<Act, Frame> = {
  1: {
    title: "Act 1 · Cutting the stream",
    question: "A stream is not a sequence until you cut it. Where do the pieces come from, and who decides?",
    panels: [{ title: "The stream" }, { title: "Ways to cut it", stage: 3 }, { title: "What each cut costs", stage: 3 }],
    next: { text: "Every one of these cuts rebuilds the stream exactly. But a piece is still a piece — how does it become numbers?", act: 2 },
  },
  2: {
    title: "Act 2 · From token to vector",
    question: "A token is a name, not a number. How does a piece of a stream become a vector a network can use?",
    panels: [{ title: "The stream" }, { title: "Ids", stage: 4 }, { title: "One-hot", stage: 4 }, { title: "The table", stage: 4 }],
    next: { text: "The table is the only thing here that is learned. What ends up written in it?", act: 3 },
  },
  3: {
    title: "Act 3 · What the embedding learns",
    question: "Nothing told it what these tokens mean. Why do the ones that keep the same company end up near each other?",
    panels: [{ title: "The stream" }, { title: "The table", stage: 5 }, { title: "The map", stage: 5 }, { title: "Neighbours", stage: 5 }],
    next: { text: "Each token now has a vector, and no token knows about any other. Giving them context is what the attention explorer does next." },
  },
};

/** Builds the frames; returns each Act's panel bodies, in FRAMES order. */
export function mountActs(shell: Shell, strip: Strip, store: Store): Record<Act, HTMLElement[]> {
  const slots = {} as Record<Act, HTMLElement>;
  const bodies = {} as Record<Act, HTMLElement[]>;
  for (const a of ACTS) {
    const f = FRAMES[a];
    const panels = f.panels.map((p, i) => {
      const body = h("div", { class: "panel-body" });
      if (i === 0) slots[a] = body;
      else if (p.stage) body.append(h("p", { class: "placeholder" }, `Built in Stage ${p.stage}.`));
      return h("article", { class: `panel${i === 0 ? " panel-strip" : ""}` }, h("h2", {}, p.title), body);
    });
    bodies[a] = panels.map((el) => el.querySelector(".panel-body") as HTMLElement);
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
    shell.panels[a].append(
      h("header", { class: "act-head" }, h("h2", {}, f.title), h("p", { class: "question" }, f.question)),
      h("div", { class: `panels panels-act${a}` }, ...panels),
      h("footer", { class: "act-next" }, h("p", {}, f.next.text), nextBtn),
    );
  }
  const place = () => {
    const slot = slots[store.get().act];
    if (strip.el.parentElement !== slot) slot.append(strip.el);
  };
  store.subscribe(place);
  place();
  return bodies;
}
