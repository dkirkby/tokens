// Tiny element builders: the views are plain DOM and SVG, no framework.

type Attrs = Record<string, string | number | boolean | undefined | null>;
type Child = Node | string | null | undefined | false;

function apply(el: Element, attrs: Attrs, children: Child[]): void {
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    el.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children) {
    if (c === null || c === undefined || c === false) continue;
    el.append(typeof c === "string" ? document.createTextNode(c) : c);
  }
}

export function h<K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Attrs = {}, ...children: Child[]): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  apply(el, attrs, children);
  return el;
}

const SVG_NS = "http://www.w3.org/2000/svg";

export function s<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Attrs = {}, ...children: Child[]): SVGElementTagNameMap[K] {
  const el = document.createElementNS(SVG_NS, tag);
  apply(el, attrs, children);
  return el;
}

/**
 * Splits a sentence on *emphasis* into nodes, so a view can write it inline.
 *
 * The views are plain DOM and nothing renders markdown, so a sentence written
 * with asterisks reaches the student with the asterisks in it. This is the one
 * piece of markup the copy is allowed, and it is turned into an element here.
 */
export function em(text: string): (string | HTMLElement)[] {
  return text.split(/\*([^*]+)\*/).map((part, i) => (i % 2 ? h("em", {}, part) : part));
}

/** A label with a subscript, e.g. X₃, as DOM rather than Unicode digits. */
export function sub(base: string, index: string | number, cls?: string): HTMLSpanElement {
  return h("span", { class: cls }, base, h("sub", {}, String(index)));
}

export function fmt(x: number, digits = 2): string {
  const t = x.toFixed(digits);
  // a value that rounds to zero has no sign to show: "−0.00" claims one
  if (/^-0\.?0*$/.test(t)) return t.slice(1);
  return x < 0 ? t.replace("-", "−") : t; // a true minus sign
}
