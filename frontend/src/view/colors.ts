// The semantic colors, by role. The values live once, in styles.css, as custom
// properties redefined for dark mode, so SVG uses `var(--x)` and a theme change
// repaints without a re-render. Only a canvas needs the resolved value.
//
// Inherited from ../attention where the meaning is the same: X slate for
// embeddings, negatives hatched. Selection is not inherited: there it is a
// neutral glow, here it is magenta, the same mark on the selected token wherever
// it appears (notes/stage8.md). Q red, K teal and
// V amber are NOT used here: those roles do not exist in this tool, and
// reusing their hues would break the palette the siblings share.
//
// Groups (a sense category, an amino acid) use two hues, not a ramp: at most
// two are ever on screen at once, because a map is an all-pairs case and no
// larger set clears the floors (notes/stage2.md). Every colored mark also
// carries its own label, so color is never the only signal.

export const ROLE = {
  x: "var(--x)", // the embedding, and the embedding bars
  group: "var(--group-a)", // the group being looked at
  other: "var(--group-b)", // the one group it is compared with
  select: "var(--select)", // the selected token, and nothing else
  cut: "var(--cut)", // token boundaries: an ink rule, not a hue
  ink: "var(--ink)",
  inkDim: "var(--ink-dim)",
  line: "var(--line)",
  surface: "var(--surface)",
} as const;

export type Role = keyof typeof ROLE;

/** The current value of a custom property, for canvas drawing. */
export function resolve(prop: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(prop).trim();
}
