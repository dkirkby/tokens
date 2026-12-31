// The snapshot's shape, mirroring src/tokens/export.py (PLAN.md section 4).
// Change this file, that one and README.md's schema together.

export type DomainId = "text" | "dna" | "audio" | "image";

/** A group a token may belong to, which nothing in training was told: a cue
 *  word's category, a codon's amino acid. -1 means the token has no group. */
export interface Groups {
  labels: number[];
  names: string[];
}

/** One embedding per dimension, plus the baselines a student compares against. */
export interface Embedding {
  d_stops: number[];
  random_seed: number;
  trained: Record<string, number[][]>;
  output: Record<string, number[][]>; // skip-gram's output table: a step moves it too
  random: Record<string, number[][]>;
  ppmi?: Record<string, number[][]>; // ../attention's co-occurrence table
  procrustes?: Record<string, number>;
  purity: Record<string, Record<string, number>>;
  chance: Record<string, number>;
}

/** The fixed batch one gradient step runs on. */
export interface StepBatch {
  center: number[];
  context: number[];
  negatives: number[][];
}

/** A stream cut into pieces drawn from a vocabulary: text and DNA. */
export interface VocabTokenization {
  name: string;
  title: string;
  kind: "vocab";
  note: string;
  vocab: string[];
  vocab_size: number;
  partition: boolean; // false for overlapping k-mers: lossless, but not a cut
  corpus_tokens: number; // mean pieces per stream over the whole corpus, not the six shown
  same_as?: string; // BPE merged to exhaustion *is* the word tokenization
  streams: { ids: number[]; starts: number[] }[];
  groups?: Record<string, Groups>;
  embedding?: Embedding;
  step?: StepBatch;
}

/** A stream cut into windows, which carry measurements and have no vocabulary. */
export interface WindowTokenization {
  name: string;
  title: string;
  kind: "window";
  note: string;
  size: number;
  grid: [number, number] | null;
  handoff: boolean; // the cut ../attention attends over
  n_tokens: number;
  n_features: number;
  feature_names: string[];
  starts: number[];
  streams: { feats: number[][] }[];
  pca: Record<string, { mean: number[]; scale: number[]; components: number[][] }>;
}

export type Tokenization = VocabTokenization | WindowTokenization;

export interface Domain {
  id: DomainId;
  title: string;
  kind: DomainId;
  summary: string;
  streams: { id: string; payload: unknown; amino_acids?: number[] }[];
  tokenizations: Tokenization[];
  /** Text only: the sentences the tables were trained on, which are not the ones shown. */
  corpus?: { sentences: number; example: string; ambiguous: string[]; filler: number };
  alphabet?: string[];
  merges?: [string, string][];
  merges_to_words?: number;
  /** Vocabulary size and mean sequence length after each merge, over the
   *  corpus: the curve Act 1's Merge button walks along. */
  bpe_curve?: { k: number; vocab: number; tokens: number }[];
  genetic_code?: { codons: string[]; amino_acid: string; names: string[] };
  learning_rates?: number[];
  image_size?: number;
  stretch?: number;
  stage0?: Record<string, unknown>;
}

export interface Manifest {
  schema: number;
  torch: string;
  d_stops: number[];
  domains: DomainId[];
  seeds: Record<string, number>;
  learning_rates: number[];
  files: Record<string, string>;
}

export type Matrix = number[][];
export type Vector = number[];
