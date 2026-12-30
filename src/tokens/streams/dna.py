"""DNA stream: a synthetic coding sequence (PLAN.md section 2.2).

A sequence of bases over ACGT, generated the way a coding region is read: a
start codon, a few hundred sense codons, a stop codon. The codons are drawn
through an amino acid sequence, never directly:

    amino acid chain  ->  one uniformly chosen synonymous codon per amino acid

so two codons of the same amino acid are **interchangeable**: they occur in
exactly the same contexts. That is the whole structure an embedding can find
here, and the genetic code is the held-out answer the gate checks against
(gate.py). Nothing in the pipeline is told the code.

The amino acid chain is a first-order Markov chain whose rows are a seeded
Dirichlet draw, fixed once as a generator constant. Each amino acid therefore
has its own distinctive distribution over what follows it, so a codon's
context identifies its amino acid and nothing finer. A chain with no
structure (i.i.d. amino acids) would leave every codon the same context
distribution and nothing to learn; a chain whose rows depended only on a class
of amino acids would identify the class and not the acid.

The reading frame is the lesson of Act 1: the same bases cut at offset 1 or 2
give triples that straddle two codons, whose contexts are mixtures, so the
amino acid structure is not there to be found. gate.py measures exactly that,
with the same labels.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BASES = "ACGT"  # the one public alphabet: ids are indices into this
BASE_ID = {b: i for i, b in enumerate(BASES)}

# The standard genetic code (NCBI translation table 1), written in the classic
# TCAG x TCAG x TCAG order, then re-keyed to this module's ACGT ids below.
_TCAG = "TCAG"
_CODE_TCAG = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"

STOP = "*"
START_CODON = "ATG"  # methionine


def _build_code() -> tuple[tuple[str, ...], str]:
    """(codon strings in ACGT id order, the amino acid of each)."""
    aa = {}
    for i, a in enumerate(_CODE_TCAG):
        codon = _TCAG[i // 16] + _TCAG[(i // 4) % 4] + _TCAG[i % 4]
        aa[codon] = a
    codons = tuple(b1 + b2 + b3 for b1 in BASES for b2 in BASES for b3 in BASES)
    return codons, "".join(aa[c] for c in codons)


CODONS, CODON_AA = _build_code()  # 64 codons, ACGT-major order; CODON_AA[i] is one letter or "*"
CODON_ID = {c: i for i, c in enumerate(CODONS)}
SENSE_IDS = tuple(i for i, a in enumerate(CODON_AA) if a != STOP)  # 61
STOP_IDS = tuple(i for i, a in enumerate(CODON_AA) if a == STOP)  # 3
AMINO_ACIDS = tuple(sorted({a for a in CODON_AA if a != STOP}))  # 20
SYNONYMS = {a: tuple(i for i in SENSE_IDS if CODON_AA[i] == a) for a in AMINO_ACIDS}

# Generator constants. ALPHA < 1 makes each amino acid's row peaky, so the rows
# differ from each other; TRANSITION_SEED fixes them for every run and every seed,
# as ../attention fixes its timbre recipes.
ALPHA = 0.3
TRANSITION_SEED = 7
N_CODONS = 300  # sense codons per sequence, between the start and the stop


def transition_matrix() -> np.ndarray:
    """[20, 20] P(next amino acid | this one): fixed, not reseeded per run."""
    rng = np.random.default_rng(TRANSITION_SEED)
    return rng.dirichlet(np.full(len(AMINO_ACIDS), ALPHA), size=len(AMINO_ACIDS))


@dataclass
class DnaBatch:
    bases: np.ndarray  # [n, L] uint8 ids into BASES
    codon_ids: np.ndarray  # [n, L // 3] int64, the true (frame 0) codons
    aa_ids: np.ndarray  # [n, L // 3] int64 into AMINO_ACIDS, -1 for start and stop


def generate(n: int, rng: np.random.Generator, n_codons: int = N_CODONS) -> DnaBatch:
    """n coding sequences: ATG, n_codons sense codons through the amino acid chain, a stop."""
    T = transition_matrix()
    n_aa = len(AMINO_ACIDS)
    # the amino acid chain, one row per sequence
    chain = np.zeros((n, n_codons), dtype=np.int64)
    chain[:, 0] = rng.integers(0, n_aa, n)
    u = rng.random((n, n_codons))
    cum = T.cumsum(1)
    for t in range(1, n_codons):
        chain[:, t] = (u[:, t, None] > cum[chain[:, t - 1]]).sum(1)
    # one uniformly chosen synonymous codon per amino acid
    syn = [np.array(SYNONYMS[a]) for a in AMINO_ACIDS]
    sizes = np.array([len(s) for s in syn])
    pick = (rng.random((n, n_codons)) * sizes[chain]).astype(np.int64)
    flat = np.concatenate(syn)
    offset = np.concatenate([[0], sizes.cumsum()[:-1]])
    body = flat[offset[chain] + pick]

    start = np.full((n, 1), CODON_ID[START_CODON], dtype=np.int64)
    stop = np.array(STOP_IDS)[rng.integers(0, len(STOP_IDS), (n, 1))]
    codon_ids = np.concatenate([start, body, stop], axis=1)
    aa_ids = np.concatenate([np.full((n, 1), -1), chain, np.full((n, 1), -1)], axis=1)

    letters = np.array([[BASE_ID[b] for b in c] for c in CODONS], dtype=np.uint8)  # [64, 3]
    bases = letters[codon_ids].reshape(n, -1)
    return DnaBatch(bases=bases, codon_ids=codon_ids, aa_ids=aa_ids)


def text(bases: np.ndarray) -> str:
    """One sequence as letters, for display and for the round-trip check."""
    return "".join(BASES[b] for b in bases)
