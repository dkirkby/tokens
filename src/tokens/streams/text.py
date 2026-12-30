"""Text stream: the sentences from ../attention (PLAN.md section 2.1).

Vendored from ../attention/src/attention/domains/text.py at commit 12811e0,
unchanged except for this header and the dropped Batch/Spec plumbing, which
belongs to that tool's classification task and not to this one. Keep the two
in step: this tool's text embedding is meant to be the X that tool attends
over, and `background_corpus` is the corpus both fit it on.

Six ambiguous words, each with four senses in four shared categories (music,
sport, nature, money), three cue words per sense, plus filler. The categories
are this tool's ground truth: a trained embedding should put a sense's three
cues together, and the four categories apart.
"""

from __future__ import annotations

import numpy as np

CATEGORIES = ("music", "sport", "nature", "money")
SENTENCE_LEN = 12

AMBIGUOUS = ("pitch", "range", "scale", "bar", "record", "ring")
CUES = {  # per word, one cue triple per class, in SPEC.classes order
    "pitch": (("choir", "melody", "singer"), ("umpire", "inning", "mound"), ("pine", "resin", "sap"), ("investor", "startup", "funding")),
    "range": (("soprano", "tenor", "vocal"), ("golf", "tee", "driver"), ("peak", "valley", "glacier"), ("budget", "price", "affordable")),
    "scale": (("piano", "octave", "keyboard"), ("climber", "rope", "harness"), ("snake", "lizard", "reptile"), ("growth", "profit", "enterprise")),
    "bar": (("tempo", "rhythm", "measure"), ("gymnast", "barbell", "lifter"), ("sand", "tide", "lagoon"), ("gold", "bullion", "ingot")),
    "record": (("vinyl", "album", "turntable"), ("medal", "champion", "olympics"), ("fossil", "sediment", "strata"), ("ledger", "audit", "accountant")),
    "ring": (("bell", "chime", "doorbell"), ("boxer", "punch", "referee"), ("trunk", "bark", "oak"), ("diamond", "jeweler", "carat")),
}
N_SENSES = len(CATEGORIES)
FILLER = (
    "the", "a", "we", "they", "saw", "near", "with", "old", "big", "small",
    "yesterday", "then", "there", "was", "very", "quietly", "again", "by", "and", "of",
)

N_WORDS = len(AMBIGUOUS)  # how many of the ambiguous words are in play (a prefix of AMBIGUOUS)
VOCAB = AMBIGUOUS + tuple(w for a in AMBIGUOUS for s in CUES[a] for w in s) + FILLER
INDEX = {w: i for i, w in enumerate(VOCAB)}
_cue_ids = np.array([[[INDEX[w] for w in CUES[a][s]] for s in range(N_SENSES)] for a in AMBIGUOUS])  # [words, 4, 3]
_amb_ids = np.array([INDEX[a] for a in AMBIGUOUS])
_fill_ids = np.array([INDEX[w] for w in FILLER])
N_OTHER = (3, 4)  # how many other ambiguous words, each with its own cue, share a sentence
P_CATEGORY = 0.25  # background sentences of one category across words, e.g. "choir tempo vinyl"
P_DICT = 0.15  # background sentences naming a word with cues of two of its senses, as a dictionary does
D = 16  # embedding dims: the senses do not fit in 8 (notes/stage0.md)


def background_corpus(n: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Sentences for fitting the embeddings: one sense of one word, with 1-3 of its cues."""
    out = []
    for _ in range(n):
        a, s = rng.integers(N_WORDS), rng.integers(N_SENSES)
        u = rng.random()
        fill = list(_fill_ids[rng.integers(0, _fill_ids.size, rng.integers(3, 8))])
        if u < P_CATEGORY:
            ws = rng.choice(N_WORDS, rng.integers(2, 5), replace=False)
            out.append(np.array([_cue_ids[w, s, rng.integers(3)] for w in ws] + fill))
            continue
        if u < P_CATEGORY + P_DICT:
            s2 = rng.choice(N_SENSES, 2, replace=False)
            out.append(np.array([_amb_ids[a]] + [_cue_ids[a, x, rng.integers(3)] for x in s2] + fill))
            continue
        k = rng.integers(1, 4)
        words = list(rng.choice(_cue_ids[a, s], k, replace=False))
        if rng.random() < 0.7:
            words.append(_amb_ids[a])
        words += list(_fill_ids[rng.integers(0, _fill_ids.size, rng.integers(3, 8))])
        out.append(np.array(words))
    return out
