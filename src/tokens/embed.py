"""Embeddings: skip-gram, the co-occurrence baseline, and how they are judged.

Skip-gram with negative sampling (PLAN.md section 3.2) learns one vector per
token from the company it keeps. The context is a **bag**: a neighbour two to
the left and one two to the right enter the same way, and nothing here knows
the order within a window. That is why this tool can come before position
encodings are taught.

The judge is `purity` (PLAN.md section 3.3): for each token with a known group
-- a cue word's category, a codon's amino acid -- how many of its nearest
neighbours share that group. Nothing in training is told the groups.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


# ---- turning sequences into (center, context) pairs --------------------------


def pairs(seqs: list[np.ndarray], window: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Every (center, context) pair. window=None pairs everything in a sequence.

    None is for the text corpus, whose sentences are bags of words with no
    order to respect (the same co-occurrence the PPMI baseline counts); an
    integer is for a real sequence like DNA, where a token's context is the
    tokens within that many places, in either direction.
    """
    centers: list[np.ndarray] = []
    contexts: list[np.ndarray] = []
    for s in seqs:
        n = len(s)
        if n < 2:
            continue
        if window is None:
            c = np.repeat(s, n - 1)
            o = np.concatenate([np.delete(s, i) for i in range(n)])
        else:
            offs = [d for d in range(-window, window + 1) if d != 0]
            c = np.concatenate([s[max(0, -d) : n - max(0, d)] for d in offs])
            o = np.concatenate([s[max(0, d) : n - max(0, -d)] for d in offs])
        centers.append(c)
        contexts.append(o)
    return np.concatenate(centers), np.concatenate(contexts)


# ---- skip-gram ---------------------------------------------------------------


@dataclass(frozen=True)
class SkipGramConfig:
    d: int = 8
    epochs: int = 5
    batch: int = 4096
    lr: float = 0.01
    negatives: int = 5
    power: float = 0.75  # the usual unigram^0.75 negative-sampling distribution


@dataclass
class SkipGramResult:
    table: np.ndarray  # [vocab, d] the embedding (the input table V)
    output: np.ndarray  # [vocab, d] the output table U, kept for the browser's step
    losses: list[float]  # mean loss per epoch, to show that it converged


def train_skipgram(center: np.ndarray, context: np.ndarray, vocab_size: int, cfg: SkipGramConfig, seed: int) -> SkipGramResult:
    g = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng():
        torch.random.manual_seed(seed)
        V = torch.nn.Parameter(torch.randn(vocab_size, cfg.d, generator=g) * 0.1)
        U = torch.nn.Parameter(torch.randn(vocab_size, cfg.d, generator=g) * 0.1)
    opt = torch.optim.Adam([V, U], lr=cfg.lr)

    counts = np.bincount(context, minlength=vocab_size).astype(np.float64)
    probs = counts**cfg.power
    noise = torch.as_tensor(probs / probs.sum(), dtype=torch.float32)
    c_all = torch.as_tensor(center)
    o_all = torch.as_tensor(context)

    losses = []
    for _ in range(cfg.epochs):
        order = torch.randperm(len(c_all), generator=g)
        total, seen = 0.0, 0
        for idx in order.split(cfg.batch):
            c, o = c_all[idx], o_all[idx]
            neg = torch.multinomial(noise, len(idx) * cfg.negatives, replacement=True, generator=g).view(len(idx), cfg.negatives)
            loss = skipgram_loss(V, U, c, o, neg)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
            seen += len(idx)
        losses.append(total / seen)
    return SkipGramResult(table=V.detach().numpy().copy(), output=U.detach().numpy().copy(), losses=losses)


def skipgram_loss(V: torch.Tensor, U: torch.Tensor, c: torch.Tensor, o: torch.Tensor, neg: torch.Tensor) -> torch.Tensor:
    """-log sigma(v_c . u_o) - sum_n log sigma(-v_c . u_n), averaged over the batch."""
    v = V[c]
    pos = torch.nn.functional.logsigmoid((v * U[o]).sum(-1))
    negs = torch.nn.functional.logsigmoid(-(v.unsqueeze(1) * U[neg]).sum(-1)).sum(-1)
    return -(pos + negs).mean()


# ---- the co-occurrence baseline (../attention's recipe) -----------------------


def ppmi_svd(seqs: list[np.ndarray], vocab_size: int, d: int) -> np.ndarray:
    """PPMI of whole-sequence co-occurrence, truncated by SVD.

    Copied in behaviour from ../attention/src/attention/tokenize.py:WordVectors,
    so that the agreement check in PLAN.md section 3.4 compares this tool's
    skip-gram against the very table that tool uses.
    """
    counts = np.zeros((vocab_size, vocab_size))
    for s in seqs:
        u = np.unique(s)
        counts[np.ix_(u, u)] += 1
    np.fill_diagonal(counts, 0)
    total = counts.sum()
    row = counts.sum(1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(counts * total / (row * row.T))
    ppmi = np.where(np.isfinite(pmi) & (pmi > 0), pmi, 0.0)
    u, s, _ = np.linalg.svd(ppmi)
    table = u[:, :d] * np.sqrt(s[:d])
    std = table.std(0)
    return ((table - table.mean(0)) / np.where(std > 0, std, 1.0)).astype(np.float32)


@dataclass
class PCA:
    """Whitened PCA: the embedding of a stream that has no vocabulary.

    Copied in behaviour from ../attention/src/attention/tokenize.py:PCA, so
    that this tool's 0.2 s frames and 8x8 patches give that tool's X exactly.
    """

    mean: np.ndarray
    scale: np.ndarray
    components: np.ndarray  # [f, d], whitened

    @classmethod
    def fit(cls, feats: np.ndarray, d: int) -> "PCA":
        f = feats.reshape(-1, feats.shape[-1]).astype(np.float64)
        mean = f.mean(0)
        scale = f.std(0)
        scale[scale < 1e-8] = 1.0
        z = (f - mean) / scale
        evals, evecs = np.linalg.eigh(np.cov(z, rowvar=False))
        order = np.argsort(evals)[::-1][:d]
        comps = evecs[:, order] / np.sqrt(np.maximum(evals[order], 1e-12))
        return cls(mean, scale, comps)

    def __call__(self, feats: np.ndarray) -> np.ndarray:
        return (((feats - self.mean) / self.scale) @ self.components).astype(np.float32)


def map2(table: np.ndarray) -> tuple[np.ndarray, float]:
    """The tokens as a 2-D scatter, and the share of their variance it keeps.

    Act 3's map (PLAN.md section 5.4). At d = 2 the plane *is* the embedding, so
    nothing is projected and nothing is lost; above that it is the first two
    principal components of the rows, and the fraction kept is shown with it.

    An eigenvector is only defined up to its sign, and the browser fits this
    same projection on a table the student may have edited. So the sign is
    pinned the way scikit-learn pins it -- the largest-magnitude entry of each
    component is made positive -- and the two implementations are comparable
    coordinate for coordinate.
    """
    rows = np.asarray(table, dtype=np.float64)
    centered = rows - rows.mean(0)
    if rows.shape[1] <= 2:
        return centered, 1.0
    evals, evecs = np.linalg.eigh(np.cov(centered, rowvar=False))
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    comps = evecs[:, order[:2]].copy()
    for j in range(comps.shape[1]):
        if comps[np.argmax(np.abs(comps[:, j])), j] < 0:
            comps[:, j] *= -1
    total = float(evals.sum())
    kept = float(evals[:2].sum()) / total if total > 1e-12 else 0.0
    return centered @ comps, kept


def random_table(vocab_size: int, d: int, seed: int) -> np.ndarray:
    """The baseline the gate measures against: a table nothing was learned into."""
    return (np.random.default_rng(seed).standard_normal((vocab_size, d)) * 0.1).astype(np.float32)


# ---- judging -----------------------------------------------------------------


def cosine(table: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(table, axis=1, keepdims=True)
    unit = table / np.where(norm > 0, norm, 1.0)
    return unit @ unit.T


def purity(table: np.ndarray, labels: np.ndarray) -> tuple[float, dict[int, float]]:
    """Mean share of a token's nearest neighbours that share its group.

    For a token in a group of g members, the g-1 nearest other tokens in the
    whole vocabulary are counted, so a perfect score means its group is exactly
    its neighbourhood. Tokens with no group (labels < 0) and groups of one are
    skipped: they have no same-group neighbour to find.
    """
    sims = cosine(table)
    np.fill_diagonal(sims, -np.inf)
    sizes = {g: int((labels == g).sum()) for g in set(labels.tolist()) if g >= 0}
    per_token: dict[int, list[float]] = {g: [] for g in sizes}
    for i, g in enumerate(labels):
        g = int(g)
        if g < 0 or sizes[g] < 2:
            continue
        k = sizes[g] - 1
        top = np.argpartition(-sims[i], k)[:k]
        per_token[g].append(float((labels[top] == g).mean()))
    scores = [v for vs in per_token.values() for v in vs]
    by_group = {g: float(np.mean(v)) for g, v in per_token.items() if v}
    return (float(np.mean(scores)) if scores else float("nan")), by_group


def chance_purity(labels: np.ndarray) -> float:
    """What purity a table with no information scores: (g-1)/(V-1), averaged."""
    V = len(labels)
    sizes = {g: int((labels == g).sum()) for g in set(labels.tolist()) if g >= 0}
    scores = [(sizes[int(g)] - 1) / (V - 1) for g in labels if int(g) >= 0 and sizes[int(g)] >= 2]
    return float(np.mean(scores)) if scores else float("nan")


def procrustes_similarity(A: np.ndarray, B: np.ndarray) -> float:
    """Mean cosine between corresponding rows after the best rotation of A onto B.

    Both tables are centred and scaled first, so this asks whether they put the
    tokens in the same arrangement, not whether they chose the same axes.
    """
    def prep(M: np.ndarray) -> np.ndarray:
        M = M - M.mean(0)
        return M / (np.linalg.norm(M) or 1.0)

    a, b = prep(np.asarray(A, float)), prep(np.asarray(B, float))
    u, _, vt = np.linalg.svd(a.T @ b)
    rotated = a @ (u @ vt)
    na = np.linalg.norm(rotated, axis=1)
    nb = np.linalg.norm(b, axis=1)
    ok = (na > 0) & (nb > 0)
    return float(((rotated[ok] * b[ok]).sum(1) / (na[ok] * nb[ok])).mean())
