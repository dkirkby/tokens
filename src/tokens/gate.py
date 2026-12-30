"""Stage 0: does a learned embedding really recover the structure? (PLAN.md section 3.3)

For every discrete domain, every tokenization and every embedding dimension,
train skip-gram over three seeds and measure **neighbour purity** against the
groups the pipeline was never told: a cue word's category, a codon's amino
acid. Compare against two baselines -- a random table, and the chance level a
table with no information scores, which is what one-hot ids give.

A setting passes if trained purity beats the random table by MARGIN points.
For DNA the reading frame is the point: frame 0 must pass and frames 1 and 2
must fail, judged with the *same* labels, because a tokenization that cuts in
the wrong place leaves the structure unfindable.

**If nothing passes, stop and report rather than tune until something does.**
Any change to a generator is recorded in notes/stage0.md with its reason.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from . import corpus as corpus_mod
from .embed import SkipGramConfig, chance_purity, ppmi_svd, procrustes_similarity, purity, pairs, random_table, train_skipgram

MARGIN = 30.0  # percentage points over the random table
SEEDS = (0, 1, 2)
D_STOPS = (2, 4, 8, 16)


def run_one(args) -> dict:
    key, d, seed = args
    torch.set_num_threads(1)
    case = corpus_mod.case(key)
    cfg = SkipGramConfig(d=d)
    c, o = pairs(case.seqs, case.window)
    res = train_skipgram(c, o, case.tokenization.vocab_size, cfg, seed=seed)
    out = {"case": key, "d": d, "seed": seed, "loss": res.losses[-1], "loss_first": res.losses[0]}
    for name, labels in case.labels.items():
        trained, _ = purity(res.table, labels)
        rand, _ = purity(random_table(case.tokenization.vocab_size, d, seed=1000 + seed), labels)
        out[f"purity_{name}"] = 100 * trained
        out[f"random_{name}"] = 100 * rand
        out[f"chance_{name}"] = 100 * chance_purity(labels)
    if case.compare_ppmi:
        svd = ppmi_svd(case.seqs, case.tokenization.vocab_size, d)
        out["procrustes"] = procrustes_similarity(res.table, svd)
        for name, labels in case.labels.items():
            svd_purity, _ = purity(svd, labels)
            out[f"ppmi_purity_{name}"] = 100 * svd_purity
    return out


def main(out_dir: Path, workers: int | None = None) -> dict:
    keys = corpus_mod.CASES
    jobs = [(k, d, s) for k in keys for d in D_STOPS for s in SEEDS]
    start = time.time()
    print(f"{len(jobs)} runs: {len(keys)} tokenizations x {len(D_STOPS)} dimensions x {len(SEEDS)} seeds")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = []
        for i, row in enumerate(pool.map(run_one, jobs), start=1):
            rows.append(row)
            print(f"  [{i}/{len(jobs)}] {row['case']} d={row['d']} seed={row['seed']} " + " ".join(f"{k}={row[k]:.1f}" for k in row if k.startswith("purity_")))
    facts = corpus_mod.facts()
    report = {
        "margin": MARGIN,
        "seeds": list(SEEDS),
        "d_stops": list(D_STOPS),
        "config": asdict(SkipGramConfig()),
        "facts": facts,
        "runs": rows,
        "summary": summarize(rows),
        "seconds": round(time.time() - start, 1),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stage0.json").write_text(json.dumps(report, indent=1, default=float))
    return report


def summarize(rows: list[dict]) -> list[dict]:
    """Mean and spread over seeds, per case, dimension and group, with the verdict."""
    out = []
    names = sorted({k[len("purity_") :] for r in rows for k in r if k.startswith("purity_")})
    for case in sorted({r["case"] for r in rows}):
        for d in sorted({r["d"] for r in rows}):
            sel = [r for r in rows if r["case"] == case and r["d"] == d]
            if not sel:
                continue
            item = {"case": case, "d": d, "loss": float(np.mean([r["loss"] for r in sel]))}
            for name in names:
                if f"purity_{name}" not in sel[0]:
                    continue
                vals = np.array([r[f"purity_{name}"] for r in sel])
                rand = np.array([r[f"random_{name}"] for r in sel])
                item[name] = {
                    "purity": float(vals.mean()),
                    "spread": float(vals.max() - vals.min()),
                    "random": float(rand.mean()),
                    "chance": float(sel[0][f"chance_{name}"]),
                    "gain": float(vals.mean() - rand.mean()),
                    "passes": bool(vals.mean() - rand.mean() >= MARGIN),
                }
                if f"ppmi_purity_{name}" in sel[0]:
                    item[name]["ppmi_purity"] = float(np.mean([r[f"ppmi_purity_{name}"] for r in sel]))
            if "procrustes" in sel[0]:
                item["procrustes"] = float(np.mean([r["procrustes"] for r in sel]))
            out.append(item)
    return out
