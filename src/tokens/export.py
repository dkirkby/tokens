"""Stage 1: the committed snapshot and the golden fixtures (PLAN.md section 4).

`publish` writes frontend/public/data: one manifest, one file per domain, and
the display clips as WAVs, plus frontend/tests/fixtures, the goldens the
browser's own arithmetic is checked against. `verify` re-reads what was
written and re-derives every golden from the snapshot alone, so a snapshot
that disagrees with itself cannot sit in the repository unnoticed.

**Nothing else writes frontend/public/data.** Edit the pipeline and republish.
"""

from __future__ import annotations

import hashlib
import json
import wave
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from . import corpus as corpus_mod
from . import train as train_mod
from .embed import PCA, chance_purity, cosine, map2, purity, skipgram_loss
from .features import feature_names
from .streams import astro as astro_mod
from .streams import dna as dna_mod
from .streams import echoes as echoes_mod
from .streams import text as text_mod
from .tokenizers import bpe as bpe_mod
from .tokenizers import cuts, windows
from .tokenizers.base import Tokenization, round_trip

SCHEMA = 1
NEIGHBOURS = 5  # how many nearest neighbours the goldens pin per probed token
BPE_STOPS = (0, 1, 2, 10, 50, 166, None)  # merge counts the goldens pin, None = all


def with_domain_vocab(tok: Tokenization, key: str) -> Tokenization:
    """Re-index a display cut onto the vocabulary the whole corpus produces.

    The display streams are a sample: a token's id must mean the same thing as
    in the embedding table, which was trained over the corpus. Any piece the
    sample holds and the corpus does not is appended rather than dropped.
    """
    corpus_vocab = corpus_mod.case(key).tokenization.vocab
    known = set(corpus_vocab)
    full = corpus_vocab + tuple(p for p in tok.vocab if p not in known)
    index = {w: i for i, w in enumerate(full)}
    ids = [np.array([index[tok.vocab[i]] for i in arr], dtype=np.int64) for arr in tok.ids]
    return replace(tok, vocab=full, ids=ids)


def r6(a) -> list:
    """Rounded for the snapshot: six decimals is far inside float32's precision."""
    return np.round(np.asarray(a, dtype=np.float64), 6).tolist()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":")) + "\n")


# ---- per-domain snapshots -----------------------------------------------------


def _vocab_tokenization_json(tok: Tokenization, corpus_key: str, streams: list[str], groups: bool = True) -> dict:
    """One vocabulary cut, as the snapshot carries it.

    `corpus_tokens` is the mean pieces per stream over the whole corpus, not
    over the six streams shown: it is what the trade-off plot marks, and like
    the vocabulary it has to be the domain's number.
    """
    case = corpus_mod.case(corpus_key)
    out = {
        "name": tok.name,
        "title": tok.title,
        "kind": "vocab",
        "note": tok.note,
        "vocab": list(tok.vocab),
        "vocab_size": tok.vocab_size,
        "partition": bool(tok.is_partition(0)),
        "corpus_tokens": round(float(np.mean([len(ids) for ids in case.tokenization.ids])), 4),
        "streams": [{"ids": tok.ids[s].tolist(), "starts": tok.starts[s].tolist()} for s in range(len(streams))],
    }
    if groups:
        out["groups"] = {
            g: {"labels": case.labels[g].tolist(), "names": list(case.group_names[g])}
            for g in case.labels
        }
    return out


def _window_tokenization_json(cut: windows.WindowCut, pcas: dict[int, PCA]) -> dict:
    return {
        "name": cut.name,
        "title": cut.title,
        "kind": "window",
        "note": cut.note,
        "size": cut.size,
        "grid": list(cut.grid) if cut.grid else None,
        "handoff": cut.handoff,
        "n_tokens": cut.n_tokens,
        "n_features": cut.n_features,
        "feature_names": list(feature_names("audio" if cut.grid is None else "image", cut.size)),
        "starts": cut.starts.tolist(),
        "streams": [{"feats": r6(f)} for f in cut.feats],
        "pca": {
            str(d): {"mean": r6(p.mean), "scale": r6(p.scale), "components": r6(p.components)}
            for d, p in pcas.items()
        },
    }


def _tables_json(tables: train_mod.Tables, labels: dict[str, np.ndarray]) -> dict:
    out: dict = {
        "d_stops": list(tables.trained),
        "random_seed": train_mod.RANDOM_SEED,
        "trained": {str(d): r6(t) for d, t in tables.trained.items()},
        "output": {str(d): r6(t) for d, t in tables.output.items()},
        "random": {str(d): r6(t) for d, t in tables.random.items()},
        "purity": {g: {str(d): round(v, 4) for d, v in per.items()} for g, per in tables.purity.items()},
        "chance": {g: round(100 * chance_purity(lab), 4) for g, lab in labels.items()},
    }
    if tables.ppmi:
        out["ppmi"] = {str(d): r6(t) for d, t in tables.ppmi.items()}
        out["procrustes"] = {str(d): round(v, 6) for d, v in (tables.procrustes or {}).items()}
    return out


def text_json(stage0: dict) -> dict:
    sentences = train_mod.display_text()
    streams = [cuts.text_stream(s) for s in sentences]
    merges = corpus_mod.text_merges()
    half = replace(cuts.text_bpe(streams, merges, corpus_mod.merges_to_words() // 2), name="bpe_half", title="BPE, halfway")
    toks = [
        with_domain_vocab(cuts.text_chars(streams), "text/chars"),
        with_domain_vocab(half, "text/bpe_half"),
        with_domain_vocab(cuts.text_bpe(streams, merges, None), "text/bpe_full"),
        with_domain_vocab(cuts.text_words(streams), "text/words"),
    ]
    tok_json = [
        _vocab_tokenization_json(toks[0], "text/chars", streams, groups=False),
        _vocab_tokenization_json(toks[1], "text/bpe_half", streams),
        _vocab_tokenization_json(toks[2], "text/bpe_full", streams, groups=False),
        _vocab_tokenization_json(toks[3], "text/words", streams),
    ]
    tok_json[2]["same_as"] = "words"  # merged to exhaustion, BPE is the word tokenization
    for name, key in (("bpe_half", "text/bpe_half"), ("words", "text/words")):
        j = next(t for t in tok_json if t["name"] == name)
        j["embedding"] = _tables_json(train_mod.train_case(key), corpus_mod.case(key).labels)
        j["step"] = {k: v.tolist() for k, v in train_mod.step_batch(key).items()}
    return {
        "id": "text",
        "title": "Text",
        "kind": "text",
        "summary": "a sentence with one ambiguous word, and the cues that fix its sense",
        "corpus": {  # what the page says about where the tables came from
            "sentences": corpus_mod.TEXT_SENTENCES,
            "example": corpus_mod.text_example(),
            "ambiguous": list(text_mod.AMBIGUOUS),
            "filler": len(text_mod.FILLER),
        },
        "alphabet": list(cuts.TEXT_ALPHABET),
        "merges": [list(m) for m in merges],
        "merges_to_words": corpus_mod.merges_to_words(),
        "bpe_curve": corpus_mod.bpe_curve("text"),
        "streams": [{"id": f"s{i + 1}", "payload": s} for i, s in enumerate(streams)],
        "tokenizations": tok_json,
        "learning_rates": list(train_mod.LEARNING_RATES),
        "stage0": stage0,
    }


def dna_json(stage0: dict) -> dict:
    batch = train_mod.display_dna()
    streams = [cuts.dna_stream(b) for b in batch.bases]
    merges = corpus_mod.dna_merges()
    tok_json = [
        _vocab_tokenization_json(with_domain_vocab(cuts.dna_bases(streams), "dna/bases"), "dna/bases", streams, groups=False),
        _vocab_tokenization_json(with_domain_vocab(cuts.dna_codons(streams, 0), "dna/codons0"), "dna/codons0", streams),
        _vocab_tokenization_json(with_domain_vocab(cuts.dna_codons(streams, 1), "dna/codons1"), "dna/codons1", streams),
        _vocab_tokenization_json(with_domain_vocab(cuts.dna_codons(streams, 2), "dna/codons2"), "dna/codons2", streams),
        _vocab_tokenization_json(with_domain_vocab(cuts.dna_kmers(streams), "dna/kmers"), "dna/kmers", streams),
        _vocab_tokenization_json(with_domain_vocab(cuts.dna_bpe(streams, merges), "dna/bpe"), "dna/bpe", streams, groups=False),
    ]
    for name, key in (("codons", "dna/codons0"), ("codons1", "dna/codons1"), ("codons2", "dna/codons2")):
        j = next(t for t in tok_json if t["name"] == name)
        j["embedding"] = _tables_json(train_mod.train_case(key), corpus_mod.case(key).labels)
        j["step"] = {k: v.tolist() for k, v in train_mod.step_batch(key).items()}
    return {
        "id": "dna",
        "title": "DNA",
        "kind": "dna",
        "summary": "a coding sequence: a start codon, sense codons, a stop",
        "alphabet": list(dna_mod.BASES),
        "merges": [list(m) for m in merges],
        "bpe_curve": corpus_mod.bpe_curve("dna"),
        "genetic_code": {"codons": list(dna_mod.CODONS), "amino_acid": dna_mod.CODON_AA, "names": list(dna_mod.AMINO_ACIDS)},
        "streams": [
            {"id": f"s{i + 1}", "payload": s, "amino_acids": [int(a) for a in batch.aa_ids[i]]}
            for i, s in enumerate(streams)
        ],
        "tokenizations": tok_json,
        "learning_rates": list(train_mod.LEARNING_RATES),
        "stage0": stage0,
    }


def _audio_events(onset_of: np.ndarray, echo_of: np.ndarray) -> list[dict]:
    """What the generator put in one clip, in the order it is heard. Notes are
    numbered by when they start; an echo carries its note's number, and one that
    would fall after the end of the clip is not there."""
    order = [int(j) for j in onset_of if j >= 0]
    return [
        {"kind": kind, "note": order.index(int(j)), "start": frame * echoes_mod.SLOT, "length": echoes_mod.SLOT}
        for frame in range(echoes_mod.N_FRAMES)
        for kind, j in (("note", onset_of[frame]), ("echo", echo_of[frame]))
        if j >= 0
    ]


def _image_objects(kind: np.ndarray, label: int) -> list[str | None]:
    """What the generator put in each 8x8 cell. ../attention's faint target is an
    ordinary star or galaxy here, where nothing is being classified."""
    names = {astro_mod.EMPTY: None, astro_mod.STAR: "star", astro_mod.GALAXY: "galaxy", astro_mod.COSMIC: "cosmic ray"}
    return [names[int(k)] if k != astro_mod.TARGET else astro_mod.SPEC.classes[label] for k in kind]


def audio_json(audio_dir: Path) -> dict:
    batch = train_mod.display_audio()
    waves = batch.extra["wave"]
    cutlist = train_mod.audio_cuts(waves)
    train_feats = {c.name: windows.frames(train_mod.training_waves(), c.size).feats for c in cutlist}
    scale = 0.9 / np.abs(waves).max()  # one gain for every clip, so loudness compares
    streams = []
    for i in range(len(waves)):
        pcm = np.round(np.clip(waves[i] * scale, -1, 1) * 32767).astype("<i2")
        name = f"s{i + 1}.wav"
        with wave.open(str(audio_dir / name), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(echoes_mod.SR)
            w.writeframes(pcm.tobytes())
        payload = {
            "wav": f"audio/{name}",
            "sample_rate": echoes_mod.SR,
            "samples": int(waves.shape[1]),
            "events": _audio_events(batch.extra["onset_of"][i], batch.extra["echo_of"][i]),
        }
        streams.append({"id": f"s{i + 1}", "payload": payload})
    return {
        "id": "audio",
        "title": "Audio",
        "kind": "audio",
        "summary": "a clip of notes, each echoing later",
        "streams": streams,
        "tokenizations": [_window_tokenization_json(c, train_mod.fit_window_pcas(c.name, train_feats[c.name])) for c in cutlist],
    }


def image_json() -> dict:
    batch = train_mod.display_image()
    images = np.stack([astro_mod.image(p) for p in batch.extra["pixels"]])
    sharp = train_mod.display_image_sharp()
    assert (sharp.extra["kind"] == batch.extra["kind"]).all() and (sharp.label == batch.label).all()
    sharp_images = np.stack([astro_mod.image(p) for p in sharp.extra["pixels"]])
    cutlist = train_mod.image_cuts(images)
    train_images = train_mod.training_images()
    out = {
        "id": "image",
        "title": "Image",
        "kind": "image",
        "summary": "a sky field of stars, galaxies and cosmic rays",
        "image_size": windows.IMAGE_SIZE,
        "stretch": astro_mod.STRETCH,
        "streams": [
            {
                "id": f"s{i + 1}",
                "payload": {
                    "pixels": r6(np.arcsinh(images[i] / astro_mod.STRETCH)),
                    "sharp": r6(np.arcsinh(sharp_images[i] / astro_mod.STRETCH)),
                    "objects": _image_objects(batch.extra["kind"][i], int(batch.label[i])),
                    "seeing": round(float(batch.extra["seeing"][i]), 3),
                },
            }
            for i in range(len(images))
        ],
        "tokenizations": [],
    }
    for c in cutlist:
        pcas = train_mod.fit_window_pcas(c.name, windows.patches(train_images, c.size).feats)
        out["tokenizations"].append(_window_tokenization_json(c, pcas))
    return out


# ---- goldens ------------------------------------------------------------------


def _golden_vocab(tok_json: dict, probe: list[int]) -> dict:
    """What the browser must reproduce for one vocabulary tokenization."""
    out: dict = {"name": tok_json["name"], "vocab_size": tok_json["vocab_size"]}
    if "embedding" not in tok_json:
        return out
    emb = tok_json["embedding"]
    groups = tok_json.get("groups", {})
    out["per_d"] = {}
    for d_s, table in emb["trained"].items():
        T = np.asarray(table, dtype=np.float64)
        sims = cosine(T)
        np.fill_diagonal(sims, -np.inf)
        xy, kept = map2(T)
        out["per_d"][d_s] = {
            "neighbours": {str(i): np.argsort(-sims[i])[:NEIGHBOURS].tolist() for i in probe},
            "similarity": {str(i): r6(np.sort(-sims[i])[:NEIGHBOURS] * -1) for i in probe},
            "purity": {g: round(100 * purity(T, np.asarray(groups[g]["labels"]))[0], 4) for g in groups},
            # Act 3's map, which the browser re-fits on whatever table is loaded
            "map": {"xy": r6(xy), "variance": round(kept, 6)},
        }
    # one gradient step on the fixed batch, at every learning rate
    step = tok_json["step"]
    out["step"] = {}
    for d_s in emb["trained"]:
        V = torch.tensor(emb["trained"][d_s], dtype=torch.float64, requires_grad=True)
        U = torch.tensor(emb["output"][d_s], dtype=torch.float64, requires_grad=True)
        c = torch.tensor(step["center"])
        o = torch.tensor(step["context"])
        neg = torch.tensor(step["negatives"])
        loss = skipgram_loss(V, U, c, o, neg)
        gV, gU = torch.autograd.grad(loss, [V, U])
        entry = {"loss": round(float(loss.detach()), 9), "grad_V": r6(gV), "grad_U": r6(gU), "after": {}}
        for lr in train_mod.LEARNING_RATES:
            nV = V.detach() - lr * gV
            nU = U.detach() - lr * gU
            entry["after"][str(lr)] = {
                "loss": round(float(skipgram_loss(nV, nU, c, o, neg)), 9),
                "table": r6(nV),
            }
        out["step"][d_s] = entry
    return out


def golden(domain: dict) -> dict:
    out: dict = {"id": domain["id"], "tokenizations": []}
    if domain["kind"] in ("text", "dna"):
        for tok in domain["tokenizations"]:
            probe = sorted({0, 1, tok["vocab_size"] // 2, tok["vocab_size"] - 1})
            out["tokenizations"].append(_golden_vocab(tok, probe))
        streams = [s["payload"] for s in domain["streams"]]
        merges = [tuple(m) for m in domain["merges"]]
        split = cuts.text_words_of if domain["kind"] == "text" else bpe_mod.whole
        # key "all" for the whole merge list, so the browser's key is not Python's "None"
        out["bpe"] = {("all" if k is None else str(k)): [bpe_mod.apply(s, merges, k, split) for s in streams] for k in BPE_STOPS}
    else:
        for tok in domain["tokenizations"]:
            entry = {"name": tok["name"], "X": {}}
            for d_s, p in tok["pca"].items():
                pca = PCA(np.asarray(p["mean"]), np.asarray(p["scale"]), np.asarray(p["components"]))
                entry["X"][d_s] = [r6(pca(np.asarray(s["feats"], dtype=np.float64))) for s in tok["streams"]]
            out["tokenizations"].append(entry)
    return out


# ---- publish and verify -------------------------------------------------------


def publish(stage0_path: Path, data_dir: Path, fixtures_dir: Path) -> dict:
    stage0 = json.loads(stage0_path.read_text()) if stage0_path.exists() else {}
    summary = {s["case"]: s for s in stage0.get("summary", [])}
    audio_dir = data_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    for old in audio_dir.glob("*.wav"):  # fewer streams must not leave stale clips
        old.unlink()

    domains = [
        text_json({k: v for k, v in summary.items() if k.startswith("text/")}),
        dna_json({k: v for k, v in summary.items() if k.startswith("dna/")}),
        audio_json(audio_dir),
        image_json(),
    ]
    for dom in domains:
        _write(data_dir / f"{dom['id']}.json", dom)
        _write(fixtures_dir / f"{dom['id']}.golden.json", golden(dom))

    files = {}
    for path in sorted(data_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            files[str(path.relative_to(data_dir))] = _sha(path)
    manifest = {
        "schema": SCHEMA,
        "torch": torch.__version__,
        "d_stops": list(train_mod.D_STOPS),
        "domains": [d["id"] for d in domains],
        "seeds": {
            "train": train_mod.TRAIN_SEED,
            "random_table": train_mod.RANDOM_SEED,
            "display": train_mod.DISPLAY_SEED,
            "step": train_mod.STEP_SEED,
            "dna_transition": dna_mod.TRANSITION_SEED,
        },
        "learning_rates": list(train_mod.LEARNING_RATES),
        "files": files,
    }
    _write(data_dir / "manifest.json", manifest)
    return manifest


def _close(a, b, path: str, errors: list, tol: float = 1e-6) -> None:
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if x.shape != y.shape:
        errors.append(f"{path}: shape {x.shape} != {y.shape}")
    elif not np.allclose(x, y, rtol=tol, atol=tol):
        errors.append(f"{path}: max |diff| = {np.abs(x - y).max():.3g}")


def verify(data_dir: Path, fixtures_dir: Path) -> list[str]:
    """Re-derive every golden from the snapshot alone, and check the hashes."""
    errors: list[str] = []
    manifest = json.loads((data_dir / "manifest.json").read_text())
    for rel, want in manifest["files"].items():
        path = data_dir / rel
        if not path.exists():
            errors.append(f"missing: {rel}")
        elif _sha(path) != want:
            errors.append(f"hash mismatch: {rel}")
    for dom_id in manifest["domains"]:
        dom = json.loads((data_dir / f"{dom_id}.json").read_text())
        want = json.loads((fixtures_dir / f"{dom_id}.golden.json").read_text())
        got = golden(dom)
        if json.dumps(got.get("bpe")) != json.dumps(want.get("bpe")):
            errors.append(f"{dom_id}: BPE goldens differ")
        for g, w in zip(got["tokenizations"], want["tokenizations"]):
            if g.get("name") != w.get("name"):
                errors.append(f"{dom_id}: tokenization order differs")
                continue
            for d_s, entry in (g.get("per_d") or {}).items():
                if entry["neighbours"] != w["per_d"][d_s]["neighbours"]:
                    errors.append(f"{dom_id}/{g['name']}/d{d_s}: neighbours differ")
                _close(list(entry["purity"].values()), list(w["per_d"][d_s]["purity"].values()), f"{dom_id}/{g['name']}/d{d_s}/purity", errors, 1e-9)
                _close(entry["map"]["xy"], w["per_d"][d_s]["map"]["xy"], f"{dom_id}/{g['name']}/d{d_s}/map", errors)
                _close(entry["map"]["variance"], w["per_d"][d_s]["map"]["variance"], f"{dom_id}/{g['name']}/d{d_s}/variance", errors)
            for d_s, entry in (g.get("step") or {}).items():
                _close(entry["loss"], w["step"][d_s]["loss"], f"{dom_id}/{g['name']}/d{d_s}/loss", errors)
                _close(entry["grad_V"], w["step"][d_s]["grad_V"], f"{dom_id}/{g['name']}/d{d_s}/grad_V", errors)
            for d_s, X in (g.get("X") or {}).items():
                _close(X, w["X"][d_s], f"{dom_id}/{g['name']}/X{d_s}", errors)
    # the streams still rebuild from their tokens
    for dom_id in ("text", "dna"):
        dom = json.loads((data_dir / f"{dom_id}.json").read_text())
        streams = [s["payload"] for s in dom["streams"]]
        for tok in dom["tokenizations"]:
            rebuilt = Tokenization(
                name=tok["name"],
                title=tok["title"],
                vocab=tuple(tok["vocab"]),
                ids=[np.asarray(s["ids"]) for s in tok["streams"]],
                starts=[np.asarray(s["starts"]) for s in tok["streams"]],
            )
            if not all(round_trip(rebuilt, streams)):
                errors.append(f"{dom_id}/{tok['name']}: a stream does not rebuild from its tokens")
    return errors
