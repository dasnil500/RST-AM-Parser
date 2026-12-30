"""Check what the trees predict alone, and whether each path can carry a planted link signal."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.aligned_report import DRAWS, weighted_scores
from experiments.aligned_study import (CLASSES, EPOCHS, EXTRACTORS, FOLDS, SEEDS, Split, average_precision,
                                       edu_shares, fit, labeled_hits, link_target, profiles, project, score)
from experiments.corpora import by_gap, load, microtexts, pair_features

CHECK_SEEDS = (142, 143, 144)  # Not used by any reported fit.


def pair_table(docs, spans, profile=None):
    """Features, labels and document of every ordered pair; tree features unless a distance profile is given."""
    rows, labels, owner = [], [], []
    for i, (doc, found) in enumerate(zip(docs, spans)):
        bounds = sorted({tuple(s[:2]) for s in found})
        n = len(doc["raw"]["edus"])
        grid = pair_features(doc["raw"]["nodes"], n) if profile is None else by_gap(profile, n, True)
        keep = ~np.eye(len(bounds), dtype=bool)
        if keep.any():
            rows.append(project(grid, edu_shares(bounds, doc["raw"]["edus"]))[:, keep].T)
            labels.append(link_target(bounds, doc).numpy()[keep])
            owner.append(np.full(keep.sum(), i))
    return np.concatenate(rows), np.concatenate(labels), np.concatenate(owner)


def boosted(train, test):
    from sklearn.ensemble import GradientBoostingClassifier

    model = GradientBoostingClassifier(random_state=0).fit(train[0], train[1])
    chance = model.predict_proba(test[0])
    linked = chance[:, model.classes_ >= 0]
    return linked.sum(1), model.classes_[model.classes_ >= 0][linked.argmax(1)]


def trees_alone(name, args):
    gold = lambda docs: [d["components"] for d in docs]
    if name == "micro":
        docs = microtexts(args.micro)
        runs = {"gold": []}
        for seed in SEEDS:
            parts = np.array_split(np.random.default_rng([1, seed]).permutation(len(docs)), FOLDS)
            found = {}
            for part in parts:
                held = set(part.tolist())
                train = [d for i, d in enumerate(docs) if i not in held]
                signed = profiles(train)[1]
                for arm, profile in (("tree", None), ("distance", signed)):
                    test = pair_table([docs[i] for i in part], gold([docs[i] for i in part]), profile)
                    p, kind = boosted(pair_table(train, gold(train), profile), test)
                    found.setdefault(arm, []).append((p, (test[1] >= 0) & (test[1] == kind), part[test[2]]))
            runs["gold"].append({arm: [np.concatenate(v) for v in zip(*rows)] for arm, rows in found.items()})
        test_docs = docs
    else:
        data = {s: load(name, s, args.source) for s in ("train", "test")}
        test_docs, signed = data["test"], profiles(data["train"])[1]
        fitted = {arm: pair_table(data["train"], gold(data["train"]), profile)
                  for arm, profile in (("tree", None), ("distance", signed))}
        runs = {"gold": [], "predicted": []}
        for extractor in EXTRACTORS:
            saved = json.loads((args.root / f"{name}-{extractor}-spans.json").read_text())["spans"]["test"]
            for view, spans in (("gold", gold(test_docs)), ("predicted", [saved[d["id"]] for d in test_docs])):
                if view == "gold" and extractor > 1:
                    continue
                run = {}
                for arm, profile in (("tree", None), ("distance", signed)):
                    test = pair_table(test_docs, spans, profile)
                    p, kind = boosted(fitted[arm], test)
                    run[arm] = [p, (test[1] >= 0) & (test[1] == kind), test[2]]
                runs[view].append(run)
    groups, inverse = np.unique([d["group"] for d in test_docs], return_inverse=True)
    links = np.bincount(inverse, [len(d["links"]) for d in test_docs])
    n = len(groups)
    weights = np.vstack([np.ones(n, dtype=int),
                         np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), DRAWS)])
    out = {}
    for view, rows in runs.items():
        ap = {arm: np.mean([weighted_scores(p, hit, p > .5, inverse[doc], links, weights)[0]
                            for p, hit, doc in (r[arm] for r in rows)], 0) for arm in ("tree", "distance")}
        gap = ap["tree"] - ap["distance"]
        out[view] = {arm: [v[0], *np.percentile(v[1:], [2.5, 97.5])] for arm, v in (*ap.items(), ("difference", gap))}
        print(name, view, {k: np.round(v, 1).tolist() for k, v in out[view].items()}, flush=True)
    return out


def plant(split):
    """Replace one pair feature, and one graph family, with the gold links."""
    for view in (0, 1):
        split.pairs["direct"][view][:, 2] = (split.target[view] >= 0).float()
    for i, doc in enumerate(split.docs):
        split.graphs["full"][i, 1] = 0
        if doc["components"]:
            home = edu_shares([c[:2] for c in doc["components"]], doc["merged"]["edus"]).argmax(1)
            for head, tail, _ in doc["links"]:
                split.graphs["full"][i, 1, home[head], home[tail]] = 1


def planted(name, args):
    """Development AP without labels, since a planted link does not reveal its label."""
    import torch

    data = {s: load(name, s, args.source) for s in ("train", "dev")}
    means = profiles(data["train"])
    links = sum(len(d["links"]) for d in data["dev"])
    rows = {"edu": [], "full": [], "direct": [], "ceiling": []}
    for extractor in EXTRACTORS:
        saved = torch.load(args.work / f"{name}-{extractor}.pt")
        sets = {s: Split(data[s], saved["states"][s], saved["spans"][s], *means) for s in data}
        for split in sets.values():
            plant(split)
        for arm in ("edu", "full", "direct"):
            for seed in CHECK_SEEDS:
                model, _ = fit(arm, seed, sets["train"], sets["dev"], CLASSES[name], EPOCHS[name], 1)
                found = score(model, sets["dev"], 1)
                rows[arm].append(average_precision(found[1], labeled_hits(found[2], np.maximum(found[2], 0)), links))
        rows["ceiling"].append(100 * float((found[2] >= 0).sum()) / links)
    out = {k: float(np.mean(v)) for k, v in rows.items()}
    out["share_of_gap"] = {arm: (out[arm] - out["edu"]) / (out["ceiling"] - out["edu"]) for arm in ("full", "direct")}
    print(name, "planted", out, flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("trees", "planted"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--source", type=Path, default=Path("../tanl/data"))
    parser.add_argument("--micro", type=Path, help="arg-microtexts-multilayer checkout, for the trees stage")
    parser.add_argument("--work", type=Path, help="encoder states, for the planted stage")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.output.read_text()) if args.output.exists() else {}
    names = ("AAEC", "AbstRCT", "micro") if args.stage == "trees" else ("AAEC", "AbstRCT")
    report[args.stage] = {name: (trees_alone if args.stage == "trees" else planted)(name, args) for name in names}
    args.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
