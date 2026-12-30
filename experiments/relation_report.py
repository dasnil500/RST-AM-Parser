"""Compare our support/attack labels with the released answers of Gorur et al. on the same pairs."""
import argparse
import json
from pathlib import Path

import numpy as np

DRAWS = 5000


def counts(gold, label, doc, size):
    """Per-document support hits/gold/found, attack hits/gold/found, correct and total."""
    parts = []
    for c in (0, 1):
        parts += [(gold == c) & (label == c), gold == c, label == c]
    parts += [gold == label, np.ones_like(gold)]
    return np.stack([np.bincount(doc, np.asarray(p, float), size) for p in parts], -1)


def scores(table):
    """Support F1, attack F1, their mean and micro F1."""
    support = 200 * table[..., 0] / np.maximum(1, table[..., 1] + table[..., 2])
    attack = 200 * table[..., 3] / np.maximum(1, table[..., 4] + table[..., 5])
    return np.stack([support, attack, (support + attack) / 2, 100 * table[..., 6] / table[..., 7]], -1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("results/relation_task"))
    args = parser.parse_args()
    files = [np.load(p) for p in sorted(args.results.glob("[0-9].npz"))]
    meta = json.loads(str(files[0]["meta"]))
    arms, seeds = meta["arms"], len(meta["seeds"])
    theirs = json.loads((args.pairs / "theirs.json").read_text())
    # The test pairs of CIARAM (LREC 2026) that are also in this file.
    shared = json.loads((args.pairs / "lrec_rows.json").read_text())
    trained = args.results / "roberta.npz"
    trained = np.load(trained) if trained.exists() else {}
    report = {}
    for task, key in (("essays", "essays"), ("micro", "micro"), ("transfer", "micro")):
        rows = json.loads((args.pairs / f"{key}.json").read_text())
        gold = np.array([1 - r["support"] for r in rows])
        doc = files[0]["essay_doc" if key == "essays" else "micro_doc"]
        views = {"all": files[0]["split"] == "test", "CIARAM test list": np.isin(np.arange(len(rows)), shared)
                 } if key == "essays" else {
            "all": np.ones(len(rows), bool), "no undercuts": np.array([r["sub_type"] != "und" for r in rows])}
        for view, keep in views.items():
            names, place = np.unique(doc[keep], return_inverse=True)
            size, g = len(names), gold[keep]
            ours = np.stack([[counts(g, (p[keep] > .5).astype(int), place, size) for p in f[task]] for f in files])
            ours = ours.reshape(len(files), len(arms), seeds, size, 8)
            tables = {n.split("|")[1]: counts(g, 1 - np.array(v)[keep], place, size)
                      for n, v in theirs.items() if n.startswith(key + "|")}
            tables["always support"] = counts(g, np.zeros_like(g), place, size)
            rng = np.random.default_rng(0)
            weight = rng.multinomial(size, np.full(size, 1 / size), DRAWS).astype(float)
            picks = rng.integers(seeds, size=(DRAWS, seeds))
            draws = np.zeros((len(arms), DRAWS, 4))
            for a in range(len(arms)):
                table = np.einsum("bd,esdk->besk", weight, ours[:, a])
                draws[a] = scores(table[np.arange(DRAWS)[:, None], :, picks]).mean((1, 2))
            other = {n: scores(weight @ t) for n, t in tables.items()}
            point = {n: scores(ours[:, a].sum(2)).mean((0, 1)) for a, n in enumerate(arms)}
            fixed = {n: scores(t.sum(0)) for n, t in tables.items()}
            if task in trained:
                name = "RoBERTa-large, same training pairs"
                runs = np.stack([counts(g, (p[keep] > .5).astype(int), place, size) for p in trained[task]])
                fixed[name] = scores(runs.sum(1)).mean(0)
                chosen = rng.integers(len(runs), size=(DRAWS, len(runs)))
                other[name] = scores(np.einsum("bd,rdk->brk", weight, runs)[np.arange(DRAWS)[:, None], chosen]).mean(1)
            print(f"\n{task}, {view}: {len(g)} pairs, {int(g.sum())} attack, {size} texts (support, attack, macro, micro)")
            for n, v in {**point, **fixed}.items():
                print(f"  {n:34s}", np.round(v, 1))
            out = {"pairs": len(g), "attack": int(g.sum()), "scores": {n: v.tolist() for n, v in {**point, **fixed}.items()},
                   "differences": {}}

            def compare(name, value, sample):
                low, high = np.percentile(sample, [2.5, 97.5], 0)
                out["differences"][name] = [value.tolist(), low.tolist(), high.tolist()]
                print(f"  {name:44s}", "  ".join(f"{v:+.1f} [{a:.1f}, {b:.1f}]" for v, a, b in zip(value, low, high)))

            for a, b in (("direct", "direct_distance"), ("direct", "edu")):
                compare(f"{a} - {b}", point[a] - point[b], draws[arms.index(a)] - draws[arms.index(b)])
            for n in fixed:
                if n.endswith("2A2S") or n.startswith("RoBERTa") and (view == "all" or "same" in n):
                    compare(f"direct - {n}", point["direct"] - fixed[n], draws[arms.index("direct")] - other[n])
            report[f"{task}, {view}"] = out
    (args.results / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
