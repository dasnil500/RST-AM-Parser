"""Aggregate matched runs and compute paired test-document bootstrap intervals."""
import argparse
import json
from pathlib import Path

import numpy as np


MODES = ("none", "edu", "shuffled", "full", "condensed")
CONTRASTS = (("edu", "none"), ("full", "none"), ("full", "edu"),
             ("full", "shuffled"), ("condensed", "full"), ("condensed", "none"),
             ("full", "distance"), ("distance", "edu"), ("distance", "shuffled"))


def f1(counts):
    return 200 * counts[..., 2:] / np.maximum(1, counts[..., :1] + counts[..., 1:2])


def summarize(data, draws=10000, modes=MODES):
    groups, inverse = np.unique(data["documents"], return_inverse=True)
    runs = data["runs"]
    seeds = sorted({int(k.rsplit("-", 1)[1]) for k in runs})
    if len(seeds) < 3 or set(runs) != {f"{m}-{s}" for m in modes for s in seeds}:
        raise ValueError(f"Incomplete matched runs for {data['dataset']}")
    counts = np.zeros((len(modes), len(seeds), len(groups), 4))
    for i, mode in enumerate(modes):
        for j, seed in enumerate(seeds):
            run = runs[f"{mode}-{seed}"]
            if not any(run["dev"]):
                raise ValueError(f"{data['dataset']} {mode}-{seed} has no development link matches")
            values = np.asarray(run["strict_counts"])
            np.testing.assert_allclose(f1(values.sum(0)), 100 * np.asarray(run["strict"]))
            np.add.at(counts[i, j], inverse, values)
    if not np.all(counts[..., 0] == counts[0, 0, :, 0]):
        raise ValueError("Runs disagree on the gold link counts")
    rng = np.random.default_rng(42)
    resamples = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), draws)
    boot = f1(resamples @ counts).mean(axis=1)
    mode_results = {}
    for i, mode in enumerate(modes):
        vals = f1(counts[i].sum(axis=1))
        oracle = 100 * np.asarray([runs[f"{mode}-{s}"]["oracle"] for s in seeds])
        mode_results[mode] = {"strict_mean": vals.mean(axis=0).tolist(),
                              "strict_sd": vals.std(axis=0, ddof=1).tolist(),
                              "oracle_mean": oracle.mean(axis=0).tolist()}
    contrasts = {}
    for a, b in CONTRASTS:
        if a not in mode_results or b not in mode_results:
            continue
        delta = boot[modes.index(a), :, 1] - boot[modes.index(b), :, 1]
        contrasts[f"{a}-{b}"] = {
            "arc_delta": mode_results[a]["strict_mean"][1] - mode_results[b]["strict_mean"][1],
            "arc_95_ci": np.quantile(delta, [.025, .975]).tolist(),
        }
    return {"modes": mode_results, "contrasts": contrasts, "documents": len(groups), "seeds": seeds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = parser.parse_args()
    result = {}
    for path in args.summaries:
        data = json.loads(path.read_text())
        result[data["dataset"]] = summarize(data, modes=args.modes)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
