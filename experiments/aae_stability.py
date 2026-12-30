"""Paired AAE changes and fresh, fully retrained graph permutations."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast, T5ForConditionalGeneration

from experiments.analyze_discourse_study import grouped
from experiments.discourse_study import GRID, Linker, evaluate, extract, f1, shuffle_graph, study


SEEDS = (42, 43, 44)
FRESH = range(4201, 4206)


def permute(items, seed):
    rng = torch.Generator().manual_seed(seed)
    result = []
    for gold, pred, mapping, edu, graph, _, doc in items:
        shuffled = shuffle_graph(graph, torch.randperm(len(edu), generator=rng))
        result.append((gold, pred, mapping, edu, graph, shuffled, doc))
    return result


def unchanged(items):
    totals = {}
    for item in items:
        row = totals.setdefault(len(item[3]), [0, 0])
        row[0] += int(torch.equal(item[4], item[5]))
        row[1] += 1
    return totals


def arc_samples(essay_counts, weights):
    # Row zero is the observed corpus. All other rows use the same essays
    # across conditions, including both terms in each change of contrast.
    counts = np.asarray(essay_counts)
    return 100 * f1(weights @ counts)[..., 1].mean(axis=0)


def interval(samples, comparisons=1):
    tail = .025 / comparisons
    return [float(samples[0]), *np.quantile(samples[1:], [tail, 1 - tail]).tolist()]


def summarize(evidence):
    n = len(evidence["essays"])
    weights = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), 10000)
    weights = np.vstack([np.ones(n, dtype=int), weights])
    scores = {key: arc_samples(values, weights) for key, values in evidence["counts"].items()}
    fixed = scores["fixed-full"] - scores["fixed-edu"]
    tuned = scores["tuned-full"] - scores["tuned-edu"]
    native = scores["full"] - scores["shuffled"]
    swapped = scores["swap-full"] - scores["swap-shuffled"]
    draws = np.stack([scores["full"] - scores[f"shuffled-{s}"] for s in FRESH])
    return {
        "gold_fixed": interval(fixed), "gold_tuned": interval(tuned),
        "calibration_change": interval(tuned - fixed),
        "native": interval(native), "swap": interval(swapped),
        "encoder_change": interval(swapped - native),
        "native_bonferroni_six": interval(native, comparisons=6),
        "fresh": {s: interval(delta) for s, delta in zip(FRESH, draws)},
        "fresh_mean": interval(draws.mean(0)),
        "fresh_sd": float(draws[:, 0].std(ddof=1)),
    }


def replay(folder, swapped, tok):
    data = json.loads((folder / "summary.json").read_text())
    swap = json.loads((swapped / "summary.json").read_text())
    oracle = json.loads((folder / "oracle_gold_dev.json").read_text())
    if (data["dataset"] != "AAEC" or data.get("feature_encoder") or not swap.get("feature_encoder")
            or any(data[k] != swap[k] for k in ("dataset", "component", "documents", "limit"))):
        raise ValueError("Expected matched native and feature-swap AAE runs")
    fingerprints = [json.loads((p / "diagnostics.json").read_text())["span_fingerprint"]
                    for p in (folder, swapped)]
    if fingerprints[0] != fingerprints[1]:
        raise ValueError("Encoder swap changed test spans or assignments")
    docs, inverse = np.unique(data["documents"], return_inverse=True)
    gold_counts = np.asarray(data["runs"]["full-42"]["strict_counts"])[:, 0]
    evidence = {"essays": docs.tolist(), "seeds": SEEDS, "counts": {},
                "selections": {}, "unchanged_by_edus": {}}

    def record(key, values):
        if len(values) != len(SEEDS):
            raise ValueError(f"Missing seed for {key}")
        by_seed = []
        for counts in map(np.asarray, values):
            np.testing.assert_array_equal(counts[:, 0], gold_counts)
            by_seed.append(grouped(counts, inverse, len(docs)).tolist())
        evidence["counts"][key] = by_seed

    for prefix, source in (("", data), ("swap-", swap)):
        for mode in ("full", "shuffled"):
            record(prefix + mode, [source["runs"][f"{mode}-{s}"]["strict_counts"] for s in SEEDS])

    component = T5ForConditionalGeneration.from_pretrained(data["component"]).eval().cuda().bfloat16()
    train, dev, test = [extract("AAEC", split, component, tok, 48, data["limit"])
                        for split in ("train", "dev", "test")]
    del component
    if [x[-1] for x in test] != data["documents"]:
        raise ValueError("AAE test order differs from the saved runs")
    for items in (train, dev, test):
        for original, replayed in zip(items, permute(items, 4200)):
            if not torch.equal(original[5], replayed[5]):
                raise ValueError("Original graph permutation not reproduced")
    evidence["unchanged_by_edus"][4200] = unchanged(test)
    for mode in ("full", "edu", "shuffled"):
        fixed, tuned = [], []
        head = Linker(mode, test[0][3].size(-1), test[0][4].size(0), 2).cuda()
        for seed in SEEDS:
            key = f"{mode}-{seed}"
            run = data["runs"][key]
            head.load_state_dict(torch.load(folder / f"{key}.pt", map_location="cpu"))
            predicted = evaluate(head, test, [run["threshold"]], 1)[:, 0]
            np.testing.assert_array_equal(predicted, run["strict_counts"])
            if mode == "shuffled":
                continue
            saved = next(r for r in oracle["runs"][mode] if r["run"] == key)
            threshold = GRID[f1(evaluate(head, dev, GRID, 0).sum(0)).sum(1).argmax()]
            np.testing.assert_allclose(threshold, saved["threshold"])
            a, b = evaluate(head, test, [run["threshold"], threshold], 0).transpose(1, 0, 2)
            np.testing.assert_allclose(f1(a.sum(0)), run["oracle"])
            np.testing.assert_allclose(100 * f1(b.sum(0))[1], saved["arc"])
            fixed.append(a)
            tuned.append(b)
        if mode != "shuffled":
            record("fixed-" + mode, fixed)
            record("tuned-" + mode, tuned)

    for draw in FRESH:
        print(f"Refitting Shuffled with permutation seed {draw}", flush=True)
        splits = [permute(items, draw) for items in (train, dev, test)]
        evidence["unchanged_by_edus"][draw] = unchanged(splits[2])
        with TemporaryDirectory() as tmp:
            args = argparse.Namespace(dataset="AAEC", component=data["component"], limit=data["limit"],
                                      epochs=data["epochs"], modes=["shuffled"], seeds=SEEDS,
                                      output=Path(tmp))
            study(args, *splits)
            runs = json.loads((args.output / "summary.json").read_text())["runs"]
        values = []
        evidence["selections"][draw] = {}
        for seed in SEEDS:
            run = runs[f"shuffled-{seed}"]
            counts = np.asarray(run["strict_counts"])
            np.testing.assert_allclose(f1(counts.sum(0)), run["strict"])
            values.append(counts)
            evidence["selections"][draw][seed] = {k: run[k] for k in ("epoch", "threshold", "dev")}
        record(f"shuffled-{draw}", values)
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing AAEC_aligned and AAEC_fg_encoder")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    tok = PreTrainedTokenizerFast(tokenizer_file=str(args.tokenizer), eos_token="</s>",
                                 unk_token="<unk>", pad_token="<pad>")
    native, swapped = args.root / "AAEC_aligned", args.root / "AAEC_fg_encoder"
    evidence = replay(native, swapped, tok)
    report = summarize(evidence)
    for folder, key, view, baseline in [(native, "gold_fixed", "fixed", "edu"),
                                        (native, "gold_tuned", "tuned", "edu"),
                                        (native, "native", "predicted", "shuffled"),
                                        (swapped, "swap", "predicted", "shuffled")]:
        ref = json.loads((folder / "oracle_gold_dev.json").read_text())
        np.testing.assert_allclose(report[key], ref["contrasts"][view][baseline])
    args.output.write_text(json.dumps({"summary": report, "evidence": evidence}) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
