"""Test the AAE-FG recall interaction at original and common dev-precision settings."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast, T5ForConditionalGeneration

from experiments.aae_stability import SEEDS, interval
from experiments.analyze_discourse_study import grouped, masks_for_links
from experiments.discourse_study import GRID, Linker, evaluate, extract, f1


def precision_indices(curves, original):
    # Rows are development totals on the ascending threshold grid.
    predicted, hits = curves[..., 1], curves[..., 3]
    precision = np.divide(hits, predicted, out=np.full(hits.shape, np.nan), where=predicted > 0)
    reference = precision[np.arange(len(original)), original]
    if not np.isfinite(reference).all():
        raise ValueError("Undefined precision at an original development threshold")
    target = np.median(reference)
    chosen = []
    for p, h in zip(precision, hits):
        valid = np.flatnonzero(np.isfinite(p))
        chosen.append(min(valid, key=lambda i: (abs(p[i] - target), -h[i], i)))
    return float(target), chosen


def paired_recall(edu, full, weights):
    # Each seed x essay row holds predictions, adjacent/nonadjacent gold and labeled hits.
    edu, full = np.asarray(edu), np.asarray(full)
    np.testing.assert_array_equal(full[..., 1:3], edu[..., 1:3])
    if not np.all(edu[..., 1:3] == edu[0, :, 1:3]):
        raise ValueError("Distance-stratified gold counts differ across seeds")
    scores = {}
    for mode, rows in (("edu", edu), ("full", full)):
        totals = weights @ rows
        if np.any(totals[..., :3] == 0):
            raise ValueError(f"Undefined precision or stratum recall for {mode} in a draw")
        recall = totals[..., 3:] / totals[..., 1:3]
        precision = totals[..., 3:].sum(-1) / totals[..., 0]
        scores[mode] = 100 * np.column_stack((precision.mean(0), recall.mean(0)))
    precision, adjacent, nonadjacent = (scores["full"] - scores["edu"]).T
    return {
        "test_precision": {mode: float(values[0, 0]) for mode, values in scores.items()},
        "precision_gap": interval(precision),
        "adjacent": interval(adjacent),
        "nonadjacent": interval(nonadjacent),
        "interaction": interval(nonadjacent - adjacent),
    }


def replay(folder, tokenizer):
    data = json.loads((folder / "summary.json").read_text())
    diagnostics = json.loads((folder / "diagnostics.json").read_text())
    if data["dataset"] != "AAEC_v2" or data.get("feature_encoder"):
        raise ValueError("Expected the native AAE-FG run")
    model = T5ForConditionalGeneration.from_pretrained(data["component"]).eval().cuda().bfloat16()
    dev = extract(data["dataset"], "dev", model, tokenizer, 32, data["limit"])
    heads, curves, original = {}, [], []
    for mode in ("edu", "full"):
        for seed in SEEDS:
            key = f"{mode}-{seed}"
            head = Linker(mode, dev[0][3].size(-1), dev[0][4].size(0), 2).cuda()
            head.load_state_dict(torch.load(folder / f"{key}.pt", map_location="cpu"))
            heads[key] = head
            curve = evaluate(head, dev, GRID, 1).sum(0)
            index = f1(curve).sum(1).argmax()
            saved = data["runs"][key]
            np.testing.assert_allclose(GRID[index], saved["threshold"])
            np.testing.assert_allclose(f1(curve[index]), saved["dev"])
            curves.append(curve)
            original.append(index)
    target, chosen = precision_indices(np.stack(curves), original)
    selections = {key: {"original": int(i), "target": int(j), "dev_counts": curve.tolist()}
                  for key, i, j, curve in zip(heads, original, chosen, curves)}

    ranges = []
    test = extract(data["dataset"], "test", model, tokenizer, 32, data["limit"], span_ranges=ranges)
    del model
    signature = json.dumps([(bounds, item[2]) for bounds, item in zip(ranges, test)])
    if ([item[-1] for item in test] != data["documents"] or
            hashlib.sha256(signature.encode()).hexdigest() != diagnostics["span_fingerprint"]):
        raise ValueError("AAE-FG test order, spans or assignments changed")
    docs, inverse = np.unique(data["documents"], return_inverse=True)
    masks = [masks_for_links(gold, x[0][1].numpy(), 2)[:3] for (gold, _), x in zip(ranges, test)]
    counts = {"original": {}, "target": {}}
    for key, head in heads.items():
        thresholds = [GRID[selections[key][setting]] for setting in counts]
        values = evaluate(head, test, thresholds, 1, masks)
        np.testing.assert_array_equal(values[:, 0, 0], data["runs"][key]["strict_counts"])
        for field in (0, 3):
            np.testing.assert_array_equal(values[:, 0, :, field], values[:, 1:, :, field].sum(1))
        for index, setting in enumerate(counts):
            rows = np.column_stack((values[:, 0, index, 1], values[:, 1:, index, 0],
                                    values[:, 1:, index, 3]))
            counts[setting][key] = grouped(rows, inverse, len(docs)).tolist()
    return {"essays": docs.tolist(), "grid": GRID.tolist(), "target_precision": 100 * target,
            "selections": selections, "counts": counts}


def summarize(evidence):
    n = len(evidence["essays"])
    draws = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), 10000)
    weights = np.vstack([np.ones(n, dtype=int), draws])
    results = {}
    for setting, counts in evidence["counts"].items():
        edu = [counts[f"edu-{s}"] for s in SEEDS]
        full = [counts[f"full-{s}"] for s in SEEDS]
        results[setting] = paired_recall(edu, full, weights)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    tok = PreTrainedTokenizerFast(tokenizer_file=str(args.tokenizer), eos_token="</s>",
                                 unk_token="<unk>", pad_token="<pad>")
    evidence = replay(args.run_directory, tok)
    summary = summarize(evidence)
    ref = json.loads((args.run_directory / "diagnostics.json").read_text())["strict"]
    for group in ("adjacent", "nonadjacent"):
        delta = ref["recall"]["full"][group] - ref["recall"]["edu"][group]
        np.testing.assert_allclose(summary["original"][group],
                                   [delta, *ref["full_minus_edu_recall_ci"][group]], atol=1e-10)
    args.output.write_text(json.dumps({"summary": summary, "evidence": evidence}) + "\n")
    print("Development target:", evidence["target_precision"])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
