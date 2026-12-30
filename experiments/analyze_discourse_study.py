"""Replay held-out predictions for span coverage and stratified link recall."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast, T5ForConditionalGeneration

from experiments.discourse_study import Linker, evaluate, extract, f1


def masks_for_links(ranges, labels, classes):
    ranks = np.empty(len(ranges), dtype=np.int64)
    for rank, i in enumerate(sorted(range(len(ranges)), key=ranges.__getitem__)):
        ranks[i] = rank
    distance = np.abs(ranks[:, None] - ranks[None, :])
    return [np.ones(labels.shape, dtype=bool), distance == 1, distance >= 2,
            *(labels == c for c in range(classes))]


def grouped(values, inverse, groups):
    out = np.zeros((groups, *values.shape[1:]), dtype=np.int64)
    np.add.at(out, inverse, values)
    return out


def diagnostic(data, runs_path, items, ranges):
    dataset = data["dataset"]
    documents, inverse = np.unique(data["documents"], return_inverse=True)
    if data["documents"] != [x[-1] for x in items] or len(ranges) != len(items):
        raise ValueError(f"{dataset}: test input order differs from the original study")
    classes = 3 if dataset == "AbstRCT" else 2
    names = ["all", "adjacent", "nonadjacent", "support"]
    names += ["partial_attack", "attack"] if classes == 3 else ["attack"]
    filters, coverage = [], []
    correct = predicted = gold = matched_components = 0
    aligned_pairs = near_boundary_pairs = 0
    for x, (gold_ranges, pred_ranges) in zip(items, ranges):
        gold_bounds, pred_bounds = set(map(tuple, gold_ranges)), set(map(tuple, pred_ranges))
        correct += len(gold_bounds & pred_bounds)
        predicted += len(pred_bounds)
        gold += len(gold_bounds)
        labels = x[0][1].numpy()
        mask = masks_for_links(gold_ranges, labels, classes)
        matched = np.isin(np.arange(len(labels)), x[2])
        unique_predictions = {}
        for bounds, index in zip(pred_ranges, x[2]):
            if index >= 0:
                unique_predictions.setdefault(tuple(bounds), index)
        matched_components += len(set(unique_predictions.values()))
        aligned_pairs += len(unique_predictions)
        near_boundary_pairs += sum(
            max(abs(p - g) for p, g in zip(bounds, gold_ranges[index])) <= 1
            for bounds, index in unique_predictions.items()
        )
        available = matched[:, None] & matched[None, :]
        filters.append(mask)
        coverage.append([[int((m & (labels >= 0)).sum()),
                          int((m & (labels >= 0) & available).sum())] for m in mask])
    coverage = np.asarray(coverage).sum(0)
    if not np.array_equal(coverage[0], coverage[1:3].sum(0)):
        raise ValueError(f"{dataset}: distance groups do not partition gold links")
    rng = np.random.default_rng(42)
    sample = rng.multinomial(len(documents), np.full(len(documents), 1 / len(documents)), 10000)
    signature = json.dumps([(bounds, item[2]) for bounds, item in zip(ranges, items)])
    result = {"span_fingerprint": hashlib.sha256(signature.encode()).hexdigest(),
              "span_counts": [correct, predicted, gold],
              "span_f1": 200 * correct / (predicted + gold),
              "aligned_span_f1": 200 * matched_components / (predicted + gold),
              "aligned_boundary_pairs": [near_boundary_pairs, aligned_pairs],
              "coverage": dict(zip(names, coverage.tolist()))}
    for view, view_name in ((0, "oracle"), (1, "strict")):
        moments, boots, overall, overall_boot = {}, {}, {}, {}
        for mode in ("edu", "shuffled", "full"):
            seeds = []
            for key, run in data["runs"].items():
                if key.rsplit("-", 1)[0] != mode:
                    continue
                head = Linker(mode, items[0][3].size(-1), items[0][4].size(0), classes).cuda()
                head.load_state_dict(torch.load(runs_path / f"{key}.pt", map_location="cpu"))
                counts = evaluate(head, items, [run["threshold"]], view, filters)[:, :, 0]
                if view:
                    np.testing.assert_array_equal(counts[:, 0], run["strict_counts"])
                else:
                    np.testing.assert_allclose(f1(counts[:, 0].sum(0)), run["oracle"])
                np.testing.assert_array_equal(counts[:, 0, 3], counts[:, 1:3, 3].sum(1))
                np.testing.assert_array_equal(counts[:, 0, 3], counts[:, 3:, 3].sum(1))
                if view and np.any(counts[:, :, 3].sum(0) > coverage[:, 1]):
                    raise ValueError(f"{dataset}: scored a link beyond the endpoint ceiling")
                seeds.append(grouped(counts, inverse, len(documents)))
            if len(seeds) != 3:
                raise ValueError(f"{dataset}: expected three seeds for {mode}")
            totals = np.stack(seeds)
            samples = np.einsum("nd,sdgc->sngc", sample, totals, optimize=True)
            total = totals.sum(1)
            moments[mode] = (100 * total[..., 3] / np.maximum(1, total[..., 0])).mean(0)
            boots[mode] = (100 * samples[..., 3] / np.maximum(1, samples[..., 0])).mean(0)
            overall[mode] = 100 * f1(total[:, 0])[:, 1].mean()
            overall_boot[mode] = 100 * f1(samples[:, :, 0])[..., 1].mean(0)
        result[view_name] = {
            "recall": {m: dict(zip(names, val.tolist())) for m, val in moments.items()},
            "full_minus_edu_recall_ci": dict(zip(
                names, np.quantile(boots["full"] - boots["edu"], [.025, .975], axis=0).T.tolist()
            )),
            "arc_f1": overall,
            "full_minus_edu_arc_ci": np.quantile(
                overall_boot["full"] - overall_boot["edu"], [.025, .975]
            ).tolist(),
            "full_minus_shuffled_arc_ci": np.quantile(
                overall_boot["full"] - overall_boot["shuffled"], [.025, .975]
            ).tolist(),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    args = parser.parse_args()
    data = json.loads((args.run_directory / "summary.json").read_text())
    torch.backends.cuda.matmul.allow_tf32 = True
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(args.tokenizer), eos_token="</s>",
                                       unk_token="<unk>", pad_token="<pad>")
    model = T5ForConditionalGeneration.from_pretrained(data["component"]).eval().cuda().bfloat16()
    ranges = []
    test = extract(data["dataset"], "test", model, tokenizer, args.batch_size, data["limit"],
                   span_ranges=ranges, preserve_punctuation=data.get("preserve_punctuation", False))
    del model
    result = diagnostic(data, args.run_directory, test, ranges)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
