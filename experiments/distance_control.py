"""Refit the native Full linker using training-set channel means by EDU distance."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast, T5ForConditionalGeneration

from experiments.discourse_study import Linker, evaluate, extract, study
from experiments.summarize_discourse_study import summarize


MAX_GAP = 10
SEEDS = (42, 43, 44)


def distance_profile(graphs):
    totals = torch.zeros(MAX_GAP + 1, 3, dtype=torch.float64)
    counts = torch.zeros(MAX_GAP + 1, dtype=torch.long)
    for graph in graphs:
        n = graph.size(-1)
        if graph.shape != (3, n, n) or not torch.equal(graph, graph.transpose(1, 2)):
            raise ValueError("Expected a symmetric three-channel EDU graph")
        i, j = torch.triu_indices(n, n)
        gap = (j - i).clamp_max(MAX_GAP)
        totals.index_add_(0, gap, graph[:, i, j].T.double())
        counts += torch.bincount(gap, minlength=MAX_GAP + 1)
    if (counts == 0).any() or not torch.isfinite(totals).all():
        raise ValueError("Every distance bin needs finite training weights")
    means = (totals / counts[:, None]).float()
    if not torch.equal(means[0], torch.tensor([1., 0., 0.])):
        raise ValueError("Expected Association-only unit self-loops")
    return means, counts


def distance_graph(profile, nodes):
    positions = torch.arange(nodes)
    gap = (positions[:, None] - positions[None, :]).abs().clamp_max(MAX_GAP)
    return profile[gap].permute(2, 0, 1).contiguous()


def with_distance(items, profile):
    return [(gold, pred, mapping, edu, distance_graph(profile, len(edu)), shuffled, doc)
            for gold, pred, mapping, edu, _, shuffled, doc in items]


def run(folder, tokenizer):
    data = json.loads((folder / "summary.json").read_text())
    diagnostics = json.loads((folder / "diagnostics.json").read_text())
    dataset = data["dataset"]
    if data.get("feature_encoder") or data.get("preserve_punctuation", False) != (dataset == "AbstRCT"):
        raise ValueError("Supply a primary native run, with punctuation preservation for AbstRCT")
    batch = {"AAEC": 48, "AAEC_v2": 32, "AbstRCT": 16}[dataset]
    model = T5ForConditionalGeneration.from_pretrained(data["component"]).eval().cuda().bfloat16()
    ranges = []
    train, dev, test = [
        extract(dataset, split, model, tokenizer, batch, data["limit"],
                preserve_punctuation=data.get("preserve_punctuation", False),
                span_ranges=ranges if split == "test" else None)
        for split in ("train", "dev", "test")
    ]
    del model
    signature = json.dumps([(bounds, x[2]) for bounds, x in zip(ranges, test)])
    if ([x[-1] for x in test] != data["documents"] or
            hashlib.sha256(signature.encode()).hexdigest() != diagnostics["span_fingerprint"]):
        raise ValueError("Test order, spans or assignments changed")
    head = Linker("full", test[0][3].size(-1), 3, 3 if dataset == "AbstRCT" else 2).cuda()
    for seed in SEEDS:
        key = f"full-{seed}"
        saved = data["runs"][key]
        head.load_state_dict(torch.load(folder / f"{key}.pt", map_location="cpu"))
        original = evaluate(head, test, [saved["threshold"]], 1)[:, 0]
        np.testing.assert_array_equal(original, saved["strict_counts"])

    return fit_distance(data, diagnostics, train, dev, test)


def train_distance(data, train, dev, test, output):
    profile, pairs = distance_profile(x[4] for x in train)
    # Only the graph input changes; use Full's exact training path.
    args = argparse.Namespace(dataset=data["dataset"], component=data["component"], limit=data["limit"],
                              epochs=data["epochs"], modes=["full"], seeds=SEEDS, output=output,
                              preserve_punctuation=data.get("preserve_punctuation", False))
    study(args, *(with_distance(items, profile) for items in (train, dev, test)))
    return json.loads((output / "summary.json").read_text()), profile, pairs


def fit_distance(data, diagnostics, train, dev, test):
    dataset = data["dataset"]
    with TemporaryDirectory() as tmp:
        fitted, profile, pairs = train_distance(data, train, dev, test, Path(tmp))
    modes = ("full", "edu", "shuffled")
    runs = {f"{m}-{s}": data["runs"][f"{m}-{s}"] for m in modes for s in SEEDS}
    distance = {}
    for seed in SEEDS:
        fit = fitted["runs"][f"full-{seed}"]
        values = np.asarray(fit["strict_counts"])
        baseline = np.asarray(runs[f"full-{seed}"]["strict_counts"])
        np.testing.assert_array_equal(values[:, 0], baseline[:, 0])
        if values[:, 2].sum() > diagnostics["coverage"]["all"][1]:
            raise ValueError("Distance control exceeded the matched-endpoint ceiling")
        distance[f"distance-{seed}"] = fit
    results = summarize(dict(data, runs={**runs, **distance}), modes=(*modes, "distance"))
    np.testing.assert_allclose(results["modes"]["full"]["strict_mean"][1],
                               diagnostics["strict"]["arc_f1"]["full"])
    return dict(dataset=dataset, span_fingerprint=diagnostics["span_fingerprint"],
                max_gap=MAX_GAP, train_pairs=pairs.tolist(), channel_means=profile.tolist(),
                runs=distance, summary=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    tok = PreTrainedTokenizerFast(tokenizer_file=str(args.tokenizer), eos_token="</s>",
                                 unk_token="<unk>", pad_token="<pad>")
    result = run(args.run_directory, tok)
    args.output.write_text(json.dumps(result) + "\n")
    print(json.dumps(result["summary"]["contrasts"], indent=2))


if __name__ == "__main__":
    main()
