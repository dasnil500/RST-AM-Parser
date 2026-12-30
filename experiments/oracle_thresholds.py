"""Retune arc thresholds for frozen relation checkpoints on development gold spans only."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast, T5ForConditionalGeneration

from experiments.analyze_discourse_study import grouped
from experiments.discourse_study import GRID, Linker, evaluate, extract, f1, load_feature_encoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--feature-encoder", type=Path,
                        help="Local copy of the recorded feature encoder checkpoint")
    args = parser.parse_args()
    path = args.run_directory
    data = json.loads((path / "summary.json").read_text())
    dataset = data["dataset"]
    feature_path = data.get("feature_encoder")
    if args.feature_encoder is not None:
        if feature_path is None:
            parser.error("--feature-encoder is only for runs with a recorded feature encoder")
        feature_path = args.feature_encoder
    tok = PreTrainedTokenizerFast(tokenizer_file=str(args.tokenizer), eos_token="</s>",
                                  unk_token="<unk>", pad_token="<pad>")
    torch.backends.cuda.matmul.allow_tf32 = True
    component = T5ForConditionalGeneration.from_pretrained(data["component"]).eval().cuda().bfloat16()
    feature = tokenizer = None
    if feature_path is not None:
        feature, tokenizer = load_feature_encoder(Path(feature_path), tok)
    dev, test = [
        extract(dataset, split, component, tok, args.batch_size, data["limit"], gold_only=True,
                feature_encoder=feature, feature_tokenizer=tokenizer)
        for split in ("dev", "test")
    ]
    del component, feature
    if data["documents"] != [item[-1] for item in test]:
        raise ValueError(f"{dataset}: changed test input ordering")
    docs, inverse = np.unique(data["documents"], return_inverse=True)
    sample = np.random.default_rng(42).multinomial(
        len(docs), np.full(len(docs), 1 / len(docs)), 10000
    )
    results = {}
    boot = {view: {} for view in ("tuned", "fixed", "predicted")}
    for key, run in sorted(data["runs"].items()):
        mode = key.rsplit("-", 1)[0]
        head = Linker(mode, test[0][3].size(-1), test[0][4].size(0),
                      3 if dataset == "AbstRCT" else 2).cuda()
        head.load_state_dict(torch.load(path / f"{key}.pt", map_location="cpu"))
        dev_counts = evaluate(head, dev, GRID, 0).sum(axis=0)
        index = f1(dev_counts).sum(1).argmax()
        fixed, tuned = evaluate(head, test, [run["threshold"], GRID[index]], 0).transpose(1, 0, 2)
        np.testing.assert_allclose(f1(fixed.sum(0)), run["oracle"])
        results.setdefault(mode, []).append({
            "run": key, "threshold": float(GRID[index]), "arc": 100 * f1(tuned.sum(0))[1],
            "fixed_arc": 100 * f1(fixed.sum(0))[1],
            "predicted_arc": 100 * run["strict"][1],
        })
        for view, counts in [("tuned", tuned), ("fixed", fixed),
                             ("predicted", np.asarray(run["strict_counts"]))]:
            boot[view].setdefault(mode, []).append(
                100 * f1(sample @ grouped(counts, inverse, len(docs)))[:, 1]
            )
    means = {m: float(np.mean([r["arc"] for r in runs])) for m, runs in results.items()}
    contrasts = {view: {} for view in boot}
    for view, mode_samples in boot.items():
        metric = {"tuned": "arc", "fixed": "fixed_arc", "predicted": "predicted_arc"}[view]
        for base in ("none", "edu", "shuffled"):
            if base in results:
                diff = (np.array(mode_samples["full"]) - np.array(mode_samples[base])).mean(0)
                delta = np.mean([r[metric] for r in results["full"]]) - np.mean(
                    [r[metric] for r in results[base]]
                )
                contrasts[view][base] = [delta, *np.quantile(diff, [.025, .975])]
    (path / "oracle_gold_dev.json").write_text(json.dumps(
        dict(modes=means, contrasts=contrasts, runs=results), indent=2
    ) + "\n")


if __name__ == "__main__":
    main()
