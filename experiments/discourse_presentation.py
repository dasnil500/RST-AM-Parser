"""Reproduce the manuscript forest-plot data and select auditable case studies."""
import argparse
import ast
import json
from pathlib import Path

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast, T5ForConditionalGeneration

from experiments.analyze_discourse_study import grouped
from experiments.discourse_study import Linker, counts, extract, f1, predict_pairs
from models.data import bpe_token_to_piece


BASELINES = ("none", "edu", "shuffled")


def graph_diagnostics(rows):
    n_edus, n_components = [], []
    aligned = boundaries = instances = 0
    for row in rows:
        spans = ast.literal_eval(row["adu_spans"])
        n_components.append(len(spans))
        n_edus.append(len(row["EDU_index"]))
        pieces = ["".join(bpe_token_to_piece(t).split()) for t in row["para_text"].split()]
        edus = ["".join("".join(bpe_token_to_piece(t) for t in row["EDU_text_cat"][lo:hi + 1]).split())
                for lo, hi in row["EDU_index"]]
        if "".join(edus) != "".join(pieces):
            continue
        instances += 1
        gold = np.r_[0, np.cumsum([len(p) for p in pieces])]
        cuts = set(np.r_[0, np.cumsum([len(e) for e in edus])])
        for lo, hi in spans:
            aligned += int(gold[lo] in cuts) + int(gold[hi + 1] in cuts)
            boundaries += 2
    if not boundaries:
        raise ValueError("No gold component boundaries could be compared with the EDUs")
    return dict(median_edus=float(np.median(n_edus)), mean_components=float(np.mean(n_components)),
                aligned_boundaries=aligned, comparable_boundaries=boundaries,
                matched_inputs=instances, inputs=len(rows))


def cases_for(dataset, rows, items, votes):
    candidates = []
    if dataset not in ("AAEC", "AAEC_v2"):
        return candidates
    recover = dataset == "AAEC_v2"
    for (index, src, dst), predictions in votes.items():
        edu, full = predictions["edu"], predictions["full"]
        row, item = rows[index], items[index]
        spans = ast.literal_eval(row["adu_spans"])
        order = sorted(range(len(spans)), key=spans.__getitem__)
        distance = abs(order.index(src) - order.index(dst))
        gold = int(item[0][1][src, dst])
        if recover:
            if gold != 0 or distance < 2 or full.count(0) < 2 or edu != [-1] * 3:
                continue
        elif gold >= 0 or edu.count(0) < 2 or full != [-1] * 3:
            continue
        tokens = row["para_text"].split()
        phrases = ["".join(map(bpe_token_to_piece, tokens[spans[k][0]:spans[k][1] + 1])).strip()
                   for k in (src, dst)]
        if min(map(len, phrases)) < 14:
            continue
        candidates.append(dict(essay=row["essay_id"], paragraph=row["para_id"], index=index,
                               pair=[src, dst], distance=distance, labels=dict(predictions),
                               gold=gold, text=phrases))
    predictive_mode = "full" if recover else "edu"
    return sorted(candidates, key=lambda x: (-x["labels"][predictive_mode].count(0),
                                              sum(map(len, x["text"])), x["index"], x["pair"]))[:12]


def analyze(data, folder, rows, items):
    if data["documents"] != [item[-1] for item in items]:
        raise ValueError("Test order differs from the original study")
    docs, inverse = np.unique(data["documents"], return_inverse=True)
    sample = np.random.default_rng(42).multinomial(
        len(docs), np.full(len(docs), 1 / len(docs)), 10000
    )
    classes = 3 if data["dataset"] == "AbstRCT" else 2
    contrasts, votes = {}, {}
    for view, name in ((0, "oracle"), (1, "predicted")):
        means, boot = {}, {}
        for mode in (*BASELINES, "full"):
            totals = []
            for seed in (42, 43, 44):
                key = f"{mode}-{seed}"
                run = data["runs"][key]
                head = Linker(mode, items[0][3].size(-1), items[0][4].size(0), classes).cuda()
                head.load_state_dict(torch.load(folder / f"{key}.pt", map_location="cpu"))
                per_input = []
                threshold = run["threshold"]
                for idx, (item, (probs, types)) in enumerate(zip(items, predict_pairs(head, items, view))):
                    gold = item[0][1].numpy()
                    mapping = item[2] if view else list(range(len(gold)))
                    per_input.append(counts(gold, mapping, probs, types, [threshold])[0])
                    if view and classes == 2 and mode in ("full", "edu"):
                        for i, src in enumerate(mapping):
                            for j, dst in enumerate(mapping):
                                if src < 0 or dst < 0 or src == dst or mapping.count(src) != 1 or mapping.count(dst) != 1:
                                    continue
                                pair_votes = votes.setdefault((idx, src, dst), {"edu": [], "full": []})
                                pair_votes[mode].append(int(types[i, j]) if probs[i, j] > threshold else -1)
                per_input = np.asarray(per_input)
                if view:
                    np.testing.assert_array_equal(per_input, run["strict_counts"])
                else:
                    np.testing.assert_allclose(f1(per_input.sum(0)), run["oracle"])
                totals.append(grouped(per_input, inverse, len(docs)))
            totals = np.stack(totals)
            means[mode] = 100 * f1(totals.sum(1))[:, 1].mean()
            boot[mode] = 100 * f1(sample @ totals)[:, :, 1].mean(0)
        contrasts[name] = {
            mode: [means["full"] - means[mode],
                   *np.quantile(boot["full"] - boot[mode], [.025, .975]).tolist()]
            for mode in BASELINES
        }
    return dict(contrasts=contrasts, graph=graph_diagnostics(rows),
                cases=cases_for(data["dataset"], rows, items, votes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads((args.run_directory / "summary.json").read_text())
    dataset = data["dataset"]
    rows = json.loads(Path(f"data/{dataset}/cleaned_data/data.test.json").read_text())
    torch.backends.cuda.matmul.allow_tf32 = True
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(args.tokenizer), eos_token="</s>",
                                       unk_token="<unk>", pad_token="<pad>")
    model = T5ForConditionalGeneration.from_pretrained(data["component"]).eval().cuda().bfloat16()
    items = extract(dataset, "test", model, tokenizer, args.batch_size, data["limit"],
                    preserve_punctuation=data.get("preserve_punctuation", False))
    del model
    result = analyze(data, args.run_directory, rows, items)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
