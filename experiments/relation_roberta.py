"""Fine-tune the pair-only RoBERTa of Gorur et al. on the same training pairs as our label classifier."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import RobertaForSequenceClassification, RobertaTokenizerFast

from experiments.relation_task import macro_f1

FOLDS = 5
EPOCHS = {"essays": 15, "micro": 30}


def fit(base, rows, train, dev, tests, epochs, seed):
    """Their input format, batch size and learning rate. Return attack probabilities for each test set."""
    torch.manual_seed(seed)
    tok = RobertaTokenizerFast.from_pretrained(base)
    model = RobertaForSequenceClassification.from_pretrained(base, num_labels=2).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0)
    steps = epochs * -(-len(train) // 8)
    warm = min(500, steps // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warm, (steps - s) / max(1, steps - warm)))
    gold = np.array([1 - r["support"] for r in rows])

    def logits(index):
        x = tok([f"Arg1:{rows[i]['arg1']}, Arg2: {rows[i]['arg2']}" for i in index],
                padding=True, truncation=True, return_tensors="pt").to("cuda")
        with torch.cuda.amp.autocast():
            return model(**x).logits.float()

    @torch.no_grad()
    def probability(index):
        model.eval()
        return np.concatenate([logits(index[i:i + 64]).softmax(-1)[:, 1].cpu().numpy()
                               for i in range(0, len(index), 64)])

    order, scaler, best = np.random.default_rng(seed), torch.cuda.amp.GradScaler(), (-1,)
    for epoch in range(1, epochs + 1):
        model.train()
        mixed = order.permutation(train)
        for i in range(0, len(mixed), 8):
            index = mixed[i:i + 8]
            loss = nn.functional.cross_entropy(logits(index), torch.as_tensor(gold[index]).cuda())
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
        value = macro_f1(gold[dev], probability(dev) > .5)
        if value > best[0]:
            best = (value, epoch, [probability(t) for t in tests])
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True, help="roberta-large")
    parser.add_argument("--split", type=Path, required=True, help="split and document of every pair")
    parser.add_argument("--output", type=Path, default=Path("results/relation_task"))
    args = parser.parse_args()
    given = {k: json.loads((args.pairs / f"{k}.json").read_text()) for k in ("essays", "micro")}
    where = np.load(args.split)
    part = {s: np.flatnonzero(where["split"] == s) for s in ("train", "dev", "test")}
    owner, count = where["micro_doc"], int(where["micro_doc"].max()) + 1
    out = {"essays": [], "micro": []}
    for repeat in (1, 2, 3):
        value, epoch, (test,) = fit(args.base, given["essays"], part["train"], part["dev"], [part["test"]],
                                    EPOCHS["essays"], repeat)
        row = np.full(len(given["essays"]), np.nan)
        row[part["test"]] = test
        out["essays"].append(row)
        gold = np.array([1 - given["essays"][i]["support"] for i in part["test"]])
        print("essays", repeat, "dev", round(value, 1), "epoch", epoch, "test macro", round(macro_f1(gold, test > .5), 1), flush=True)
        row = np.full(len(owner), np.nan)
        folds = np.array_split(np.random.default_rng([repeat, 42]).permutation(count), FOLDS)
        for k, held in enumerate(folds):
            rest = np.concatenate([p for i, p in enumerate(folds) if i != k])
            dev, train = rest[:len(rest) // 8], rest[len(rest) // 8:]
            train, dev, held = (np.flatnonzero(np.isin(owner, v)) for v in (train, dev, held))
            row[held] = fit(args.base, given["micro"], train, dev, [held], EPOCHS["micro"], repeat)[2][0]
        out["micro"].append(row)
        gold = np.array([1 - r["support"] for r in given["micro"]])
        print("micro", repeat, "macro", round(macro_f1(gold, row > .5), 1), flush=True)
    np.savez_compressed(args.output / "roberta.npz", **{k: np.stack(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
