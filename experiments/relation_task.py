"""Label given argument pairs as support or attack, on the pairs of Gorur et al. (COLING 2025)."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import PreTrainedTokenizerFast, T5EncoderModel

from experiments import aligned_study as study
from experiments.corpora import essays, microtexts, whole_essays

ARMS = ("none", "edu", "direct_distance", "direct")
EPOCHS = {"essays": 60, "micro": 120}
# Their essay pairs put the child first, and their microtext pairs put the parent first.
CHILD = {"essays": "arg1", "micro": "arg2"}
PARENT = {"arg1": "arg2", "arg2": "arg1"}


def norm(text):
    return "".join(c for c in text.lower() if c.isalnum())


def closeness(unit, text):
    """Rank a unit as the given text: equal, cut by up to three characters, or one of two merged premises."""
    if unit == text:
        return 0, 0
    short, long = sorted((unit, text), key=len)
    if len(short) > 20 and long.startswith(short) and len(long) - len(short) < 4:
        return 1, 0
    return (2, -len(unit)) if len(unit) > 20 and unit in text else None


def attach(docs, rows, child, allowed):
    """Replace each document's links by the given pairs, as (child, parent, attack). Return the row of each pair."""
    texts = [[norm("".join(d["words"][a:b])) for a, b, _ in d["components"]] for d in docs]
    found, lost = [{} for _ in docs], []
    for r, row in enumerate(rows):
        source, target, attack = norm(row[child]), norm(row[PARENT[child]]), 1 - row["support"]
        options = []
        for i, names in enumerate(texts):
            heads = {k: c for k, t in enumerate(names) for c in [closeness(t, source)] if c}
            tails = {k: c for k, t in enumerate(names) for c in [closeness(t, target)] if c} if heads else {}
            options += [((heads[h], tails[t], rank), (i, h, t)) for h in heads for t in tails
                        for rank in [allowed(docs[i], h, t, attack)] if rank is not None and (h, t) not in found[i]]
        if options:
            _, (i, h, t) = min(options)
            found[i][h, t] = (attack, r)
        else:
            lost.append(r)
    for doc, pairs in zip(docs, found):
        doc["gold"], doc["links"] = doc["links"], [(h, t, attack) for (h, t), (attack, _) in pairs.items()]
        doc["rows"] = {pair: r for pair, (_, r) in pairs.items()}
    return lost


def essay_pair(doc, h, t, attack):
    links = {(a, b): label for a, b, label in doc["links"]}
    kinds = [doc["components"][k][2] for k in (h, t)]
    if (h, t) in links:
        return int(links[h, t] != attack)
    return 0 if kinds == ["Claim", "MajorClaim"] else None


def essay_states(split, source, states):
    groups = {}
    for doc, state in zip(essays(split, source), states):
        groups.setdefault(doc["group"], []).append(state)
    return [tuple(torch.cat(part) for part in zip(*group)) for group in groups.values()]


def macro_f1(gold, label):
    return np.mean([200 * np.sum((gold == c) & (label == c)) / max(1, np.sum(gold == c) + np.sum(label == c))
                    for c in (0, 1)])


@torch.no_grad()
def predict(model, data, index):
    """Document, child, parent, gold label and attack probability of every given pair."""
    model.eval()
    parts = []
    for chunk in index.split(32):
        _, rel, _, target = model(data, chunk, [0])
        at = (target >= 0).nonzero(as_tuple=True)
        parts.append(torch.stack([chunk[at[0]].float(), at[1].float(), at[2].float(), target[at].float(),
                                  rel[at].softmax(-1)[:, 1]]))
    return torch.cat(parts, 1).cpu().numpy()


def fit(arm, seed, train, dev, epochs, train_index, dev_index):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    model = study.Scorer(arm, train.edu.size(-1), 2).to(study.DEVICE)
    groups = [dict(params=model.linker.parameters())]
    if arm.startswith("direct"):
        study.standardize(model, train, train_index)
        groups.append(dict(params=model.pair.parameters(), lr=study.PAIR_RATE))
    optimizer = torch.optim.AdamW(groups, lr=3e-4)
    labels = train.target[0][train_index]
    ratio = float((labels == 0).sum()) / float((labels == 1).sum())
    weight = torch.tensor([1., ratio ** .5], device=study.DEVICE)
    best = (-1,)
    for epoch in range(1, epochs + 1):
        model.train()
        for rows in torch.randperm(len(train_index), generator=order).split(16):
            _, rel, _, target = model(train, train_index[rows.to(study.DEVICE)], [0])
            given = target >= 0
            if not given.any():
                continue
            optimizer.zero_grad()
            nn.functional.cross_entropy(rel[given], target[given], weight=weight).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
        found = predict(model, dev, dev_index)
        value = macro_f1(found[3], found[4] > .5)
        if value > best[0]:
            best = (value, epoch, {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[2])
    return model, dict(arm=arm, seed=seed, dev_macro=best[0], epoch=best[1])


def by_row(docs, found, size):
    out = np.full(size, np.nan, dtype=np.float32)
    for doc, h, t, _, probability in found.T:
        out[docs[int(doc)]["rows"][int(h), int(t)]] = probability
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, required=True, help="directory with their essays.json and micro.json")
    parser.add_argument("--source", type=Path, default=Path("../tanl/data"))
    parser.add_argument("--micro", type=Path, required=True, help="arg-microtexts-multilayer checkout")
    parser.add_argument("--tokenizer", type=Path, default=Path("assets/flan-t5/tokenizer.json"))
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("results/relation_task"))
    parser.add_argument("--extractors", type=int, nargs="+", default=list(study.EXTRACTORS))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    given = {k: json.loads((args.pairs / f"{k}.json").read_text()) for k in ("essays", "micro")}
    data = {s: whole_essays(s, args.source) for s in ("train", "dev", "test")}
    everything = sum(data.values(), [])
    lost = attach(everything, given["essays"], CHILD["essays"], essay_pair)
    small = microtexts(args.micro)
    lost_micro = attach(small, given["micro"], CHILD["micro"], lambda *_: 0)
    split = np.full(len(given["essays"]), "", dtype="<U5")
    for s, docs in data.items():
        for doc in docs:
            split[list(doc["rows"].values())] = s
    print("unmatched", len(lost), len(lost_micro), {s: int((split == s).sum()) for s in data},
          "links left out", sum(len({l[:2] for l in d["gold"]} - set(d["rows"])) for d in everything), flush=True)
    owner = {k: np.full(len(given[k]), -1) for k in given}
    for k, docs in (("essays", everything), ("micro", small)):
        for i, doc in enumerate(docs):
            owner[k][list(doc["rows"].values())] = i
    tok = PreTrainedTokenizerFast(tokenizer_file=str(args.tokenizer), eos_token="</s>",
                                  unk_token="<unk>", pad_token="<pad>")
    for extractor in args.extractors:
        saved = torch.load(args.work / f"AAEC-{extractor}.pt")["states"]
        means = study.profiles(data["train"])
        sets = {s: study.Split(data[s], essay_states(s, args.source, saved[s]),
                               [d["components"] for d in data[s]], *means) for s in data}
        encoder = T5EncoderModel.from_pretrained(args.work / f"AAEC-{extractor}-encoder").eval().to(study.DEVICE)
        states = study.word_states(encoder, tok, small)
        del encoder
        spans = [d["components"] for d in small]
        moved = study.Split(small, states, spans, *means)
        whole = {s: torch.arange(len(data[s]), device=study.DEVICE) for s in data}
        results, fits = {"essays": [], "transfer": [], "micro": []}, []
        for arm in ARMS:
            for seed in study.SEEDS:
                model, picked = fit(arm, seed, sets["train"], sets["dev"], EPOCHS["essays"], whole["train"], whole["dev"])
                fits.append(dict(task="essays", **picked))
                results["essays"].append(by_row(data["test"], predict(model, sets["test"], whole["test"]), len(split)))
                everyone = torch.arange(len(small), device=study.DEVICE)
                results["transfer"].append(by_row(small, predict(model, moved, everyone), len(given["micro"])))
            print("essays", extractor, arm, flush=True)
        folded = np.full((len(ARMS), len(study.SEEDS), len(given["micro"])), np.nan, dtype=np.float32)
        for j, seed in enumerate(study.SEEDS):
            parts = np.array_split(np.random.default_rng([extractor, seed]).permutation(len(small)), study.FOLDS)
            for k, held in enumerate(parts):
                rest = np.concatenate([p for i, p in enumerate(parts) if i != k])
                dev, train = np.sort(rest[:len(rest) // 8]), np.sort(rest[len(rest) // 8:])
                local = study.Split(small, states, spans, *study.profiles([small[i] for i in train]))
                train, dev, held = (torch.as_tensor(np.sort(v)).to(study.DEVICE) for v in (train, dev, held))
                for a, arm in enumerate(ARMS):
                    model, picked = fit(arm, seed, local, local, EPOCHS["micro"], train, dev)
                    fits.append(dict(task="micro", fold=k, **picked))
                    row = by_row(small, predict(model, local, held), len(given["micro"]))
                    folded[a, j] = np.where(np.isnan(row), folded[a, j], row)
            print("micro", extractor, seed, flush=True)
        results["micro"] = list(folded.reshape(-1, folded.shape[-1]))
        np.savez_compressed(args.output / f"{extractor}.npz", split=split, essay_doc=owner["essays"],
                            micro_doc=owner["micro"],
                            meta=json.dumps(dict(arms=ARMS, seeds=study.SEEDS, fits=fits)),
                            **{k: np.stack(v) for k, v in results.items()})


if __name__ == "__main__":
    main()
