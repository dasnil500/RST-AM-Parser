"""Retrain extractors with out-of-fold spans and fit matched linkers on exactly aligned word spans."""
import argparse
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import PreTrainedTokenizerFast, T5EncoderModel, T5ForConditionalGeneration

from experiments.corpora import (TYPES, by_gap, gap_means, load, microtexts, pair_features,
                                 symmetric_graph, uniform_graph)
from experiments.discourse_study import GRID, Linker

ARMS = ("none", "edu", "uniform", "distance", "placement", "relabel", "full", "direct", "direct_distance")
EXTRACTORS = (1, 2, 3)
SEEDS = tuple(range(42, 52))
FOLDS = 5
EXTRACTOR_EPOCHS = 10
EXTRACTOR_BATCH = {"AAEC": 16, "AAEC_essay": 8, "AbstRCT": 8}
CLASSES = {"AAEC": 2, "AAEC_essay": 2, "AbstRCT": 3, "micro": 2}
# Long enough for the slowest arm (None) to level off on development data.
EPOCHS = {"AAEC": 48, "AAEC_essay": 96, "AbstRCT": 96, "micro": 160}
PAIR_RATE = 3e-3
DEVICE = "cuda"
DIRECTED = True  # If False, a link and its reverse are the same.


def annotate(words, components):
    before, after = {}, {}
    for start, end, kind in components:
        before.setdefault(start, []).append("[")
        after.setdefault(end - 1, []).append(f"| {kind} ]")
    return " ".join(" ".join(before.get(i, []) + [w] + after.get(i, [])) for i, w in enumerate(words))


def align(source, output):
    """Map output positions to source positions by minimum word edit distance."""
    head = 0
    while head < min(len(source), len(output)) and source[head] == output[head]:
        head += 1
    tail = 0
    while tail < min(len(source), len(output)) - head and source[-1 - tail] == output[-1 - tail]:
        tail += 1
    match = {j: j for j in range(head)}
    match.update({len(output) - 1 - k: len(source) - 1 - k for k in range(tail)})
    a, b = source[head:len(source) - tail], output[head:len(output) - tail]
    cost = np.zeros((len(a) + 1, len(b) + 1), dtype=int)
    cost[:, 0], cost[0] = range(len(a) + 1), range(len(b) + 1)
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            cost[i, j] = min(cost[i - 1, j - 1] + (a[i - 1] != b[j - 1]), cost[i - 1, j] + 1, cost[i, j - 1] + 1)
    i, j = len(a), len(b)
    while i and j:
        if cost[i, j] == cost[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            i, j = i - 1, j - 1
            match[head + j] = head + i
        elif cost[i, j] == cost[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return match


def read_components(words, text, kinds):
    """Recover typed word spans from generated text with [ span | Type ] markup."""
    for mark in "[]|":
        text = text.replace(mark, f" {mark} ")
    output, stack, found = [], [], []
    for token in text.split():
        if token == "[":
            stack.append([len(output), None])
        elif token == "]" and stack:
            start, kind = stack.pop()
            if kind is not None and " ".join(kind) in kinds:
                found.append((start, len(output), " ".join(kind)))
        elif stack and token == "|" and stack[-1][1] is None:
            stack[-1][1] = []
        elif stack and stack[-1][1] is not None:
            stack[-1][1].append(token)
        else:
            output.append(token)
    match = align(words, output)
    spans = set()
    for start, end, kind in found:
        at = [match[j] for j in range(start, end) if j in match]
        if at:
            spans.add((at[0], at[-1] + 1, kind))
    return sorted(spans)


def train_extractor(base, tok, docs, name, seed):
    torch.manual_seed(seed)
    model = T5ForConditionalGeneration.from_pretrained(base).to(DEVICE).train()
    size = EXTRACTOR_BATCH[name]
    steps = EXTRACTOR_EPOCHS * -(-len(docs) // size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 - step / steps)
    order = torch.Generator().manual_seed(seed)
    for _ in range(EXTRACTOR_EPOCHS):
        for index in torch.randperm(len(docs), generator=order).split(size):
            batch = [docs[int(i)] for i in index]
            x = tok([" ".join(d["words"]) for d in batch], padding=True, return_tensors="pt")
            y = tok([annotate(d["words"], d["components"]) for d in batch], padding=True, return_tensors="pt")
            labels = y.input_ids.masked_fill(y.attention_mask == 0, -100)
            optimizer.zero_grad()
            # Long abstracts do not fit at once. Token weights keep the full-batch loss.
            part = size if x.input_ids.size(1) * y.input_ids.size(1) * len(batch) < 3e6 else 2
            for rows in torch.arange(len(batch)).split(part):
                loss = model(input_ids=x.input_ids[rows].to(DEVICE), attention_mask=x.attention_mask[rows].to(DEVICE),
                             labels=labels[rows].to(DEVICE)).loss
                (loss * float((labels[rows] >= 0).sum()) / float((labels >= 0).sum())).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
    return model.eval()


@torch.no_grad()
def generate(model, tok, docs, name):
    model = model.bfloat16()
    order = sorted(range(len(docs)), key=lambda i: len(docs[i]["words"]))
    spans = [None] * len(docs)
    size = {"AAEC": 48, "AAEC_essay": 16, "AbstRCT": 16}[name]
    for start in range(0, len(order), size):
        index = order[start:start + size]
        x = tok([" ".join(docs[i]["words"]) for i in index], padding=True, return_tensors="pt")
        out = model.generate(input_ids=x.input_ids.to(DEVICE), attention_mask=x.attention_mask.to(DEVICE),
                             num_beams=4, max_length=int(1.3 * x.input_ids.size(1)) + 40)
        for i, text in zip(index, tok.batch_decode(out, skip_special_tokens=True,
                                                   clean_up_tokenization_spaces=False)):
            spans[i] = read_components(docs[i]["words"], text, TYPES[name])
    return spans


@torch.no_grad()
def word_states(encoder, tok, docs):
    """Encoder states summed per word, with subword counts, for exact range means."""
    result = []
    for start in range(0, len(docs), 16):
        batch = docs[start:start + 16]
        x = tok([" ".join(d["words"]) for d in batch], padding=True, return_offsets_mapping=True, return_tensors="pt")
        hidden = encoder(input_ids=x.input_ids.to(DEVICE), attention_mask=x.attention_mask.to(DEVICE)).last_hidden_state
        for doc, states, offsets in zip(batch, hidden.float(), x.offset_mapping.tolist()):
            owner, at = {}, 0
            for i, w in enumerate(doc["words"]):
                owner.update(dict.fromkeys(range(at, at + len(w)), i))
                at += len(w) + 1
            pairs = [(k, w) for k, (a, b) in enumerate(offsets) for w in {owner[c] for c in range(a, b) if c in owner}]
            rows, cols = torch.tensor(pairs).T.to(DEVICE)
            total = torch.zeros(len(doc["words"]), states.size(1), device=DEVICE).index_add_(0, cols, states[rows])
            count = torch.bincount(cols, minlength=len(doc["words"]))
            # The tokenizer drops byte-order marks, which open six AbstRCT test abstracts.
            if any(w != "\ufeff" for w, n in zip(doc["words"], count.tolist()) if not n):
                raise ValueError(f"Word without subwords in {doc['id']}")
            result.append((total.cpu(), count.cpu()))
    return result


def pooled(states, ranges):
    total, count = states
    if not ranges:
        return torch.zeros(0, total.size(1))
    return torch.stack([total[a:b].sum(0) / count[a:b].sum().clamp_min(1) for a, b in ranges])


def span_f1(docs, spans, typed):
    cut = 3 if typed else 2
    gold = [{c[:cut] for c in d["components"]} for d in docs]
    found = [{s[:cut] for s in p} for p in spans]
    hits = sum(len(g & p) for g, p in zip(gold, found))
    return 200 * hits / (sum(map(len, gold)) + sum(map(len, found)))


def extract_corpus(name, args, tok):
    data = {s: load(name, s, args.source) for s in ("train", "dev", "test")}
    train = data["train"]
    groups = sorted({d["group"] for d in train})
    for seed in EXTRACTORS:
        path = args.work / f"{name}-{seed}.pt"
        if path.exists():
            continue
        began = time.time()
        shuffled = np.random.default_rng(seed).permutation(groups)
        fold = {g: i % FOLDS for i, g in enumerate(shuffled)}
        spans = {"train": [None] * len(train)}
        for k in range(FOLDS):
            held = [i for i, d in enumerate(train) if fold[d["group"]] == k]
            model = train_extractor(args.base, tok, [d for d in train if fold[d["group"]] != k], name, seed)
            for i, found in zip(held, generate(model, tok, [train[i] for i in held], name)):
                spans["train"][i] = found
            del model
        model = train_extractor(args.base, tok, train, name, seed)
        if name == "AAEC":
            model.save_pretrained(args.work / f"AAEC-{seed}-encoder")
        states = {s: word_states(model.encoder, tok, data[s]) for s in data}
        for s in ("dev", "test"):
            spans[s] = generate(model, tok, data[s], name)
        del model
        torch.cuda.empty_cache()
        scores = {s: [span_f1(data[s], spans[s], typed) for typed in (False, True)] for s in data}
        torch.save(dict(spans=spans, states=states), path)
        (args.output / f"{name}-{seed}-spans.json").write_text(json.dumps(dict(
            folds=fold, span_f1=scores, spans={s: {d["id"]: p for d, p in zip(data[s], spans[s])} for s in data})))
        print(name, "extractor", seed, scores, f"{time.time() - began:.0f}s", flush=True)


def link_target(bounds, doc):
    """Gold label for each ordered pair of exactly matched spans, or -1."""
    place = {c[:2]: i for i, c in enumerate(doc["components"])}
    where = [place.get(tuple(b), -1) for b in bounds]
    gold = {(h, t): label for h, t, label in doc["links"]}
    if not DIRECTED:
        gold.update({(t, h): label for h, t, label in doc["links"]})
    return torch.tensor([[gold.get((i, j), -1) for j in where] for i in where],
                        dtype=torch.long).reshape(len(where), len(where))


def edu_shares(bounds, edus):
    """Fraction of each span's words that fall in each EDU."""
    shares = np.array([[max(0, min(b, d) - max(a, c)) for c, d in edus] for a, b in bounds],
                      dtype=np.float32).reshape(len(bounds), len(edus))
    return shares / np.maximum(1, shares.sum(1, keepdims=True))


def project(grid, shares):
    pairs = np.einsum("iu,fuv,jv->fij", shares, grid, shares, optimize=True)
    return np.concatenate([pairs, (shares @ shares.T)[None]])


def stack(arrays):
    shape = np.max([a.shape for a in arrays], 0)
    out = torch.zeros(len(arrays), *shape)
    for row, a in zip(out, arrays):
        row[tuple(slice(k) for k in a.shape)] = torch.as_tensor(a)
    return out.to(DEVICE)


class Split:
    """Padded GPU tensors for gold (0) and predicted (1) spans of one split."""

    def __init__(self, docs, states, predicted, profile, signed_profile):
        self.docs = docs
        bounds = [[[c[:2] for c in d["components"]] for d in docs],
                  [sorted({tuple(s[:2]) for s in p}) for p in predicted]]
        self.sizes = torch.tensor([[len(b) for b in view] for view in bounds]).to(DEVICE)
        most = int(self.sizes.max())
        self.spans, self.target, self.pairs = [], [], {"direct": [], "direct_distance": []}
        for view in bounds:
            self.spans.append(nn.functional.pad(stack([pooled(s, b) for s, b in zip(states, view)]), (0, 0, 0, most))[:, :most])
            target = torch.full((len(docs), most, most), -1)
            for row, b, d in zip(target, view, docs):
                row[:len(b), :len(b)] = link_target(b, d)
            self.target.append(target.to(DEVICE))
            for name in self.pairs:
                rows = []
                for b, d in zip(view, docs):
                    n = len(d["raw"]["edus"])
                    grid = pair_features(d["raw"]["nodes"], n) if name == "direct" else by_gap(signed_profile, n, True)
                    rows.append(project(grid, edu_shares(b, d["raw"]["edus"])))
                self.pairs[name].append(nn.functional.pad(stack(rows), (0, most, 0, most))[..., :most, :most])
        self.edu = stack([pooled(s, d["merged"]["edus"]) for s, d in zip(states, docs)])
        self.nodes = torch.tensor([len(d["merged"]["edus"]) for d in docs]).to(DEVICE)
        self.graphs = {
            "full": stack([symmetric_graph(d["merged"]["nodes"], len(d["merged"]["edus"])) for d in docs]),
            "uniform": stack([uniform_graph(len(d["merged"]["edus"])) for d in docs]),
            "distance": stack([by_gap(profile, len(d["merged"]["edus"]), False) for d in docs]),
        }

    def shuffled(self, arm, rng):
        graphs = []
        for d in self.docs:
            n, nodes = len(d["merged"]["edus"]), d["merged"]["nodes"]
            if arm == "relabel":
                graphs.append(symmetric_graph(nodes, n, rng.permutation(len(nodes))))
            else:
                order = rng.permutation(n)
                graphs.append(symmetric_graph(nodes, n)[:, order][:, :, order])
        self.graphs[arm] = stack(graphs)


class Scorer(nn.Module):
    def __init__(self, arm, hidden, classes):
        super().__init__()
        self.arm = arm
        mode = arm if arm in ("none", "edu") else "edu" if arm.startswith("direct") else "full"
        self.linker = Linker(mode, hidden, 3, classes)
        if arm.startswith("direct"):
            self.register_buffer("center", torch.zeros(23))
            self.register_buffer("scale", torch.ones(23))
            self.pair = nn.Sequential(nn.Linear(23, 64), nn.GELU(), nn.Dropout(.15), nn.Linear(64, 1 + classes))

    def forward(self, data, index, views):
        size = data.sizes[views][:, index].reshape(-1)
        most, nodes = max(1, int(size.max())), int(data.nodes[index].max())
        spans = torch.cat([data.spans[v][index, :most] for v in views])
        again = index.repeat(len(views))
        mask = torch.arange(nodes, device=DEVICE)[None] < data.nodes[again][:, None]
        graph = data.graphs.get(self.arm)
        arc, rel = self.linker(spans, data.edu[again, :nodes],
                               None if graph is None else graph[again, :, :nodes, :nodes], mask)
        if self.arm.startswith("direct"):
            pairs = torch.cat([data.pairs[self.arm][v][index, :, :most, :most] for v in views])
            extra = self.pair((pairs.permute(0, 2, 3, 1) - self.center) / self.scale)
            arc, rel = arc + extra[..., 0], rel + extra[..., 1:]
        valid = torch.arange(most, device=DEVICE)[None] < size[:, None]
        valid = valid[:, :, None] & valid[:, None] & ~torch.eye(most, dtype=torch.bool, device=DEVICE)
        target = torch.cat([data.target[v][index, :most, :most] for v in views])
        if not DIRECTED:
            arc, rel = (arc + arc.transpose(1, 2)) / 2, (rel + rel.transpose(1, 2)) / 2
            valid = valid.triu(1)
        return arc, rel, valid, target


def standardize(model, data, index):
    """Scale pair features on training pairs. The floor keeps very rare relations from dominating."""
    grid = data.pairs[model.arm][0][index].permute(0, 2, 3, 1)
    inside = torch.arange(grid.size(1), device=DEVICE)[None] < data.sizes[0][index][:, None]
    values = grid[inside[:, :, None] & inside[:, None] & ~torch.eye(grid.size(1), dtype=torch.bool, device=DEVICE)]
    model.center.copy_(values.mean(0))
    model.scale.copy_(values.std(0).clamp_min(.05))


@torch.no_grad()
def score(model, data, view, index=None):
    """Document, arc probability, gold label (or -1) and predicted label of every candidate pair."""
    model.eval()
    index = torch.arange(len(data.docs), device=DEVICE) if index is None else index
    parts = []
    for chunk in index.split(64):
        arc, rel, valid, target = model(data, chunk, [view])
        doc = chunk[:, None, None].expand_as(valid)[valid]
        parts.append(torch.stack([doc.float(), arc.sigmoid()[valid], target[valid].float(),
                                  rel[valid].argmax(-1).float()]))
    return torch.cat(parts, 1).cpu().numpy()


def labeled_hits(gold, label):
    return (gold >= 0) & (gold == label)


def average_precision(probability, hit, total):
    hit = hit[np.argsort(-probability, kind="stable")]
    return 100 * float((np.cumsum(hit) / np.arange(1, len(hit) + 1) * hit).sum()) / total


def best_threshold(probability, hit, total):
    keep = probability[:, None] > GRID
    f = 2 * (hit[:, None] * keep).sum(0) / (keep.sum(0) + total)
    return float(GRID[f.argmax()])


def fit(arm, seed, train, dev, classes, epochs, view, train_index=None, dev_index=None):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    everything = torch.arange(len(train.docs), device=DEVICE) if train_index is None else train_index
    model = Scorer(arm, train.edu.size(-1), classes).to(DEVICE)
    groups = [dict(params=model.linker.parameters())]
    if arm.startswith("direct"):
        standardize(model, train, everything)
        groups.append(dict(params=model.pair.parameters(), lr=PAIR_RATE))
    optimizer = torch.optim.AdamW(groups, lr=3e-4)
    weights = torch.tensor([1., 3., 6.] if classes == 3 else [1., 6.], device=DEVICE)
    chosen = dev.docs if dev_index is None else [dev.docs[i] for i in dev_index.tolist()]
    total = sum(len(d["links"]) for d in chosen)
    views = [0, 1] if view else [0]
    best = (-1,)
    for epoch in range(1, epochs + 1):
        model.train()
        for rows in torch.randperm(len(everything), generator=order).split(32):
            index = everything[rows.to(DEVICE)]
            arc, rel, valid, target = model(train, index, views)
            loss = 0
            for part in range(len(views)):
                at = slice(part * len(index), (part + 1) * len(index))
                if valid[at].any():
                    linked = target[at] >= 0
                    loss = loss + model.linker.head.compute_loss(
                        arc[at], rel[at], linked, target[at], valid[at], linked & valid[at],
                        rel_class_weights=weights)["biaffine_loss"] / len(views)
            if not torch.is_tensor(loss):
                continue
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
        found = score(model, dev, view, dev_index)
        hit = labeled_hits(found[2], found[3])
        value = average_precision(found[1], hit, total)
        if value > best[0]:
            best = (value, epoch, best_threshold(found[1], hit, total),
                    {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[3])
    return model, dict(dev_ap=best[0], epoch=best[1], threshold=best[2])


def profiles(docs):
    means, _ = gap_means((symmetric_graph(d["merged"]["nodes"], len(d["merged"]["edus"])) for d in docs), False)
    signed, _ = gap_means((pair_features(d["raw"]["nodes"], len(d["raw"]["edus"])) for d in docs), True)
    return means, signed


def save(path, meta, shared, results):
    np.savez_compressed(path, meta=json.dumps(meta), **shared,
                        **{k: np.stack(v) for k, v in results.items()})


def run_jobs(function, jobs, workers):
    """Run jobs in order, optionally in forked CPU workers that share the prepared tensors."""
    if DEVICE == "cuda" or workers < 2:
        yield from map(function, jobs)
        return
    # Unlike multiprocessing.Pool, this raises when a worker dies instead of restarting it silently.
    with ProcessPoolExecutor(workers, multiprocessing.get_context("fork")) as pool:
        yield from pool.map(function, jobs)


SHARED = {}


def corpus_job(job):
    arm, seed = job
    sets, name = SHARED["sets"], SHARED["name"]
    if arm in ("placement", "relabel"):
        rng = np.random.default_rng([SHARED["extractor"], seed])
        for split in sets.values():
            split.shuffled(arm, rng)
    model, picked = fit(arm, seed, sets["train"], sets["dev"], CLASSES[name], EPOCHS[name], 1)
    return picked, [score(model, sets["test"], view) for view in (0, 1)]


def fit_corpus(name, args):
    data = {s: load(name, s, args.source) for s in ("train", "dev", "test")}
    means = profiles(data["train"])
    jobs = [(arm, seed) for arm in args.arms for seed in SEEDS]
    for extractor in EXTRACTORS:
        path = args.output / f"{name}-{extractor}.npz"
        if path.exists():
            continue
        began = time.time()
        saved = torch.load(args.work / f"{name}-{extractor}.pt")
        SHARED.update(name=name, extractor=extractor,
                      sets={s: Split(data[s], saved["states"][s], saved["spans"][s], *means) for s in data})
        shared, results, meta = {}, {}, dict(arms=args.arms, seeds=SEEDS, fits=[])
        for (arm, seed), (picked, views) in zip(jobs, run_jobs(corpus_job, jobs, args.workers)):
            meta["fits"].append(dict(arm=arm, seed=seed, **picked))
            for label, (doc, probability, gold, kind) in zip(("gold", "predicted"), views):
                shared.setdefault(f"{label}_doc", doc.astype(np.int16))
                shared.setdefault(f"{label}_link", gold.astype(np.int8))
                np.testing.assert_array_equal(shared[f"{label}_doc"], doc.astype(np.int16))
                results.setdefault(f"{label}_probability", []).append(probability.astype(np.float32))
                results.setdefault(f"{label}_kind", []).append(kind.astype(np.int8))
            if seed == SEEDS[-1]:
                print(name, extractor, arm, f"{time.time() - began:.0f}s", flush=True)
        meta["documents"] = [d["group"] for d in data["test"]]
        meta["links"] = [len(d["links"]) for d in data["test"]]
        meta["subsets"] = [d.get("subset", "test") for d in data["test"]]
        save(path, meta, shared, results)


def micro_job(job):
    seed, k = job
    docs, extractor = SHARED["docs"], SHARED["extractor"]
    parts = np.array_split(np.random.default_rng([extractor, seed]).permutation(len(docs)), FOLDS)
    rest = np.concatenate([p for i, p in enumerate(parts) if i != k])
    dev, train = np.sort(rest[:len(rest) // 8]), np.sort(rest[len(rest) // 8:])
    split = Split(docs, SHARED["states"], [d["components"] for d in docs], *profiles([docs[i] for i in train]))
    rng = np.random.default_rng([extractor, seed, k])
    split.shuffled("placement", rng)
    split.shuffled("relabel", rng)
    train, dev, test = (torch.as_tensor(np.sort(v)).to(DEVICE) for v in (train, dev, parts[k]))
    out = []
    for arm in ARMS:
        model, picked = fit(arm, seed, split, split, 2, EPOCHS["micro"], 0, train, dev)
        out.append((picked, score(model, split, 0, test)))
    return out


def fit_micro(args, tok):
    """Cross-validate with gold components and gold RST, using the AAE encoders retrained above."""
    docs = microtexts(args.micro)
    jobs = [(seed, k) for seed in SEEDS for k in range(FOLDS)]
    for extractor in EXTRACTORS:
        path = args.output / f"micro-{extractor}.npz"
        if path.exists():
            continue
        began = time.time()
        encoder = T5EncoderModel.from_pretrained(args.work / f"AAEC-{extractor}-encoder").eval().to(DEVICE)
        SHARED.update(docs=docs, extractor=extractor, states=word_states(encoder, tok, docs))
        del encoder
        shared, results, meta, folds = {}, {}, dict(arms=ARMS, seeds=SEEDS, fits=[]), {}
        for (seed, k), fitted in zip(jobs, run_jobs(micro_job, jobs, args.workers)):
            for arm, (picked, found) in zip(ARMS, fitted):
                meta["fits"].append(dict(arm=arm, seed=seed, fold=k, **picked))
                folds.setdefault((arm, seed), []).append((found, picked["threshold"]))
            if k == FOLDS - 1:
                print("micro", extractor, seed, f"{time.time() - began:.0f}s", flush=True)
        for arm in ARMS:
            for seed in SEEDS:
                merged = np.concatenate([np.vstack([s, np.full(s.shape[1], t)]) for s, t in folds[arm, seed]], 1)
                merged = merged[:, np.argsort(merged[0], kind="stable")]
                doc, probability, gold, kind, threshold = merged
                shared.setdefault("gold_doc", doc.astype(np.int16))
                shared.setdefault("gold_link", gold.astype(np.int8))
                np.testing.assert_array_equal(shared["gold_doc"], doc.astype(np.int16))
                results.setdefault("gold_probability", []).append(probability.astype(np.float32))
                results.setdefault("gold_kind", []).append(kind.astype(np.int8))
                results.setdefault("gold_kept", []).append(probability > threshold)
        meta["documents"] = [d["group"] for d in docs]
        meta["links"] = [len(d["links"]) for d in docs]
        meta["subsets"] = ["test"] * len(docs)
        save(path, meta, shared, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("extract", "fit", "micro"))
    parser.add_argument("--corpora", nargs="+", default=["AAEC", "AbstRCT"], choices=list(TYPES))
    parser.add_argument("--source", type=Path, default=Path("../tanl/data"), help="word-level corpus files")
    parser.add_argument("--micro", type=Path, help="arg-microtexts-multilayer checkout")
    parser.add_argument("--base", type=Path, help="google/flan-t5-base")
    parser.add_argument("--tokenizer", type=Path, default=Path("assets/flan-t5/tokenizer.json"))
    parser.add_argument("--work", type=Path, required=True, help="scratch directory for encoder states")
    parser.add_argument("--output", type=Path, default=Path("results/aligned_study"))
    parser.add_argument("--undirected", action="store_true", help="treat a link and its reverse as the same")
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS, help="for the fit stage")
    parser.add_argument("--workers", type=int, default=0, help="fit linkers in this many single-core CPU workers")
    args = parser.parse_args()
    global DIRECTED
    DIRECTED = not args.undirected
    if args.workers and args.stage != "extract":
        global DEVICE
        DEVICE = "cpu"
        # Autograd in a forked worker starts a thread for each visible GPU, which aborts the worker.
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            parser.error("hide the GPUs from CPU workers by setting CUDA_VISIBLE_DEVICES to an empty string")
        torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    tok = PreTrainedTokenizerFast(tokenizer_file=str(args.tokenizer), eos_token="</s>",
                                  unk_token="<unk>", pad_token="<pad>")
    if args.stage == "micro":
        fit_micro(args, tok)
    for name in args.corpora if args.stage != "micro" else ():
        extract_corpus(name, args, tok) if args.stage == "extract" else fit_corpus(name, args)


if __name__ == "__main__":
    main()
