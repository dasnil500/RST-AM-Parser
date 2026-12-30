"""Matched discourse ablations with frozen component checkpoints."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from transformers import PreTrainedTokenizerFast, T5ForConditionalGeneration

from models.data import AAECNew, AAECV2New, AbstRCTNew, find_overlapping_token_indices
from models.graph import RGCN
from models.relation_parser import RelationBiaffineHead
from pipeline.helpers import build_predicted_span_batch_for_biaffine


DATASETS = {"AAEC": AAECNew, "AAEC_v2": AAECV2New, "AbstRCT": AbstRCTNew}
MODES = ("none", "edu", "shuffled", "full", "condensed")
GRID = np.r_[np.geomspace(.001, .1, 21), np.arange(.11, 1, .01)]


def shuffle_graph(graph, permutation):
    return graph[:, permutation][:, :, permutation]


def aligned_char_ranges(sample):
    pieces = [" " + token[1:] if token.startswith("Ġ") else token
              for token in sample["bpe_tokens"]]
    reconstructed = "".join(pieces)
    if reconstructed.strip() != sample["input"]:
        raise ValueError("Reconstructed text differs from tokenized input")
    shift = len(reconstructed) - len(reconstructed.lstrip())
    boundaries = np.r_[0, np.cumsum([len(p) for p in pieces])]
    ranges = []
    for lo, hi in sample["gold_adu_spans"]:
        piece = reconstructed[boundaries[lo]:boundaries[hi + 1]]
        start = int(boundaries[lo]) - shift + len(piece) - len(piece.lstrip())
        end = int(boundaries[hi + 1]) - shift - (len(piece) - len(piece.rstrip()))
        ranges.append((start, end))
    return ranges


def aligned_span_ranges(sample, offsets):
    ranges = []
    for start, end in aligned_char_ranges(sample):
        indices = find_overlapping_token_indices(offsets, start, end)
        if indices:
            ranges.append([indices[0], indices[-1]])
    return ranges


def pool_span_representations(token_reprs, span_token_ranges, span_mask):
    bsz, _, hidden = token_reprs.shape
    n_spans = span_token_ranges.shape[1]
    span_reprs = token_reprs.new_zeros((bsz, n_spans, hidden))
    for b in range(bsz):
        for s in torch.nonzero(span_mask[b], as_tuple=False).flatten():
            start = int(span_token_ranges[b, s, 0].item())
            end = int(span_token_ranges[b, s, 1].item())
            if start < 0 or end < start:
                continue
            span_reprs[b, s] = token_reprs[b, start:end + 1].mean(dim=0)
    return span_reprs


@torch.no_grad()
def extract(dataset, split, model, tok, batch_size, limit, *, span_ranges=None,
            feature_encoder=None, feature_tokenizer=None, gold_only=False,
            preserve_punctuation=False, endpoint_records=None):
    rows = json.loads(Path(f"data/{dataset}/cleaned_data/data.{split}.json").read_text())
    cfg = {"dataset": dataset, "max_seq_length": limit, "component_use_full_tanl_target": False}
    ds = DATASETS[dataset](cfg, tok, split, rows, edu_tokenizer=feature_tokenizer or tok)
    if model.config.num_decoder_layers < 1:
        raise ValueError("A component generation checkpoint is required")
    output = []
    rng = torch.Generator().manual_seed(4200)
    n_classes = 3 if dataset == "AbstRCT" else 2
    for step, gold in enumerate(DataLoader(ds, batch_size=batch_size, collate_fn=ds.collate_fn)):
        ids = gold["input_ids"].cuda()
        mask = gold["attention_mask"].cuda()
        start = step * batch_size
        batch_rows = ds.data[start:start + len(ids)]
        texts = [r["input"] for r in batch_rows]
        offsets = tok(texts, padding=True, truncation=True, max_length=limit,
                      return_offsets_mapping=True)["offset_mapping"]
        for i, (row, row_offsets) in enumerate(zip(batch_rows, offsets)):
            ranges = aligned_span_ranges(row, row_offsets)
            n = int(gold["biaffine_span_mask"][i].sum())
            if len(ranges) != n or n != len(row["gold_adu_spans"]):
                raise ValueError(f"{dataset}/{split}/{start + i}: gold span lost during alignment")
            if n:
                gold["biaffine_span_token_ranges"][i, :n] = torch.tensor(ranges)
        if feature_encoder is None or not gold_only:
            encoded = model.encoder(input_ids=ids, attention_mask=mask, return_dict=True)
            if feature_encoder is None:
                hidden = encoded.last_hidden_state.float().cpu()
        packs = [gold]
        if not gold_only:
            tokens = model.generate(encoder_outputs=encoded, attention_mask=mask,
                                    max_length=limit, num_beams=4)
            decoded = tok.batch_decode(tokens, skip_special_tokens=True)
            if endpoint_records is not None:
                endpoint_records.extend(
                    (rows[start + i]["para_id"], row["input"], aligned_char_ranges(row),
                     offsets[i], decoded[i]) for i, row in enumerate(batch_rows)
                )
            pred = build_predicted_span_batch_for_biaffine(
                texts, decoded, gold, tok, limit, n_classes, True, False,
                preserve_punctuation=preserve_punctuation,
            )
            packs.append(pred)
        ranges = [p["biaffine_span_token_ranges"] for p in packs]
        masks = [p["biaffine_span_mask"] for p in packs]
        if span_ranges is not None:
            span_ranges.extend(tuple(r[i, m[i]].tolist() for r, m in zip(ranges, masks))
                               for i in range(len(ids)))
        if feature_encoder is not None and feature_tokenizer is tok:
            hidden = feature_encoder(input_ids=ids, attention_mask=mask).last_hidden_state.float().cpu()
        elif feature_encoder is not None:
            inputs = feature_tokenizer(texts, padding=True, return_offsets_mapping=True,
                                       return_tensors="pt")
            feature_offsets = inputs.pop("offset_mapping").tolist()
            remapped = [torch.full_like(r, -1) for r in ranges]
            for i, (src, dst) in enumerate(zip(offsets, feature_offsets)):
                for r, m, target in zip(ranges, masks, remapped):
                    for j, (lo, hi) in enumerate(r[i, m[i]].tolist()):
                        indices = find_overlapping_token_indices(dst, src[lo][0], src[hi][1])
                        if not indices:
                            raise ValueError(f"Unmapped feature span in {dataset}/{split}/{start + i}")
                        target[i, j] = torch.tensor([indices[0], indices[-1]])
            ranges = remapped
            hidden = feature_encoder(**inputs.to("cuda")).last_hidden_state.float().cpu()
        span_views = []
        for r, m in zip(ranges, masks):
            span_views.append(pool_span_representations(hidden, r, m))
        edu_encoder = model.encoder if feature_encoder is None else feature_encoder
        edu_hidden = edu_encoder(
            input_ids=gold["EDU_text_cat_idxs"].cuda(),
            attention_mask=gold["EDU_text_cat_attn"].cuda(),
            return_dict=True,
        ).last_hidden_state.float().cpu()
        for i in range(len(ids)):
            views = []
            for pack, spans in zip(packs, span_views):
                n = int(pack["biaffine_span_mask"][i].sum())
                views.append((spans[i, :n].clone(), pack["biaffine_rel_target"][i, :n, :n].clone()))
            nodes = int(gold["EDU_attn"][i].sum())
            vectors = []
            for lo, hi in gold["EDU_index"][i]:
                vectors.append(edu_hidden[i, lo:hi + 1].mean(0))
            graph = gold["EDU_graph"][i, :, :nodes, :nodes].clone()
            edu = torch.stack(vectors)
            if len(edu) != nodes or not torch.isfinite(edu).all():
                raise ValueError(f"Invalid EDU features: {dataset}/{split}/{start + i}")
            predicted_view = views[1] if not gold_only else None
            mapping = pred["pred_to_gold_idx"][i, :len(views[1][0])].tolist() if not gold_only else None
            output.append((views[0], predicted_view, mapping,
                           edu, graph, shuffle_graph(graph, torch.randperm(nodes, generator=rng)),
                           str(rows[start + i]["essay_id"])))
        if (step + 1) % 10 == 0:
            print(dataset, split, len(output), "/", len(ds), flush=True)
    return output


class Linker(nn.Module):
    def __init__(self, mode, hidden, channels, classes):
        super().__init__()
        self.mode = mode
        self.head = RelationBiaffineHead(192, 256, classes, .15)
        self.span = nn.Linear(hidden, 192)
        if mode != "none":
            self.edu = nn.Linear(hidden, 192)
            self.attn = nn.MultiheadAttention(192, 4, dropout=.1, batch_first=True)
            self.fuse = nn.Sequential(nn.Linear(384, 192), nn.LayerNorm(192))
        if mode in ("full", "shuffled", "condensed"):
            self.graph = RGCN(channels, 192, 192, 2, edge_norm=True)
        if mode == "condensed":
            self.slots = nn.Parameter(torch.randn(4, 192) / 192**.5)
            self.compress = nn.MultiheadAttention(192, 4, dropout=.1, batch_first=True)

    def forward(self, spans, edu, graph, edu_mask):
        spans = self.span(spans)
        if self.mode != "none":
            edu = self.edu(edu)
            if self.mode != "edu":
                edu = self.graph(edu, graph)
            if self.mode == "condensed":
                edu = self.compress(self.slots.expand(len(spans), -1, -1), edu, edu,
                                    key_padding_mask=~edu_mask, need_weights=False)[0]
                edu_mask = None
            context = self.attn(spans, edu, edu, key_padding_mask=None if edu_mask is None
                                else ~edu_mask, need_weights=False)[0]
            spans = self.fuse(torch.cat([spans, context], dim=-1))
        return self.head(spans)


def pack(items, view, mode):
    spans = pad_sequence([x[view][0] for x in items], batch_first=True)
    rels = torch.full((len(items), spans.size(1), spans.size(1)), -100, dtype=torch.long)
    pairs = torch.zeros_like(rels, dtype=torch.bool)
    for i, x in enumerate(items):
        n = len(x[view][0])
        rels[i, :n, :n] = x[view][1]
        pairs[i, :n, :n] = ~torch.eye(n, dtype=torch.bool)
    edu = graph = mask = None
    if mode != "none":
        edu = pad_sequence([x[3] for x in items], batch_first=True)
        n = edu.size(1)
        mask = torch.arange(n)[None] < torch.tensor([len(x[3]) for x in items])[:, None]
        graph = torch.zeros(len(items), items[0][4].size(0), n, n)
        for i, x in enumerate(items):
            g = x[5 if mode == "shuffled" else 4]
            graph[i, :, :g.size(1), :g.size(2)] = g
    return tuple(x.cuda() if x is not None else None for x in (spans, rels, pairs, edu, graph, mask))


def counts(gold, mapping, probs, types, thresholds):
    positives = {(i, j): gold[i, j] for i, j in zip(*np.where(gold >= 0))}
    arcs, labeled, scores = {}, {}, []
    for i, gi in enumerate(mapping):
        for j, gj in enumerate(mapping):
            if i == j:
                continue
            score = probs[i, j]
            scores.append(score)
            key = (gi, gj)
            if key in positives:
                arcs[key] = max(score, arcs.get(key, 0))
                if types[i, j] == positives[key]:
                    labeled[key] = max(score, labeled.get(key, 0))
    return np.stack([np.full(len(thresholds), len(positives))] + [
        len(v) - np.searchsorted(np.sort(v), thresholds, side="right")
        for v in (scores, list(arcs.values()), list(labeled.values()))
    ], -1)


@torch.no_grad()
def predict_pairs(model, items, view):
    model.eval()
    for start in range(0, len(items), 32):
        chunk = items[start:start + 32]
        spans, _, _, edu, graph, mask = pack(chunk, view, model.mode)
        arc, rel = model(spans, edu, graph, mask)
        probs, types = arc.sigmoid().cpu().numpy(), rel.argmax(-1).cpu().numpy()
        yield from zip(probs, types)


def evaluate(model, items, thresholds, view, gold_filters=()):
    result = []
    for i, (x, (probs, types)) in enumerate(zip(items, predict_pairs(model, items, view))):
        gold = x[0][1].numpy()
        mapping = x[2] if view else list(range(len(gold)))
        if gold_filters:
            result.append([counts(np.where(mask, gold, -100), mapping, probs,
                                  types, thresholds) for mask in gold_filters[i]])
        else:
            result.append(counts(gold, mapping, probs, types, thresholds))
    return np.stack(result)


def f1(count_array):
    return 2 * count_array[..., 2:] / np.maximum(1, count_array[..., :1] + count_array[..., 1:2])


def study(args, train, dev, test):
    summary_path = args.output / "summary.json"
    metadata = dict(dataset=args.dataset, component=str(args.component), limit=args.limit,
                    epochs=args.epochs, documents=[x[-1] for x in test],
                    gold_alignment="trimmed_bpe_offsets")
    results = {}
    if getattr(args, "feature_encoder", None):
        metadata["feature_encoder"] = str(args.feature_encoder)
    if getattr(args, "preserve_punctuation", False):
        metadata["preserve_punctuation"] = True
    if summary_path.exists():
        existing = json.loads(summary_path.read_text())
        results = existing.pop("runs")
        if existing != metadata:
            raise ValueError(f"Existing experiment settings do not match {summary_path}")
    channels, hidden = train[0][4].size(0), train[0][3].size(-1)
    classes = 3 if args.dataset == "AbstRCT" else 2
    if not any((x[1][1] >= 0).any() for x in dev):
        raise ValueError(f"No reachable gold relations on {args.dataset} dev; check span alignment")
    for seed in args.seeds:
        for mode in getattr(args, "modes", MODES):
            key = f"{mode}-{seed}"
            if key in results:
                continue
            torch.manual_seed(seed)
            order = torch.Generator().manual_seed(seed)
            model = Linker(mode, hidden, channels, classes).cuda()
            optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
            weights = torch.tensor([1., 3., 6.] if classes == 3 else [1., 6.], device="cuda")
            best_score = -1
            for epoch in range(1, args.epochs + 1):
                model.train()
                for indices in torch.randperm(len(train), generator=order).split(32):
                    items = [train[int(i)] for i in indices]
                    optimizer.zero_grad()
                    trained = False
                    for view in (0, 1):
                        spans, rels, pairs, edu, graph, mask = pack(items, view, mode)
                        if not pairs.any():
                            continue
                        arc, rel = model(spans, edu, graph, mask)
                        linked = rels >= 0
                        loss = model.head.compute_loss(arc, rel, linked, rels, pairs, linked & pairs,
                                                       rel_class_weights=weights)["biaffine_loss"]
                        (loss * .5).backward()
                        trained = True
                    if trained:
                        nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                        optimizer.step()
                dev_counts = evaluate(model, dev, GRID, 1).sum(axis=0)
                dev_f1 = f1(dev_counts)
                index = dev_f1.sum(axis=1).argmax()
                score = dev_f1[index].sum()
                if score > best_score:
                    best_score = score
                    best = (epoch, GRID[index], dev_f1[index].tolist(),
                            {k: v.detach().clone() for k, v in model.state_dict().items()})
            epoch, threshold, dev_scores, state = best
            model.load_state_dict(state)
            strict = evaluate(model, test, [threshold], 1)[:, 0]
            oracle = evaluate(model, test, [threshold], 0)[:, 0]
            results[key] = dict(epoch=epoch, threshold=float(threshold), dev=dev_scores,
                                strict=f1(strict.sum(axis=0)).tolist(),
                                oracle=f1(oracle.sum(axis=0)).tolist(),
                                strict_counts=strict.tolist())
            print(args.dataset, key, epoch, threshold, results[key]["strict"], flush=True)
            torch.save({k: v.cpu() for k, v in state.items()}, args.output / f"{key}.pt")
            summary_path.write_text(json.dumps(dict(metadata, runs=results), indent=2))


def load_feature_encoder(path, tokenizer):
    from transformers import AutoConfig, DebertaV2Model, T5EncoderModel

    config = AutoConfig.from_pretrained(str(path))
    if config.model_type == "t5":
        return T5EncoderModel.from_pretrained(str(path)).eval().cuda().bfloat16(), tokenizer
    if config.model_type != "deberta-v2":
        raise ValueError(f"Unsupported feature encoder: {config.model_type}")
    feature_tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(path / "tokenizer.json"),
        pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
        sep_token="[SEP]", mask_token="[MASK]",
    )
    return DebertaV2Model.from_pretrained(str(path)).eval().cuda().bfloat16(), feature_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--component", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--feature-encoder", type=Path,
                        help="Optional local T5 or DeBERTa-v3 checkpoint for frozen linker features")
    parser.add_argument("--preserve-punctuation", action="store_true")
    parser.add_argument("--diagnostics", action="store_true",
                        help="Measure component coverage and replay the fitted test linkers")
    args = parser.parse_args()
    if args.diagnostics and (len(set(args.seeds)) != 3 or
                             not {"edu", "shuffled", "full"}.issubset(args.modes)):
        parser.error("--diagnostics requires three seeds and the edu, shuffled, and full modes")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    tok = PreTrainedTokenizerFast(tokenizer_file=str(args.tokenizer), eos_token="</s>",
                                  unk_token="<unk>", pad_token="<pad>")
    model = T5ForConditionalGeneration.from_pretrained(str(args.component)).eval().cuda().bfloat16()
    feature_encoder = feature_tokenizer = None
    if args.feature_encoder:
        feature_encoder, feature_tokenizer = load_feature_encoder(args.feature_encoder, tok)
    test_ranges = []
    train, dev, test = [
        extract(args.dataset, split, model, tok, args.batch_size, args.limit,
                feature_encoder=feature_encoder, feature_tokenizer=feature_tokenizer,
                preserve_punctuation=args.preserve_punctuation,
                span_ranges=test_ranges if split == "test" and args.diagnostics else None)
        for split in ("train", "dev", "test")
    ]
    del model, feature_encoder
    study(args, train, dev, test)
    if args.diagnostics:
        from experiments.analyze_discourse_study import diagnostic

        del train, dev
        summary = json.loads((args.output / "summary.json").read_text())
        result = diagnostic(summary, args.output, test, test_ranges)
        (args.output / "diagnostics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
