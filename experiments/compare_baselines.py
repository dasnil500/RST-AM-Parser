"""ACI, ACC, ARI and ARC micro-F1 from saved fits, with and without link direction."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.corpora import load


def f1(hits, predicted, gold):
    return 200 * hits / max(1, predicted + gold)


def reverse_index(doc):
    """Row of the reversed pair, for ordered pairs stored per document in row-major order without the diagonal."""
    reverse, start = np.empty(len(doc), int), 0
    while start < len(doc):
        end = start + np.searchsorted(doc[start:], doc[start], side="right")
        n = round((1 + np.sqrt(1 + 4 * (end - start))) / 2)
        if n * (n - 1) != end - start:
            raise ValueError("Expected every ordered pair of each document")
        off, rows = ~np.eye(n, dtype=bool), np.full((n, n), -1)
        rows[off] = np.arange(start, end)
        reverse[rows[off]] = rows.T[off]
        start = end
    return reverse


def drop_direction(doc, probability, gold, kind, kept):
    """Keep one row per unordered pair, with the more probable direction's score and label."""
    back = reverse_index(doc)
    if ((gold >= 0) & (gold[back] >= 0)).any():
        raise ValueError("Linked in both directions")
    once, best = np.arange(len(doc)) < back, np.where(probability >= probability[back], np.arange(len(doc)), back)
    return doc[once], np.maximum(gold, gold[back])[once], kind[best][once], (kept | kept[back])[once]


def link_scores(gold, kind, kept, totals):
    hit = kept & (gold == kind) & (gold >= 0)
    each = [f1((hit & (gold == c)).sum(), (kept & (kind == c)).sum(), n) for c, n in enumerate(totals)]
    return [f1((kept & (gold >= 0)).sum(), kept.sum(), sum(totals)), f1(hit.sum(), kept.sum(), sum(totals)), np.mean(each)]


def components(docs, spans, cut):
    gold = [{c[:cut] for c in d["components"]} for d in docs]
    found = [{tuple(s[:cut]) for s in spans[d["id"]]} for d in docs]
    return f1(sum(len(g & p) for g, p in zip(gold, found)), sum(map(len, found)), sum(map(len, gold)))


def compare(name, scores, spans, source, subset):
    docs = load(name, "test", source)
    use = np.array([subset is None or d.get("subset") == subset for d in docs])
    kept_docs = [d for d, u in zip(docs, use) if u]
    labels = [label for d in kept_docs for *_, label in d["links"]]
    totals = np.bincount(labels)
    found, extraction = {}, []
    for path in sorted(scores.glob(f"{name}-?.npz")):
        predicted = json.loads((spans / f"{path.stem}-spans.json").read_text())["spans"]["test"]
        extraction.append([components(kept_docs, predicted, cut) for cut in (2, 3)])
        data = np.load(path)
        meta = json.loads(str(data["meta"]))
        doc, gold = data["predicted_doc"].astype(int), data["predicted_link"].astype(int)
        ordered = len(doc) == sum(n * (n - 1) for n in (len({tuple(s[:2]) for s in predicted[d["id"]]}) for d in docs))
        for k, fit in enumerate(meta["fits"]):
            p, kind = data["predicted_probability"][k], data["predicted_kind"][k].astype(int)
            on = p > fit["threshold"]
            row = found.setdefault(fit["arm"], {})
            if ordered:
                here = use[doc]
                row.setdefault("directed", []).append(link_scores(gold[here], kind[here], on[here], totals))
                free = drop_direction(doc, p, gold, kind, on)
            else:
                free = doc, gold, kind, on
            here = use[free[0]]
            row.setdefault("direction_free", []).append(link_scores(*(v[here] for v in free[1:]), totals))
    aci, acc = np.mean(extraction, 0)
    return dict(documents=len(kept_docs), links=len(labels), extractors=len(extraction), aci=aci, acc=acc, arms={
        arm: {rule: dict(zip(("ari", "arc", "arc_macro"), np.mean(v, 0)), arc_sd=np.std([x[1] for x in v], ddof=1))
              for rule, v in rules.items()} for arm, rules in found.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("AAEC", "AAEC_essay", "AbstRCT"))
    parser.add_argument("scores", type=Path, help="directory with the fitted linkers' .npz files")
    parser.add_argument("--spans", type=Path, help="directory with the extractors' span files, if different")
    parser.add_argument("--source", type=Path, default=Path("../tanl/data"))
    parser.add_argument("--subset", help="'test' selects the neoplasm set of AbstRCT")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = compare(args.name, args.scores, args.spans or args.scores, args.source, args.subset)
    print(f"{args.name} documents {result['documents']} links {result['links']} extractors {result['extractors']} "
          f"ACI {result['aci']:.1f} ACC {result['acc']:.1f}")
    for arm, rules in result["arms"].items():
        for rule, v in rules.items():
            print(f"  {arm:16} {rule:15} ARI {v['ari']:.1f} ARC {v['arc']:.1f} (sd {v['arc_sd']:.1f}) macro {v['arc_macro']:.1f}")
    if args.output:
        args.output.write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
