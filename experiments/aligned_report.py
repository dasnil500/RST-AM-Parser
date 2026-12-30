"""Summarize the aligned study with paired intervals over documents and linker seeds."""
import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

PRIMARY = (("full", "distance"), ("direct", "direct_distance"))
CONTRASTS = (*PRIMARY, ("full", "uniform"), ("full", "placement"), ("full", "relabel"), ("full", "edu"),
             ("relabel", "edu"), ("placement", "edu"),
             ("direct", "edu"), ("distance", "edu"), ("uniform", "edu"), ("edu", "none"))
DRAWS = 10000
VIEWS = {"AAEC": ("predicted", "gold"), "AbstRCT": ("predicted", "gold"), "micro": ("gold",)}


def weighted_scores(probability, hit, kept, group, links, weights):
    """Average precision and F1 for each row of document weights."""
    order = np.argsort(-probability, kind="stable")
    ap, f1 = np.empty(len(weights)), np.empty(len(weights))
    total = np.maximum(weights @ links, 1)
    for start in range(0, len(weights), 500):
        w = weights[start:start + 500][:, group[order]].astype(np.float32)
        good = w * hit[order]
        at = slice(start, start + len(w))
        ap[at] = (good * np.cumsum(good, 1) / np.maximum(np.cumsum(w, 1), 1)).sum(1) / total[at]
        f1[at] = 2 * (good * kept[order]).sum(1) / ((w * kept[order]).sum(1) + total[at])
    return 100 * ap, 100 * f1


SHARED = ()


def seed_mean(values, picks):
    """Average (extractor, seed, draw) scores with one set of resampled seeds per extractor and draw."""
    return (values * picks).sum(1) / picks.sum(1)


def interval(sample):
    return np.percentile(sample, [2.5, 97.5]).tolist()


def score_job(job):
    """Score one fit. Large arrays come from the forked parent."""
    p, hit, kept, group = job
    return weighted_scores(p, hit, kept, group, *SHARED)


def corpus(paths, view, workers=1, against=None):
    """Scores with shape (metric, arm, extractor, seed, draw); draw 0 is the observed sample.

    With `against`, the gold label of every link by document, only attack links are scored: a pair counts
    as a prediction if its predicted label is any kind of attack, and as a hit if that label is correct.
    """
    global SHARED
    table = facts = weights = None
    for e, path in enumerate(paths):
        data = np.load(path)
        meta = json.loads(str(data["meta"]))
        groups, inverse = np.unique(meta["documents"], return_inverse=True)
        links = np.bincount(inverse, meta["links"] if against is None else against)
        if weights is None:
            n = len(groups)
            draws = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), DRAWS)
            weights = np.vstack([np.ones(n, dtype=int), draws])
            arms, seeds = meta["arms"], meta["seeds"]
            table = np.empty((2, len(arms), len(paths), len(seeds), DRAWS + 1))
            facts = dict(arms=arms, seeds=seeds, groups=n, links=int(links.sum()), reachable=[], fits=[])
        group, gold = inverse[data[f"{view}_doc"]], data[f"{view}_link"]
        facts["reachable"].append(int((gold >= 0).sum()))
        facts["fits"].append(meta["fits"])
        chosen = {(f["arm"], f["seed"]): f["threshold"] for f in meta["fits"]}
        fits, jobs = [(a, s) for a in arms for s in seeds], []
        for k, fit in enumerate(fits):
            p, kind = data[f"{view}_probability"][k], data[f"{view}_kind"][k]
            kept = data["gold_kept"][k] if "gold_kept" in data else p > chosen[fit]
            use = slice(None) if against is None else kind > 0
            jobs.append((p[use], ((gold >= 0) & (gold == kind))[use], kept[use], group[use]))
        SHARED = (links, weights)
        if workers > 1:
            with ProcessPoolExecutor(workers, multiprocessing.get_context("fork")) as pool:
                scores = list(pool.map(score_job, jobs))
        else:
            scores = list(map(score_job, jobs))
        for (arm, seed), pair in zip(fits, scores):
            table[:, arms.index(arm), e, seeds.index(seed)] = pair
    return table, facts


def summarize(table, facts):
    arms, n = facts["arms"], len(facts["seeds"])
    extractors, draws = table.shape[2], table.shape[-1]
    rng = np.random.default_rng(43)
    picks = rng.multinomial(n, np.full(n, 1 / n), (extractors, draws)).transpose(0, 2, 1).astype(float)
    picks[..., 0] = 1
    flat = np.ones_like(picks)
    which = rng.multinomial(extractors, np.full(extractors, 1 / extractors), draws).T / extractors
    out = dict(groups=facts["groups"], links=facts["links"], reachable=facts["reachable"], metrics={})
    for m, metric in enumerate(("ap", "f1")):
        observed = table[m, ..., 0]
        both = {a: seed_mean(table[m, i], picks) for i, a in enumerate(arms)}
        docs = {a: seed_mean(table[m, i], flat) for i, a in enumerate(arms)}
        result = dict(mean={a: observed[i].mean() for i, a in enumerate(arms)},
                      sd={a: observed[i].std(1, ddof=1).mean() for i, a in enumerate(arms)},
                      by_extractor={a: observed[i].mean(1).tolist() for i, a in enumerate(arms)}, contrasts={})
        for a, b in CONTRASTS:
            gap = both[a] - both[b]
            fits = observed[arms.index(a)] - observed[arms.index(b)]
            result["contrasts"][f"{a}-{b}"] = dict(
                delta=fits.mean(), ci=interval(gap.mean(0)[1:]),
                ci_documents=interval((docs[a] - docs[b]).mean(0)[1:]),
                ci_extractors=interval((gap * which).sum(0)[1:]),
                by_extractor=fits.mean(1).tolist(), by_extractor_ci=[interval(g[1:]) for g in gap],
                wins=int((fits > 0).sum()), fits=fits.size, sd=fits.std(1, ddof=1).mean())
        out["metrics"][metric] = result
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="existing corpora in this file are kept")
    parser.add_argument("--corpora", nargs="+", choices=list(VIEWS), default=list(VIEWS))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    report = json.loads(args.output.read_text()) if args.output.exists() else {}
    for name in args.corpora:
        views = VIEWS[name]
        paths = sorted(args.root.glob(f"{name}-?.npz"))
        for view in views if paths else ():
            result = summarize(*corpus(paths, view, args.workers))
            # Attack links per document come from the gold view, which contains every link.
            data = np.load(paths[0])
            attacks = np.bincount(data["gold_doc"][data["gold_link"] > 0],
                                  minlength=len(json.loads(str(data["meta"]))["documents"]))
            result["attacks"] = summarize(*corpus(paths, view, args.workers, attacks))
            report[f"{name}-{view}"] = result
            print(name, view, "links", result["links"], "reachable", result["reachable"])
            for metric, values in (*result["metrics"].items(), *(("attack " + k, v) for k, v in result["attacks"]["metrics"].items())):
                print(" ", metric, {a: round(v, 2) for a, v in values["mean"].items()})
                for key, c in values["contrasts"].items():
                    print(f"    {key:24} {c['delta']:+.2f} [{c['ci'][0]:.2f}, {c['ci'][1]:.2f}]  wins {c['wins']}/{c['fits']}")
    args.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
