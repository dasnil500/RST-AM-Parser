"""Compare our relation labels for gold components with systems published in 2022-2026 (not part of the first paper)."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.aligned_tables import wrap
from experiments.compare_baselines import drop_direction, link_scores
from experiments.published_tables import OURS, ours, published

# Support, attack and macro F1 when the pair is known to be linked.
PREMISES = (("MRC-GEN", "liu-etal-2023-argument", 139, "97.7 58.9 78.2"), ("AutoAM", "cao-2023-autoam", 125, "97.6 53.2 75.4"))
CLAIMS = (
    ("RoBERTa", "saadat-yazdi-etal-2023-uncovering", 125, "- - 66"),
    ("KE-RoBERTa", "saadat-yazdi-etal-2023-uncovering", 125, "- - 70"),
    ("RoBERTa+", "contalbo-etal-2024-argument", 125, "- - 65.15"),
    ("DISARM", "contalbo-etal-2024-argument", 125, "- - 70.1"),
    ("CIARAM", "das-etal-2026-ciaram", 220, "- - 49.5"))
# Link F1, then micro and macro F1 of labeled links, for AAE paragraphs and AbstRCT.
LINKS = (
    ("ST", "morio-etal-2022-end", 149, "69.33 68.14 57.11", "59.65 57.10 47.12"),
    ("MT-All", "morio-etal-2022-end", 149, "- - -", "60.66 58.05 50.75"),
    ("ResAttArg", "galassi-etal-2023-multi", "--", "36.3 - -", "54.43 - -"),
    ("MRC-GEN", "liu-etal-2023-argument", 139, "70.9 - -", "- - -"),
    ("AutoAM", "cao-2023-autoam", 125, "65.8 - -", "- - -"),
    ("PITA", "sun-etal-2024-pita", "n/s", "73.5 - 59.2", "- - -"),
    ("UniASA", "bao-etal-2025-uniasa", 247, "69.80 69.26 56.24", "60.77 58.50 48.01"),
    ("Key phrases", "das-etal-2025-role", 220, "69.3 - -", "- - -"),
    ("FOL-AM", "sun-etal-2025-learning", "n/s", "75.7 - 64.0", "- - -"),
    ("CU-MAM", "gemechu-reed-2025-cu", "n/s", "75.4 73.1 82.7$^b$", "- - -"))
# Macro F1 over support, attack and none for AAE, AbstRCT and the microtexts.
ALL_PAIRS = (
    ("ResAttArg", "galassi-etal-2023-multi", "--", "41.6 70.92 -"),
    ("SeqMT", "si-etal-2023-biomedical", "n/s", "- 71.24$^c$ -"),
    ("MRC-GEN", "liu-etal-2023-argument", 139, "- 74.97 -"),
    ("DMON", "wei-etal-2024-dmon", "n/s", "- 76.30 -"))
UNORDERED = (("RoBERTa", "baba-chudziak-2026-components", 125, "47.3 - -"),)
WINDOW = (
    ("Context", "hua-wang-2022-efficient", 125, "67.68 63.73 -"),
    ("ECASE", "luo-etal-2023-enhancing", 125, "69.51 73.59$^d$ -"),
    ("E-ASE", "xu-etal-2025-argument", "n/s", "70.07 74.29$^d$ -"))
SAMPLED = (
    ("ARIES, T5", "gemechu-etal-2024-aries", 220, "75 83 68"),
    ("External knowledge", "gemechu-reed-2024-external", 110, "85 87 84"),
    ("DialoGPT", "ruiz-dolz-etal-2025-looking", 117, "84 78 52"))


def f1(gold, label, value):
    return 200 * np.sum((gold == value) & (label == value)) / max(1, np.sum(gold == value) + np.sum(label == value))


def macro(gold, label, classes):
    each = [f1(gold, label, c) for c in classes]
    return each + [np.mean(each)]


def gold_component_scores(root, name, subset):
    """Mean scores over fits with gold components: linked pairs, links, and support/attack/none."""
    rows, rng = {}, np.random.default_rng(0)
    for extractor in (1, 2, 3):
        data = np.load(root / f"{name}-{extractor}.npz")
        meta = json.loads(str(data["meta"]))
        doc, gold = data["gold_doc"].astype(int), data["gold_link"].astype(int)
        use = np.array([subset in (None, s) for s in meta["subsets"]])
        here = use[doc]
        totals = np.bincount(gold[here & (gold >= 0)])
        truth = np.where(gold < 0, 2, np.minimum(gold, 1))
        both = {}
        for d, h in zip(doc, np.arange(len(doc))):
            both.setdefault(d, []).append(h)
        paired = np.zeros(len(doc), bool)
        for places in both.values():
            n = round((1 + np.sqrt(1 + 4 * len(places))) / 2)
            grid = np.zeros((n, n), bool)
            grid[~np.eye(n, dtype=bool)] = gold[places] >= 0
            paired[places] = (grid | grid.T)[~np.eye(n, dtype=bool)]
        linked, free = np.flatnonzero(here & (gold >= 0)), np.flatnonzero(here & ~paired)
        for arm, _ in OURS:
            for seed in range(len(meta["seeds"])):
                k = meta["arms"].index(arm) * len(meta["seeds"]) + seed
                p, kind = data["gold_probability"][k], data["gold_kind"][k].astype(int)
                kept = data["gold_kept"][k].astype(bool) if name == "micro" else p > meta["fits"][k]["threshold"]
                three = np.where(kept, np.minimum(kind, 1), 2)
                row = rows.setdefault(arm, {})
                row.setdefault("labels", []).append(macro(truth[linked], np.minimum(kind[linked], 1), (0, 1)))
                row.setdefault("links", []).append(link_scores(gold[here], kind[here], kept[here], totals))
                row.setdefault("all", []).append(macro(truth[here], three[here], (0, 1, 2))[-1])
                pick = np.concatenate([linked, rng.choice(free, min(len(free), 2 * len(linked)), replace=False)])
                row.setdefault("sampled", []).append(macro(truth[pick], three[pick], (0, 1, 2))[-1])
                if name == "AAEC":
                    d, g, q, on = drop_direction(doc, p, gold, kind, kept)
                    g, q = np.where(g < 0, 2, np.minimum(g, 1)), np.where(on, np.minimum(q, 1), 2)
                    row.setdefault("unordered", []).append(macro(g[use[d]], q[use[d]], (0, 1, 2))[-1])
    return {arm: {k: np.mean(v, 0) for k, v in row.items()} for arm, row in rows.items()}


def given_pair_scores(root):
    """Support, attack and macro F1 on the CIARAM test pairs."""
    labels, rows = np.load(root / "labels.npz"), {}
    keep, gold = labels["ciaram"], labels["attack"]
    for extractor in (1, 2, 3):
        data = np.load(root / f"{extractor}.npz")
        meta = json.loads(str(data["meta"]))
        for arm, _ in OURS:
            first = meta["arms"].index(arm) * len(meta["seeds"])
            for p in data["essays"][first:first + len(meta["seeds"])]:
                rows.setdefault(arm, []).append(macro(gold[keep], (p[keep] > .5).astype(int), (0, 1)))
    return {arm: np.mean(v, 0) for arm, v in rows.items()}


def given_components(args):
    study = args.root / "aligned_study"
    aae, trials, micro = (gold_component_scores(study, n, s) for n, s in (("AAEC", None), ("AbstRCT", "test"), ("micro", None)))
    pairs = given_pair_scores(args.root / "relation_task")
    arms = [arm for arm, _ in OURS]
    head = lambda text: f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{{text}}}}}\\\\\n"
    three = lambda key: ours({a: [aae[a][key]] + ([trials[a][key], micro[a][key]] if key != "unordered" else []) for a in arms}, 6)
    body = ("\\multicolumn{8}{@{}l}{\\textbf{(a) The pair is linked: support or attack?}}\\\\\n"
            "System & Size & Support & Attack & Macro & & & \\\\\n\\midrule\n"
            + head("AAE, 809 premise links") + published(PREMISES, 3).replace("\\\\\n", " & & &\\\\\n")
            + ours({a: aae[a]["labels"] for a in arms}, 3).replace("\\\\\n", " & & &\\\\\n")
            + head("AAE, premise links and claim stance, 1,100 pairs") + published(CLAIMS, 3).replace("\\\\\n", " & & &\\\\\n")
            + ours(pairs, 3).replace("\\\\\n", " & & &\\\\\n")
            + "\\midrule\n\\multicolumn{8}{@{}l}{\\textbf{(b) Which components are linked, and how?}}\\\\\n"
            " & & \\multicolumn{3}{c}{AAE} & \\multicolumn{3}{c}{AbstRCT}\\\\\n\\cmidrule(lr){3-5}\\cmidrule(l){6-8}\n"
            "System & Size & Link & Micro & Macro & Link & Micro & Macro\\\\\n\\midrule\n"
            + published(LINKS, 6) + ours({a: [*aae[a]["links"], *trials[a]["links"]] for a in arms}, 6)
            + "\\midrule\n\\multicolumn{8}{@{}l}{\\textbf{(c) Support, attack or none (macro F1)}}\\\\\n"
            "System & Size & AAE & AbstRCT & Micro. & & & \\\\\n\\midrule\n"
            + (head("All ordered pairs of a paragraph or abstract") + published(ALL_PAIRS, 6) + three("all")
               + head("All unordered pairs of a paragraph") + published(UNORDERED, 6) + three("unordered")
               + head("All pairs within a window of the whole text") + published(WINDOW, 6)
               + head("Sampled unlinked pairs, pairs split at random; ours: held-out texts, two unlinked pairs per link")
               + published(SAMPLED, 6) + three("sampled")).replace(" & -- & -- & --\\\\\n", " & & &\\\\\n"))
    caption = ("Relation classification with gold components: published systems from 2022--2026 and our linkers. Published "
               "systems do not use RST. Micro.: microtexts, where ours use gold RST and cross-validation. "
               "Size as in Table~\\ref{tab:published}; n/s: not stated. $^b$As printed; the authors advise caution in comparing setups. "
               "$^c$As quoted by \\citet{liu-etal-2023-argument}. $^d$Attack links are dropped or treated as none.")
    return wrap(body, caption, "tab:given", "@{}lrrrrrrr@{}", "scriptsize", 4, "*", "p")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    print(given_components(parser.parse_args()))


if __name__ == "__main__":
    main()
