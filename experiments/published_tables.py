"""Compare our end-to-end scores with systems published in 2022-2026 and no larger than FLAN-T5-base."""
import argparse
import json
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from experiments.aligned_tables import wrap
from experiments.compare_baselines import compare

OURS = (("direct_distance", "Ours, Pair distance"), ("direct", "Ours, Pair RST"))
# Name, citation, millions of pretrained parameters, then AAE and AbstRCT ACI, ACC, ARI and ARC as printed in the papers.
DIRECTED = (
    ("ST", "morio-etal-2022-end", 149, "85.21 75.54 55.66 55.17", "70.29 64.16 39.35 38.38"),
    ("MT-All", "morio-etal-2022-end", 149, "85.20 75.66 55.72 55.17", "70.93 64.78 39.74 38.71"),
    ("FLAN-T5", "kawarada-etal-2024-argument", 220, "- - - -", "- 68.76 - 38.31"),
    ("UniASA", "bao-etal-2025-uniasa", 247, "86.56 77.60 57.22 56.33", "74.35 69.67 40.45 39.11"),
    ("ST, synthetic data", "bao-etal-2025-exploring-quality", 149, "86.38 78.04 - 56.94", "74.10 67.49 - 40.03"),
    ("UniASA, synthetic data", "bao-etal-2025-exploring-quality", "247\\textsuperscript{a}", "87.96 78.22 - 56.91", "80.94 73.11 - 42.25"),
    ("FLAN-T5, synthetic data", "kawarada-etal-2026-structure", 220, "- 77.48 - 56.36", "- 72.00 - 40.30"))
UNDIRECTED = (("DENIM", "sun2024discourse", 139, "85.75 76.50 59.55 58.51", "77.52 70.19 41.79 40.46"),)
STANCE = (
    ("GMAM", "bao-etal-2022-generative", 139, "84.10 75.94 50.40 50.08"),
    ("Unified-AM", "sazid-mercer-2022-unified", "--", "- 71.35 - 54.27"),
    ("ST", "morio-etal-2022-end", 149, "- 76.48 - 59.55"),
    ("FLAN-T5", "kawarada-etal-2024-argument", 220, "- 75.55 - 58.51"),
    ("argTANL", "das-etal-2025-exploration", 220, "- 77.14 - 52.12"),
    ("UniASA", "bao-etal-2025-uniasa", 247, "85.50 76.80 60.59 59.86"))


def cell(value):
    number, mark = re.fullmatch(r"([\d.]+|-)(\$.*\$)?", value).groups()
    if number == "-":
        return "--"
    whole = "." not in number
    return (number if whole else str(Decimal(number).quantize(Decimal("0.1"), ROUND_HALF_UP))) + (mark or "")


def published(rows, width):
    lines = []
    for name, key, size, *values in rows:
        cells = [cell(v) for part in values for v in part.split()]
        lines.append(" & ".join([f"{name} \\citep{{{key}}}", str(size)] + cells + ["--"] * (width - len(cells))) + "\\\\\n")
    return "".join(lines)


def ours(values, width):
    lines = []
    for arm, name in OURS:
        cells = ["--" if v is None else f"{v:.1f}" for v in values[arm]]
        lines.append(" & ".join([name, "248"] + cells + ["--"] * (width - len(cells))) + "\\\\\n")
    return "".join(lines)


def our_scores(root, source):
    """ACI, ACC, ARI and ARC on AAE and AbstRCT neoplasm for each scoring rule and arm."""
    result = {}
    for folder in ("aligned_study", "direction_free"):
        for name, subset in (("AAEC", None), ("AbstRCT", "test")):
            r = compare(name, root / folder, root / "aligned_study", source, subset)
            rule = "directed" if folder == "aligned_study" else "direction_free"
            for arm, _ in OURS:
                v = r["arms"][arm][rule]
                result.setdefault(rule, {}).setdefault(arm, []).extend([r["aci"], r["acc"], v["ari"], v["arc"]])
    return result


def end_to_end(result):
    head = lambda text: f"\\multicolumn{{10}}{{@{{}}l}}{{\\emph{{{text}}}}}\\\\\n"
    body = (" & & \\multicolumn{4}{c}{AAE} & \\multicolumn{4}{c}{AbstRCT}\\\\\n"
            "\\cmidrule(lr){3-6}\\cmidrule(l){7-10}\nSystem & Size & ACI & ACC & ARI & ARC & ACI & ACC & ARI & ARC\\\\\n\\midrule\n"
            + head("Direction counts. On AAE, published systems read whole essays; ours read paragraphs")
            + published(DIRECTED, 8) + ours(result["directed"], 8)
            + "\\midrule\n" + head("Direction ignored; AAE paragraphs")
            + published(UNDIRECTED, 8) + ours(result["direction_free"], 8)
            + "\\midrule\n" + head("AAE paragraphs, with claim stance scored as further relations \\citep{eger_neural_2017}; not comparable with ours")
            + published(STANCE, 8))
    caption = ("End-to-end argument mining from plain text: published systems from 2022--2026 and our linkers. Micro F1 for finding "
               "components (ACI), also typing them (ACC), finding links (ARI) and also labeling them (ARC). Size is the number of "
               "pretrained parameters in millions, as reported; --: none, or not reported. AbstRCT is the neoplasm test set. "
               "\\textsuperscript{a}Size of the original UniASA; the paper does not state it.")
    return wrap(body, caption, "tab:published", "@{}lrrrrrrrrr@{}", "footnotesize", 4, "*")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results"))
    parser.add_argument("--source", type=Path, help="word-level corpus files; recompute our scores instead of reading them")
    parser.add_argument("--paper", type=Path, help="update the generated blocks of this .tex file instead of printing")
    args = parser.parse_args()
    saved = args.root / "direction_free/end_to_end.json"
    if args.source:
        saved.write_text(json.dumps(our_scores(args.root, args.source), indent=1) + "\n")
    parts = dict(published=end_to_end(json.loads(saved.read_text())))
    if args.paper is None:
        print("\n".join(parts.values()))
        return
    paper = args.paper.read_text()
    for name, text in parts.items():
        start, end = f"% BEGIN generated {name}\n", f"% END generated {name}\n"
        paper, found = re.subn(re.escape(start) + ".*?" + re.escape(end), lambda _: start + text + end, paper, flags=re.S)
        if found != 1:
            raise ValueError(f"Expected one generated block for {name} in {args.paper}, found {found}")
    args.paper.write_text(paper)


if __name__ == "__main__":
    main()
