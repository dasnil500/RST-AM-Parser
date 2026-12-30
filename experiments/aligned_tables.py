"""Generate the paper's result tables and figure from the saved reports."""
import argparse
import json
import re
from pathlib import Path

NAMES = dict(none="None", edu="EDU text", uniform="Uniform", placement="Placement", distance="Distance",
             relabel="Relabel", full="Graph", direct_distance="Pair distance", direct="Pair RST")
CORPORA = (("AAEC", "AAE"), ("AbstRCT", "AbstRCT"), ("micro", "Microtexts"))
SHOWN = ("full-edu", "full-distance", "full-relabel", "direct-edu", "direct-direct_distance")
ALL = ("full-distance", "direct-direct_distance", "full-edu", "full-uniform", "full-placement", "full-relabel",
       "relabel-edu", "placement-edu", "direct-edu", "distance-edu", "edu-none")
UNIT, LOW = 8.8, -4


def signed(value, places=1):
    text = f"{value:+.{places}f}"
    return "0." + "0" * places if float(text) == 0 else text


def gap(c, places=1):
    return f"${signed(c['delta'], places)}$ $[{c['ci'][0]:.{places}f}, {c['ci'][1]:.{places}f}]$"


def label(key):
    return " $-$ ".join(NAMES[a] for a in key.split("-"))


def view(name):
    return f"{name}-gold" if name == "micro" else f"{name}-predicted"


def wrap(body, caption, tag, columns, size="footnotesize", sep=4, star="", place="t"):
    return (f"\\begin{{table{star}}}[{place}]\n\\centering\n\\{size}\n\\setlength{{\\tabcolsep}}{{{sep}pt}}\n"
            f"\\begin{{tabular}}{{{columns}}}\n\\toprule\n{body}\\bottomrule\n\\end{{tabular}}\n"
            f"\\caption{{{caption}}}\n\\label{{{tag}}}\n\\end{{table{star}}}\n")


def forest(report):
    x = lambda v: (v - LOW) * UNIT
    rows = {k: y for k, y in zip(SHOWN, (66, 56, 46, 32, 22))}
    lines = ["\\begin{figure*}[t]\n\\centering\n\\footnotesize\n\\setlength{\\unitlength}{0.98pt}",
             "\\begin{picture}(462,88)"]
    for key, y in rows.items():
        lines.append(f"\\put(0,{y}){{\\makebox(0,0)[l]{{{label(key)}}}}}")
    for i, (name, title) in enumerate(CORPORA):
        left = 104 + 121 * i
        lines.append(f"\\put({left},0){{\\begin{{picture}}(115,88)")
        lines.append(f"\\put(57,82){{\\makebox(0,0){{\\textbf{{{title}}}}}}}")
        lines.append(f"{{\\color{{black!45}}\\put({x(0):.1f},12){{\\line(0,1){{62}}}}}}")
        lines.append(f"\\put(0,12){{\\line(1,0){{{x(9):.1f}}}}}")
        for tick in range(-4, 9, 2):
            lines.append(f"\\put({x(tick):.1f},10){{\\line(0,1){{2}}}}")
            lines.append(f"\\put({x(tick):.1f},4){{\\makebox(0,0){{\\scriptsize ${tick}$}}}}")
        for key, y in rows.items():
            c = report[view(name)]["metrics"]["ap"]["contrasts"][key]
            lo, hi = x(c["ci"][0]), x(c["ci"][1])
            assert 0 <= lo and hi <= x(9)
            color = "discourseBlue" if key.startswith("direct") else "discourseRust"
            lines.append(f"{{\\color{{{color}}}\\put({lo:.1f},{y}){{\\rule[-0.4pt]{{{hi - lo:.1f}\\unitlength}}{{0.8pt}}}}"
                         f"\\put({x(c['delta']):.1f},{y}){{\\makebox(0,0){{\\rule{{3.6pt}}{{3.6pt}}}}}}}}")
        lines.append("\\end{picture}}")
    lines.append("\\end{picture}")
    lines.append("\\caption{Differences in AP with 95\\% intervals over documents and linker seeds. AAE and AbstRCT use "
                 "predicted components and parsed trees; the microtexts use gold components and gold trees. "
                 "Graph $-$ Distance and Pair RST $-$ Pair distance are the primary comparisons.}")
    lines.append("\\label{fig:contrasts}\n\\end{figure*}\n")
    # Inside a picture, a line break after a colored group is a space that shifts everything after it.
    end = lines.index("\\end{picture}")
    return "%\n".join(lines[:end]) + "%\n" + "\n".join(lines[end:])


def scores(report):
    views = ("AAEC-predicted", "AAEC-gold", "AbstRCT-predicted", "AbstRCT-gold", "micro-gold")
    body = ("& \\multicolumn{2}{c}{AAE} & \\multicolumn{2}{c}{AbstRCT} & Micro.\\\\\n\\cmidrule(lr){2-3}"
            "\\cmidrule(lr){4-5}\nArm & Pred. & Gold & Pred. & Gold & Gold\\\\\n\\midrule\n")
    top = {v: max(round(m, 1) for m in report[v]["metrics"]["ap"]["mean"].values()) for v in views}
    for arm, name in NAMES.items():
        cells = []
        for v in views:
            value = f"{report[v]['metrics']['ap']['mean'][arm]:.1f}"
            cells.append(f"\\textbf{{{value}}}" if float(value) == top[v] else value)
        body += ("\\midrule\n" if arm == "direct_distance" else "") + f"{name} & " + " & ".join(cells) + "\\\\\n"
    return wrap(body, "Mean test AP over 30 fits with predicted or gold components. The microtexts have gold "
                "trees. Best means are in bold.", "tab:scores", "@{}lrrrrr@{}", sep=5)


def checks(signal):
    trees, planted = signal["trees"], signal["planted"]
    row = lambda key: " & ".join(f"{trees[n]['gold'][key][0]:.1f}" for n, _ in CORPORA)
    share = lambda arm: " & ".join(f"{100 * planted[n]['share_of_gap'][arm]:.0f}\\%" for n in ("AAEC", "AbstRCT")) + " & --"
    body = ("& AAE & AbstRCT & Micro.\\\\\n\\midrule\n\\multicolumn{4}{@{}l}{\\emph{Test AP without text}}\\\\\n"
            f"Tree features & {row('tree')}\\\\\nDistance features & {row('distance')}\\\\\n\\midrule\n"
            "\\multicolumn{4}{@{}l}{\\emph{Planted links: share of possible gain}}\\\\\n"
            f"Graph & {share('full')}\\\\\nPair RST & {share('direct')}\\\\\n")
    return wrap(body, "Signal checks. Top: boosted trees on gold components, using Pair RST or Pair distance "
                "features only. Bottom: development gain from planted gold links, relative to EDU text and to the "
                "most that the predicted components allow.", "tab:signal", "@{}lrrr@{}", sep=7)


def attacks(report):
    body = "& Links & EDU & Pair dist. & Pair RST & Difference\\\\\n\\midrule\n"
    for name, title in CORPORA:
        a = report[view(name)]["attacks"]
        ap = a["metrics"]["ap"]
        body += (f"{title} & {a['links']} & " + " & ".join(f"{ap['mean'][m]:.1f}" for m in ("edu", "direct_distance", "direct"))
                 + f" & {gap(ap['contrasts']['direct-direct_distance'])}\\\\\n")
    return wrap(body, "Exploratory: AP on attack links only (on AbstRCT, attack and partial attack), with the same "
                "components as Figure~\\ref{fig:contrasts}. The difference is Pair RST $-$ Pair distance.",
                "tab:attacks", "@{}lrrrrr@{}", "scriptsize", 3)


def appendix(report, first):
    out = []
    body = "& \\multicolumn{3}{c}{AP} & \\multicolumn{3}{c}{F1}\\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\nContrast"
    body += "".join(f" & {t}" for _ in range(2) for _, t in CORPORA) + "\\\\\n\\midrule\n"
    for key in ALL:
        cells = [gap(report[view(n)]["metrics"][m]["contrasts"][key]) for m in ("ap", "f1") for n, _ in CORPORA]
        body += f"{label(key)} & " + " & ".join(cells) + "\\\\\n" + ("\\midrule\n" if key == ALL[1] else "")
    out.append(wrap(body, "All contrasts with 95\\% intervals over documents and linker seeds. The first two are "
                    "primary; the rest are unadjusted. F1 uses thresholds chosen on development data.",
                    "tab:contrasts", "@{}lrrrrrr@{}", "scriptsize", 3, "*"))
    body = "Arm" + "".join(f" & {t}" for _, t in CORPORA) + "\\\\\n\\midrule\n"
    for arm, name in NAMES.items():
        body += f"{name} & " + " & ".join(f"{report[view(n)]['metrics']['f1']['mean'][arm]:.1f}" for n, _ in CORPORA) + "\\\\\n"
    out.append(wrap(body, "Mean labeled-link F1, with the components used in Figure~\\ref{fig:contrasts}.", "tab:f1",
                    "@{}lrrr@{}", sep=6, place="!ht"))
    body = "Corpus & Documents & + seeds & + extractors & By extractor\\\\\n"
    for key in ALL[:2]:
        body += f"\\midrule\n\\multicolumn{{5}}{{@{{}}l}}{{\\emph{{{label(key)}}}}}\\\\\n"
        for name, title in CORPORA:
            c = report[view(name)]["metrics"]["ap"]["contrasts"][key]
            cells = [f"$[{c[k][0]:.1f}, {c[k][1]:.1f}]$" for k in ("ci_documents", "ci", "ci_extractors")]
            body += f"{title} & " + " & ".join(cells) + " & $" + "$, $".join(signed(v) for v in c["by_extractor"]) + "$\\\\\n"
    out.append(wrap(body, "Primary AP differences: 95\\% intervals that resample documents only, documents and seeds "
                    "(as reported), or also the three extractors.", "tab:intervals", "@{}lrrrr@{}", "scriptsize", .9, place="!ht"))
    body = "Corpus & First run & Final\\\\\n"
    for key in ALL[:2]:
        body += f"\\midrule\n\\multicolumn{{3}}{{@{{}}l}}{{\\emph{{{label(key)}}}}}\\\\\n"
        for name, title in CORPORA:
            body += f"{title} & " + " & ".join(
                gap(r[view(name)]["metrics"]["ap"]["contrasts"][key]) for r in (first, report)) + "\\\\\n"
    out.append(wrap(body, "Primary AP differences before and after correcting the training setup.", "tab:first",
                    "@{}lrr@{}", sep=5, place="!ht"))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--paper", type=Path, help="update the generated blocks of this .tex file instead of printing")
    args = parser.parse_args()
    report, first, signal = (json.loads((args.root / f"{n}.json").read_text())
                             for n in ("report", "first_run_report", "signal"))
    parts = dict(zip(("contrasts", "f1", "intervals", "first"), appendix(report, first)))
    parts.update(figure=forest(report), scores=scores(report), signal=checks(signal), attacks=attacks(report))
    if args.paper is None:
        print("\n".join(parts.values()))
        return
    paper = args.paper.read_text()
    for name, text in parts.items():
        block = f"% BEGIN generated {name}\n", f"% END generated {name}\n"
        pattern = re.escape(block[0]) + ".*?" + re.escape(block[1])
        paper, found = re.subn(pattern, lambda _: block[0] + text + block[1], paper, flags=re.S)
        if found != 1:
            raise ValueError(f"Expected one generated block for {name} in {args.paper}, found {found}")
    args.paper.write_text(paper)


if __name__ == "__main__":
    main()
