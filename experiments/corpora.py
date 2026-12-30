"""Load AAE, AbstRCT and the microtexts with one word-level convention for spans, EDUs and RST trees."""
import json
import re
import subprocess
from difflib import SequenceMatcher
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

RELATIONS = ("Attribution", "Background", "Cause", "Comparison", "Condition", "Contrast",
             "Elaboration", "Enablement", "Evaluation", "Explanation", "Joint", "Manner-Means",
             "Same-Unit", "Summary", "Temporal", "TextualOrganization", "Topic-Change", "Topic-Comment")
# Association, Cause and Expansion, as in the original graph construction.
FAMILIES = ([5, 10, 14, 15, 16], [2, 9], [1, 6, 8, 13, 17])
KEPT = {RELATIONS[i] for family in FAMILIES for i in family}
NN, NS, SN = 0, 1, 2
LABELS = {"supports": 0, "attacks": 1, "Support": 0, "Partial-Attack": 1, "Attack": 2}
TYPES = {"AAEC": ("Premise", "Claim", "MajorClaim"), "AAEC_essay": ("Premise", "Claim", "MajorClaim"),
         "AbstRCT": ("Major Claim", "Claim", "Evidence")}
GOLD_RST = {
    "antithesis": "Contrast", "background": "Background", "cause": "Cause", "circumstance": "Background",
    "concession": "Contrast", "condition": "Condition", "conjunction": "Joint", "contrast": "Contrast",
    "disjunction": "Joint", "e-elaboration": "Elaboration", "elaboration": "Elaboration",
    "enablement": "Enablement", "evaluation-n": "Evaluation", "evaluation-s": "Evaluation",
    "evidence": "Explanation", "interpretation": "Evaluation", "joint": "Joint", "justify": "Explanation",
    "list": "Joint", "means": "Manner-Means", "motivation": "Explanation", "otherwise": "Condition",
    "preparation": "Background", "purpose": "Enablement", "reason": "Explanation",
    "restatement": "Summary", "restatement-mn": "Summary", "result": "Cause", "sameunit": "Same-Unit",
    "sequence": "Temporal", "solutionhood": "Topic-Comment", "summary": "Summary",
    "unconditional": "Condition", "unless": "Condition",
}


def words_of(text):
    return re.findall(r"\w+|[^\w\s]", text)


def merge_siblings(texts, nodes):
    """Repeatedly join sibling leaves whose relation is outside the three families."""
    texts, nodes = list(texts), list(nodes)
    while True:
        for k, (a, b, c, d, _, name, _) in enumerate(nodes):
            if b - a == 1 and d - c == 1 and name not in KEPT:
                break
        else:
            return texts, nodes
        del nodes[k]
        texts[a:c + 1] = [texts[a] + " " + texts[c]]
        # Half-open ends move at c + 1, starts at c.
        nodes = [tuple(v - (v > c) if i % 2 else v - (v >= c) for i, v in enumerate(node[:4])) + node[4:]
                 for node in nodes]


def parsed_tree(parse):
    """Return EDU strings and binary nodes (left start, left end, right start, right end, nuclearity, name, probs)."""
    tokens, start, texts = parse["input_sentences"], 0, []
    for end in parse["all_segmentation_pred"]:
        texts.append("".join(tokens[start:end + 1]).replace("▁", " ").strip())
        start = end + 1
    if start < len(tokens):
        texts.append("".join(tokens[start:]).replace("▁", " ").strip())
    nodes = []
    spans = re.findall(r"\(([^,]+),([^)]+)\)", parse["all_tree_parsing_pred"][0])
    for sides, probs in zip(spans, parse["all_relation_logits"]):
        (a, lrole, lname, b), (c, rrole, rname, d) = (re.split("[:=]", side) for side in sides)
        nuclearity = {("Nucleus", "Nucleus"): NN, ("Nucleus", "Satellite"): NS,
                      ("Satellite", "Nucleus"): SN}[lrole, rrole]
        name = rname if nuclearity == NS else lname
        nodes.append((int(a) - 1, int(b), int(c) - 1, int(d), nuclearity, name, np.asarray(probs)))
    return texts, nodes


def edu_words(texts, words):
    """Map consecutive EDU strings to contiguous word ranges, ignoring case, spacing and punctuation."""
    def norm(text):
        return "".join(c for c in text.replace("\\n", " ") if c.isalnum()).lower()

    owner = [i for i, w in enumerate(words) for _ in norm(w)]
    target = "".join(map(norm, words))
    parts = list(map(norm, texts))
    source = "".join(parts)
    if source == target:
        place = list(range(len(source)))
    else:
        place, last = [None] * len(source), 0
        for i, j, n in SequenceMatcher(None, source, target, autojunk=False).get_matching_blocks():
            place[i:i + n] = range(j, j + n)
        for i, p in enumerate(place):
            last = place[i] = last if p is None else p
    starts, at = [0], 0
    for part in parts[:-1]:
        at += len(part)
        w = owner[place[at]] if at < len(place) else len(words) - 1
        starts.append(max(w, starts[-1]))
    ends = starts[1:] + [len(words)]
    return [(s, max(e, s + 1)) for s, e in zip(starts, ends)], source == target


def tree(texts, nodes, words):
    if len(nodes) != len(texts) - 1:
        raise ValueError("Expected a binary tree over the EDUs")
    edus, exact = edu_words(texts, words)
    return {"edus": edus, "nodes": nodes, "exact": exact}


def from_parse(parse, words):
    texts, nodes = parsed_tree(parse)
    return {"raw": tree(texts, nodes, words), "merged": tree(*merge_siblings(texts, nodes), words)}


def links(relations):
    return [(r["head"], r["tail"], LABELS[r["type"]]) for r in relations]


def essays(split, source):
    raw = {r["id"]: r for r in json.loads((source / f"aaec_para/aaec_para_{split}.json").read_text())}
    rows = json.loads(Path(f"data/AAEC/cleaned_data/data.{split}.json").read_text())
    parses = json.loads(Path(f"data/AAEC/aaec_RST_logits_{split}.json").read_text())
    byte = {c: b for b, c in bytes_to_unicode().items()}
    docs = []
    for row, parse in zip(rows, parses):
        key = f"essay{int(row['essay_id']):03d}_{row['para_id']}"
        x = raw.pop(key, None)
        if x is None:
            text = bytes(byte[c] for c in "".join(row["para_text"].split())).decode("utf-8")
            x = {"tokens": words_of(text), "components": [], "relations": []}
        elif words_of(x["paragraph"]) != x["tokens"]:
            raise ValueError(f"Word tokenization differs from the extractor's: {key}")
        docs.append(dict(id=key, group=str(row["essay_id"]), words=x["tokens"], cached=row["EDU_graph"],
                         components=[(c["start"], c["end"] + 1, c["type"]) for c in x["components"]],
                         links=links(x["relations"]), **from_parse(parse, x["tokens"])))
    if raw or len(rows) != len(parses):
        raise ValueError(f"Unmatched AAE {split} paragraphs")
    return docs


def join_forest(trees, starts):
    """Concatenate paragraph trees. EDUs in different paragraphs share no ancestor."""
    edus, nodes = [], []
    for part, start in zip(trees, starts):
        at = len(edus)
        nodes += [tuple(v + at for v in node[:4]) + node[4:] for node in part["nodes"]]
        edus += [(a + start, b + start) for a, b in part["edus"]]
    return {"edus": edus, "nodes": nodes}


def whole_essays(split, source):
    """The same essays with all paragraphs joined, as in essay-level evaluations."""
    groups = {}
    for doc in essays(split, source):
        groups.setdefault(doc["group"], []).append(doc)
    docs = []
    for key, parts in groups.items():
        words, components, found, starts = [], [], [], []
        for part in parts:
            start, first = len(words), len(components)
            starts.append(start)
            words += part["words"]
            components += [(a + start, b + start, kind) for a, b, kind in part["components"]]
            found += [(h + first, t + first, label) for h, t, label in part["links"]]
        docs.append(dict(id=key, group=key, words=words, components=components, links=found,
                         raw=join_forest([p["raw"] for p in parts], starts),
                         merged=join_forest([p["merged"] for p in parts], starts)))
    return docs


def abstracts(split, source):
    """Test is the union of the neoplasm, glaucoma and mixed sets without repeated abstracts."""
    docs, seen = [], set()
    parts = [(split, split)] if split != "test" else [("test", "test"), ("test_glaucoma", "glaucoma"),
                                                      ("test_mixed", "mixed")]
    for name, parsed in parts:
        rows = json.loads((source / f"abstrct/abstrct_{name}.json").read_text())
        path = Path(f"data/AbstRCT/abstrct_RST_logits_{parsed}.json")
        # The two extra test parses are only kept in the repository history.
        text = path.read_text() if path.exists() else subprocess.run(
            ["git", "show", f"HEAD:{path}"], check=True, capture_output=True).stdout
        parses = json.loads(text)
        if len(rows) != len(parses):
            raise ValueError(f"Unmatched AbstRCT {name} abstracts")
        for x, parse in zip(rows, parses):
            if str(x["id"]) in seen:
                continue
            seen.add(str(x["id"]))
            names = {"MajorClaim": "Major Claim"}
            docs.append(dict(id=str(x["id"]), group=str(x["id"]), subset=parsed, words=x["tokens"],
                             components=[(c["start"], c["end"] + 1, names.get(c["type"], c["type"]))
                                         for c in x["components"]],
                             links=links(x["relations"]), **from_parse(parse, x["tokens"])))
    return docs


def gold_tree(path):
    """Binarize an rs3 analysis: attach satellites nearest first, and branch multinuclear nodes to the right."""
    root = ElementTree.parse(path).getroot()
    items = {x.get("id"): x for tag in ("segment", "group") for x in root.iter(tag)}
    order = {x.get("id"): i for i, x in enumerate(root.iter("segment"))}
    multi = {r.get("name") for r in root.iter("rel") if r.get("type") == "multinuc"} | {"sameunit"}
    children = {}
    for key, x in items.items():
        children.setdefault(x.get("parent"), []).append(key)
    nodes = []

    def join(left, right, nuclearity, name):
        if left[1] != right[0]:
            raise ValueError(f"Non-adjacent RST spans in {path}")
        nodes.append((*left, *right, nuclearity, GOLD_RST[name], np.eye(18)[RELATIONS.index(GOLD_RST[name])]))
        return left[0], right[1]

    def build(key):
        kids = children.get(key, [])
        inner = [k for k in kids if items[k].get("relname") == "span"
                 or (items[key].get("type") == "multinuc" and items[k].get("relname") in multi)]
        if key in order:
            span, inner = (order[key], order[key] + 1), []
        else:
            parts = sorted((build(k), items[k].get("relname")) for k in inner)
            span, name = parts[-1]
            for part, name in parts[-2::-1]:
                span = join(part, span, NN, name)
        satellites = [(build(k), items[k].get("relname")) for k in kids if k not in inner]
        while satellites:
            near = min(satellites, key=lambda s: (min(abs(s[0][0] - span[1]), abs(s[0][1] - span[0])), s[0]))
            satellites.remove(near)
            if near[0][0] >= span[1]:
                span = join(span, near[0], NS, near[1])
            else:
                span = join(near[0], span, SN, near[1])
        return span

    tops = [k for k in children[None]]
    if len(tops) != 1 or build(tops[0]) != (0, len(order)):
        raise ValueError(f"RST tree does not cover the text: {path}")
    return nodes


def microtexts(source):
    """Gold segments, argument links and RST trees. An undercut attacks the source of the undercut link."""
    docs = []
    for path in sorted((source / "corpus/arg").glob("*.xml")):
        root = ElementTree.parse(path).getroot()
        texts = [e.text.strip() for e in root.iter("edu")]
        ids = [e.get("id") for e in root.iter("edu")]
        edges = {e.get("id"): e for e in root.iter("edge")}
        up = {e.get("src"): e.get("trg") for e in edges.values() if e.get("type") == "seg"}
        members = {}
        for i, edu in enumerate(ids):
            unit = up[edu]
            members.setdefault(up.get(unit, unit), []).append(i)
        units = sorted(members, key=members.get)
        words, bounds = [], []
        for text in texts:
            bounds.append((len(words), len(words) + len(words_of(text))))
            words += words_of(text)
        found = []
        for e in edges.values():
            kind, target = e.get("type"), e.get("trg")
            if kind == "seg":
                continue
            # An added premise shares the target and the label of the link it completes.
            while kind == "add":
                kind, target = edges[target].get("type"), edges[target].get("trg")
            if target in edges:
                target = edges[target].get("src")
            found.append((units.index(e.get("src")), units.index(target), int(kind in ("reb", "und"))))
        nodes = gold_tree(source / "corpus/rst" / f"{path.stem}.rs3")
        merged, kept = merge_siblings(texts, nodes)
        docs.append(dict(
            id=path.stem, group=path.stem, words=words, links=found,
            components=[(bounds[members[u][0]][0], bounds[members[u][-1]][1], "ADU") for u in units],
            raw=tree(texts, nodes, words), merged=tree(merged, kept, words)))
    return docs


def load(name, split, source):
    return {"AAEC": essays, "AAEC_essay": whole_essays, "AbstRCT": abstracts}[name](split, source)


def pair_grid(nodes, n, values):
    """Spread one vector per tree node over the ordered EDU pairs whose lowest common ancestor it is."""
    grid = np.zeros((values.shape[1], n, n), dtype=np.float32)
    for (a, b, c, d, *_), value in zip(nodes, values):
        grid[:, a:b, c:d] = value[:, None, None]
        grid[:, c:d, a:b] = value[:, None, None]
    return grid


def family_weights(nodes):
    probs = np.array([node[6] for node in nodes]).reshape(len(nodes), 18)
    return np.stack([probs[:, family].sum(1) for family in FAMILIES], 1)


def symmetric_graph(nodes, n, order=None):
    """Three symmetric channels. `order` reassigns relation weights among nodes of the same tree."""
    weights = family_weights(nodes)
    graph = pair_grid(nodes, n, weights if order is None else weights[order])
    graph[0][np.diag_indices(n)] = 1
    return graph


def uniform_graph(n):
    graph = np.ones((3, n, n), dtype=np.float32)
    graph[:, range(n), range(n)] = [[1], [0], [0]]
    return graph


def pair_features(nodes, n):
    """All 18 relation probabilities, the row unit's nuclearity role and the height of the shared ancestor."""
    probs = np.array([node[6] for node in nodes]).reshape(len(nodes), 18)
    height = np.array([[np.log(node[3] - node[0])] for node in nodes]).reshape(len(nodes), 1)
    grid = np.zeros((22, n, n), dtype=np.float32)
    grid[:18], grid[21:] = pair_grid(nodes, n, probs), pair_grid(nodes, n, height)
    for a, b, c, d, nuclearity, *_ in nodes:
        left, right = {NN: (20, 20), NS: (18, 19), SN: (19, 18)}[nuclearity]
        grid[left, a:b, c:d] = 1
        grid[right, c:d, a:b] = 1
    return grid


def gap_means(grids, signed, limit=10):
    """Average pair values by EDU distance over training trees only."""
    total = count = 0
    size = 2 * limit + 1
    for grid in grids:
        n = grid.shape[-1]
        gap = np.clip(np.arange(n)[None] - np.arange(n)[:, None], -limit, limit)
        gap = (gap if signed else abs(gap)) + limit
        flat = gap.ravel()
        total = total + np.stack([np.bincount(flat, channel.ravel(), size) for channel in grid])
        count = count + np.bincount(flat, minlength=size)
    return total / np.maximum(count, 1), count


def by_gap(means, n, signed):
    limit = means.shape[1] // 2
    gap = np.clip(np.arange(n)[None] - np.arange(n)[:, None], -limit, limit)
    return means[:, (gap if signed else abs(gap)) + limit].astype(np.float32)
