"""Replay primary test predictions once and change only the endpoint assignment."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast, T5ForConditionalGeneration

from discourse_graph.utils import decode_tanl_v2
from experiments.analyze_discourse_study import grouped
from experiments.discourse_presentation import BASELINES
from experiments.discourse_study import Linker, counts, extract, f1, predict_pairs
from experiments.distance_control import SEEDS, train_distance, with_distance
from experiments.summarize_discourse_study import summarize
from pipeline.helpers import (_BOUNDARY_PUNCT, _char_span_to_token_range,
                              _strip_boundary_punct, extract_component_spans_and_labels)


MODES = (*BASELINES, "full")
RULES = ("original", "exact_token", "exact_char", "punctuation", "relaxed")


def stripped_bounds(text, start, end):
    while start < end and text[start] in _BOUNDARY_PUNCT:
        start += 1
    while end > start and text[end - 1] in _BOUNDARY_PUNCT:
        end -= 1
    return (start, end) if start < end else None


def assignments(text, gold_chars, pred_chars, gold_tokens, pred_tokens, offsets):
    candidates = {rule: [] for rule in RULES if rule != "original"}
    for i, ((a, b), (lo, hi)) in enumerate(zip(pred_chars, pred_tokens)):
        core = stripped_bounds(text, a, b)
        for j, ((s, e), (left, right)) in enumerate(zip(gold_chars, gold_tokens)):
            tie = (abs(a - s) + abs(b - e), i, j)
            exact = (a, b) == (s, e)
            token = (lo, hi) == (left, right)
            punct = core is not None and core == stripped_bounds(text, s, e)
            if exact:
                candidates["exact_char"].append((0, *tie))
            if token:
                candidates["exact_token"].append((not exact, *tie))
            if exact or punct:
                candidates["punctuation"].append((not exact, *tie))
            if exact or token or punct:
                rank = 0 if exact else 1 if token else 2
            elif max(abs(lo - left), abs(hi - right)) <= 1 and max(a, s) < min(b, e):
                gold_text = text[offsets[left][0]:offsets[right][1]]
                pred_text = text[offsets[lo][0]:offsets[hi][1]]
                norm = _strip_boundary_punct(gold_text).lower()
                if not norm or norm not in (_strip_boundary_punct(text[a:b]).lower(),
                                             _strip_boundary_punct(pred_text).lower()):
                    continue
                rank = 3
            else:
                continue
            candidates["relaxed"].append((rank, *tie))

    mappings = {}
    for rule, pairs in candidates.items():
        mapping = [-1] * len(pred_chars)
        used = set()
        # Resolve all exact occurrences before allowing any weaker match.
        for _, _, i, j in sorted(pairs):
            if mapping[i] == -1 and j not in used:
                mapping[i] = j
                used.add(j)
        mappings[rule] = mapping
    return mappings


def mapped_predictions(text, decoded, offsets, preserve):
    components = [(label, phrase) for label, phrase in decode_tanl_v2(decoded)[0] if phrase.strip()]
    spans = extract_component_spans_and_labels(text, components, preserve_punctuation=preserve)
    if len(components) != len(spans):
        raise ValueError("Generated components and source alignments differ in length")
    mapped = []
    for (_, phrase), span in zip(components, spans):
        a, b = span["char_start"], span["char_end"]
        if a >= 0 and b > a:
            tokens = _char_span_to_token_range(offsets, a, b)
            if tokens is not None:
                mapped.append((phrase, (a, b), list(tokens)))
    return mapped, len(components) - len(mapped)


def audit_spans(data, diagnostics, items, ranges, records):
    if data["documents"] != [x[-1] for x in items] or not len(items) == len(ranges) == len(records):
        raise ValueError("Test order or length differs from the original study")
    signature = json.dumps([(bounds, item[2]) for bounds, item in zip(ranges, items)])
    fingerprint = hashlib.sha256(signature.encode()).hexdigest()
    if diagnostics is not None and fingerprint != diagnostics["span_fingerprint"]:
        raise ValueError("Test spans or original endpoint mapping differ from the saved run")
    mappings = {rule: [] for rule in RULES}
    matches, available, attack = Counter(), Counter(), Counter()
    errors, inside, outside, examples = Counter(), Counter(), Counter(), {}
    predicted = gold = dropped = reused = repeated = duplicates = 0
    for item, (gt, pt), record in zip(items, ranges, records):
        para, text, gc, offsets, decoded = record
        spans, lost = mapped_predictions(text, decoded, offsets, data.get("preserve_punctuation", False))
        pc = [bounds for _, bounds, _ in spans]
        projected = [tokens for _, _, tokens in spans]
        if projected != pt or len(gc) != len(gt):
            raise ValueError(f"Character and model token alignments disagree at {item[-1]}/{para}")
        unique = len(set(map(tuple, pt)))
        predicted += unique
        duplicates += len(pt) - unique
        gold += len(set(map(tuple, gt)))
        dropped += lost
        current = assignments(text, gc, pc, gt, pt, offsets)
        current["original"] = item[2]
        labels = item[0][1].numpy()
        for rule, mapping in current.items():
            mappings[rule].append(mapping)
            distinct = {j for j in mapping if j >= 0}
            matches[rule] += len(distinct)
            found = np.isin(np.arange(len(labels)), list(distinct))
            both = found[:, None] & found[None, :]
            available[rule] += int(((labels >= 0) & both).sum())
            attack[rule] += int(((labels == (2 if data["dataset"] == "AbstRCT" else 1)) & both).sum())
        reused += sum(j >= 0 for j in item[2]) - len(set(item[2]) - {-1})
        for i, (phrase, (a, b), _) in enumerate(spans):
            bare = _strip_boundary_punct(text[a:b]).lower()
            repeated += int(bool(bare) and text.lower().count(bare) > 1)
            j = item[2][i]
            if j < 0 or (pt[i] == gt[j] and pc[i] == gc[j]):
                continue
            s, e = gc[j]
            suffix = text[b:e]
            if a == s and b < e and not _strip_boundary_punct(suffix):
                reason = "missing suffix " + repr(suffix)
            elif current["punctuation"][i] == j:
                reason = "other boundary punctuation"
            else:
                reason = "not punctuation-equivalent at this location"
            if pt[i] == gt[j]:
                reason = "token-exact only: " + reason
            errors[reason] += 1
            tails = re.findall(r"\[\s*" + re.escape(phrase) + r"\s*\|[^\]]*\](.{0,8})", decoded)
            if suffix and phrase.endswith(suffix):
                inside[reason] += 1
            if len(tails) == 1 and suffix and tails[0].lstrip().startswith(suffix):
                outside[reason] += 1
            examples.setdefault(reason, dict(
                document=item[-1], paragraph=para, gold_chars=[s, e], mapped_chars=[a, b],
                gold_tokens=gt[j], mapped_tokens=pt[i], gold_end=text[s:e][-36:],
                generated_end=phrase[-36:], mapped_end=text[a:b][-36:],
                after_bracket=tails[0] if len(tails) == 1 else None,
                same_gold={rule: mapping[i] == j for rule, mapping in current.items()}))

    links = sum(int((x[0][1] >= 0).sum()) for x in items)
    gold_attacks = sum(int((x[0][1] == (2 if data["dataset"] == "AbstRCT" else 1)).sum()) for x in items)
    if diagnostics is not None:
        np.testing.assert_array_equal([matches["exact_token"], predicted, gold], diagnostics["span_counts"])
        np.testing.assert_allclose(200 * matches["original"] / (predicted + gold), diagnostics["aligned_span_f1"])
        if ([links, available["original"]] != diagnostics["coverage"]["all"] or
                gold_attacks != diagnostics["coverage"]["attack"][0]):
            raise ValueError("Original coverage not reproduced")
    report = dict(span_fingerprint=fingerprint, documents=len(set(data["documents"])), inputs=len(items), gold=gold,
                  predicted=predicted, dropped_before_linking=dropped, gold_links=links,
                  gold_attacks=gold_attacks, reused_gold=reused,
                  repeated_source_strings=repeated, duplicate_token_ranges=duplicates,
                  original_boundary_differences=dict(errors), suffix_inside_bracket=dict(inside),
                  suffix_after_bracket=dict(outside), examples=examples, rules={})
    for rule in RULES:
        report["rules"][rule] = dict(
            matches=matches[rule], span_f1=200 * matches[rule] / (predicted + gold),
            covered=available[rule], coverage_pct=100 * available[rule] / links,
            attacks_covered=attack[rule],
            changed_assignments=sum(a != b for old, new in zip(mappings["original"], mappings[rule])
                                    for a, b in zip(old, new)))
    return report, mappings


def restore_distance(folder, data, report, train, dev, test, output):
    saved = json.loads((folder.parent / f"{data['dataset']}_distance.json").read_text())
    if saved["span_fingerprint"] != report["span_fingerprint"]:
        raise ValueError("Distance used different test spans or assignments")
    fitted, profile, pairs = train_distance(data, train, dev, test, output)
    np.testing.assert_array_equal(profile.numpy(), saved["channel_means"])
    np.testing.assert_array_equal(pairs.numpy(), saved["train_pairs"])
    for seed in SEEDS:
        fit = fitted["runs"][f"full-{seed}"]
        original = saved["runs"][f"distance-{seed}"]
        if fit["epoch"] != original["epoch"] or fit["threshold"] != original["threshold"]:
            raise ValueError(f"Failed to recover Distance selection for {folder}/{seed}")
        for field in ("dev", "strict", "oracle"):
            np.testing.assert_allclose(fit[field], original[field])
        np.testing.assert_array_equal(fit["strict_counts"], original["strict_counts"])
    return output, saved["runs"], with_distance(test, profile)


def rescore(folder, data, items, report, mappings, distance=None):
    classes = 3 if data["dataset"] == "AbstRCT" else 2
    runs = {rule: {} for rule in RULES}
    modes = (*MODES, "distance") if distance is not None else MODES
    for mode in modes:
        directory, fits, inputs = distance if mode == "distance" else (folder, data["runs"], items)
        architecture = "full" if mode == "distance" else mode
        head = Linker(architecture, items[0][3].size(-1), items[0][4].size(0), classes).cuda()
        for seed in SEEDS:
            key = f"{mode}-{seed}"
            run = fits[key]
            head.load_state_dict(torch.load(directory / f"{architecture}-{seed}.pt", map_location="cpu"))
            pairs = list(predict_pairs(head, inputs, 1))
            for rule, mapping in mappings.items():
                values = np.stack([counts(x[0][1].numpy(), m, p, t, [run["threshold"]])[0]
                                   for x, m, (p, t) in zip(items, mapping, pairs)])
                cols = 4 if rule == "original" else 2
                np.testing.assert_array_equal(values[:, :cols], np.asarray(run["strict_counts"])[:, :cols],
                                              err_msg=f"{folder}/{key}/{rule}")
                total = values.sum(0)
                if total[0] != report["gold_links"] or total[2] > report["rules"][rule]["covered"]:
                    raise ValueError(f"Inconsistent link denominator or coverage: {key}/{rule}")
                runs[rule][key] = dict(run, strict_counts=values, strict=f1(total))
    docs, inverse = np.unique(data["documents"], return_inverse=True)
    evidence = {}
    for rule, results in runs.items():
        summary = summarize(dict(data, runs=results), modes=modes)
        report["rules"][rule].update(
            arc={m: summary["modes"][m]["strict_mean"][1] for m in modes},
            full_minus={m: summary["contrasts"][f"full-{m}"] for m in modes if m != "full"})
        evidence[rule] = {key: grouped(run["strict_counts"], inverse, len(docs)).tolist()
                          for key, run in results.items()}
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--distance", action="store_true", help="Reconstruct and verify the Distance heads")
    parser.add_argument("--counts", type=Path, help="Write paired document counts without source text or IDs")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    tok = PreTrainedTokenizerFast(tokenizer_file=str(args.tokenizer), eos_token="</s>",
                                 unk_token="<unk>", pad_token="<pad>")
    reports, evidence = {}, {}
    for folder in args.runs:
        data = json.loads((folder / "summary.json").read_text())
        diagnostics = json.loads((folder / "diagnostics.json").read_text())
        dataset = data["dataset"]
        if dataset in reports or data.get("feature_encoder"):
            parser.error("Supply one primary run per dataset, not feature swaps")
        model = T5ForConditionalGeneration.from_pretrained(data["component"]).eval().cuda().bfloat16()
        ranges, records = [], []
        batch_size = {"AAEC": 48, "AAEC_v2": 32, "AbstRCT": 16}[dataset]
        items = extract(dataset, "test", model, tok, batch_size, data["limit"], span_ranges=ranges,
                        preserve_punctuation=data.get("preserve_punctuation", False),
                        endpoint_records=records)
        report, mappings = audit_spans(data, diagnostics, items, ranges, records)
        with TemporaryDirectory() as tmp:
            distance = None
            if args.distance:
                train, dev = [extract(dataset, split, model, tok, batch_size, data["limit"],
                                      preserve_punctuation=data.get("preserve_punctuation", False))
                              for split in ("train", "dev")]
                distance = restore_distance(folder, data, report, train, dev, items, Path(tmp))
                del train, dev
            del model
            evidence[dataset] = rescore(folder, data, items, report, mappings, distance)
        reports[dataset] = report
        print(dataset, "verified all per-input counts:", report["rules"]["exact_token"]["arc"], flush=True)
    args.output.write_text(json.dumps(reports, indent=2) + "\n")
    if args.counts:
        args.counts.write_text(json.dumps(evidence) + "\n")


if __name__ == "__main__":
    main()
