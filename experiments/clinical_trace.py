"""Trace clinical span scores from TANL word selection to four-beam linker inputs."""
import argparse
import ast
import json
import os
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.audit_extractors import sha256


def word_scores(folder, tokenizer, audit):
    from arguments import DataTrainingArguments
    from datasets_classes import load_dataset
    from transformers import T5ForConditionalGeneration, T5TokenizerFast

    manifest = audit["AbstRCT_punctuation"]
    selected = manifest["selected"]
    model = T5ForConditionalGeneration.from_pretrained(
        folder / selected, local_files_only=True).eval().cuda()
    tok = T5TokenizerFast(tokenizer_file=str(tokenizer), model_max_length=1024)
    report = {}
    with TemporaryDirectory() as tmp, open(os.devnull, "w") as quiet:
        local = Path(tmp, "abstrct")
        local.mkdir()
        args = DataTrainingArguments(datasets="abstrct", data_dir=tmp, num_beams=8,
                                     max_seq_length=1024, max_output_seq_length=1024,
                                     max_seq_length_eval=1024, max_output_seq_length_eval=1024)
        for split in ("dev", "test"):
            source = folder.parents[1] / "data" / "abstrct" / f"abstrct_{split}.json"
            if sha256(source) != manifest["splits"][split]["extractor_sha256"]:
                raise ValueError(f"Changed clinical {split} source")
            (local / source.name).symlink_to(source.resolve())
            rows = json.loads(source.read_text())
            ds = load_dataset("abstrct", args, tok, split, 1024, 1024, seed=3,
                              shuffle=False, is_eval=True)
            report[split] = {}
            for beams in (8, 4):
                args.num_beams = beams
                counts = []
                with redirect_stdout(quiet), torch.no_grad():
                    for example, decoded in ds.generate_output_sentences(
                            args, model, torch.device("cuda:0"), manifest["dev_batch"]):
                        if example.tokens != rows[len(counts)]["tokens"]:
                            raise ValueError(f"Changed word order: {split}/{example.id}")
                        result = ds.evaluate_example(example, decoded, model, tok)
                        counts.append([[result[name + suffix] for name in
                                        ("gt_components", "predicted_components", "correct_components")]
                                       for suffix in ("_no_type", "")])
                if len(counts) != len(rows):
                    raise ValueError(f"Incomplete {split} generation")
                gold, predicted, hits = np.sum(counts, axis=0).T
                scores = 2 * hits / (gold + predicted)
                if split == "dev" and beams == 8:
                    np.testing.assert_allclose(scores, manifest["retained"][selected]["replayed"])
                report[split][str(beams)] = dict(f1=scores.tolist(), counts=counts)
                print(split, beams, gold, predicted, hits, scores, flush=True)
    return report


def gold_suffixes(raw, linker):
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

    byte_values = {char: value for value, char in bytes_to_unicode().items()}
    pieces = linker["para_text"].split()
    tokens = raw["tokens"]
    spans = ast.literal_eval(linker["adu_spans"])

    def surface(parts):
        text = bytes(byte_values[c] for c in "".join(parts)).decode("utf-8")
        return "".join(text.split())

    if (str(raw["id"]) != str(linker["essay_id"]) or surface(pieces) != "".join(tokens)
            or len(spans) != len(raw["components"])):
        raise ValueError(f"Different clinical source or component inventory: {raw['id']}")
    suffixes = []
    for component, (lo, hi) in zip(raw["components"], spans):
        start, end = component["start"], component["end"] + 1
        if surface(pieces[:lo]) != "".join(tokens[:start]):
            raise ValueError(f"Different component start: {raw['id']}/{lo}")
        word_span = "".join(tokens[start:end])
        linker_span = surface(pieces[lo:hi + 1])
        suffix = linker_span[len(word_span):]
        if not linker_span.startswith(word_span) or suffix not in ("", ".", ",", ";", ")"):
            raise ValueError(f"Unexpected clinical boundary difference: {raw['id']}/{hi}")
        suffixes.append(suffix)
    return suffixes


def bridge(ranges, records, suffixes):
    from pipeline.helpers import _char_span_to_token_range

    if not len(ranges) == len(records) == len(suffixes):
        raise ValueError("Missing clinical records")
    counts = []
    for (gold, predictions), (_, text, chars, offsets, _), tails in zip(ranges, records, suffixes):
        if not len(gold) == len(chars) == len(tails):
            raise ValueError("Missing clinical gold endpoints")
        # Keep the linker's four-beam predictions and tokenizer; change only the gold end.
        projected = set()
        for (start, end), tail in zip(chars, tails):
            if not text[start:end].endswith(tail):
                raise ValueError("Gold suffix not found at the annotated source position")
            right = start + len(text[start:end - len(tail)].rstrip())
            bounds = _char_span_to_token_range(offsets, start, right)
            if bounds is None or bounds in projected:
                raise ValueError("Missing or collapsed projected word span")
            projected.add(bounds)
        predicted = set(map(tuple, predictions))
        counts.append([len(gold), len(predicted), len(predicted.intersection(map(tuple, gold))),
                       len(predicted & projected)])
    return counts


def linker_scores(root, folder, tokenizer, manifest, primary, selection):
    from transformers import PreTrainedTokenizerFast, T5ForConditionalGeneration

    from experiments.analyze_discourse_study import diagnostic
    from experiments.audit_endpoints import MODES, audit_spans
    from experiments.discourse_study import extract, study
    from experiments.distance_control import SEEDS, fit_distance

    torch.backends.cuda.matmul.allow_tf32 = True
    tok = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer), eos_token="</s>",
                                 unk_token="<unk>", pad_token="<pad>")
    suffixes, documents = {}, {}
    for split in ("train", "dev", "test"):
        data = Path("data/AbstRCT/cleaned_data", f"data.{split}.json")
        source = folder.parents[1] / "data" / "abstrct" / f"abstrct_{split}.json"
        record = manifest["splits"][split]
        if sha256(data) != record["linker_sha256"] or sha256(source) != record["extractor_sha256"]:
            raise ValueError(f"Different clinical {split} files")
        if split == "train":
            continue
        rows = json.loads(data.read_text())
        raw = json.loads(source.read_text())
        documents[split] = [str(row["essay_id"]) for row in rows]
        if len(rows) != len(raw) or len(rows) != record["documents"]:
            raise ValueError(f"Incomplete {split} inputs")
        suffixes[split] = [gold_suffixes(x, y) for x, y in zip(raw, rows)]
        for beam in ("4", "8"):
            word = selection[split][beam]
            values = np.asarray(word["counts"])
            np.testing.assert_array_equal(values[:, 0, 0], list(map(len, suffixes[split])))
            g, p, hits = values.sum(0).T
            np.testing.assert_allclose(2 * hits / (g + p), word["f1"])
    selected = manifest["selected"]
    np.testing.assert_allclose(selection["dev"]["8"]["f1"], manifest["retained"][selected]["replayed"])
    if documents["test"] != primary["documents"]:
        raise ValueError("Clinical test order changed")
    report = dict(selection=selection, gold_suffixes={
        split: dict(Counter(s for row in tails for s in row)) for split, tails in suffixes.items()
    }, episodes={})
    for key in (selected, "episode1/checkpoint-176"):
        component = folder / key
        model = T5ForConditionalGeneration.from_pretrained(
            component, local_files_only=True).eval().cuda().bfloat16()
        episode = {"weights_sha256": sha256(component / "pytorch_model.bin")}
        splits = {}
        for split in ("dev", "test"):
            ranges, records = [], []
            items = extract("AbstRCT", split, model, tok, 16, 1024, span_ranges=ranges,
                            endpoint_records=records, preserve_punctuation=True)
            splits[split] = items
            diagnostics = None
            if key == selected and split == "test":
                diagnostics = json.loads((root / "AbstRCT_punctuation/diagnostics.json").read_text())
            metrics, _ = audit_spans(dict(primary, documents=documents[split]), diagnostics,
                                     items, ranges, records)
            metrics.pop("examples")
            counts = bridge(ranges, records, suffixes[split])
            g, p, exact, projected = np.sum(counts, axis=0)
            np.testing.assert_array_equal([g, p, exact], [metrics["gold"], metrics["predicted"],
                                                         metrics["rules"]["exact_token"]["matches"]])
            metrics.update(bridge_counts=counts, projected_word_f1=200 * projected / (g + p))
            episode[split] = metrics
            print(key, split, g, p, exact, projected, metrics["rules"], flush=True)
        if key != selected:
            train = extract("AbstRCT", "train", model, tok, 16, 1024, preserve_punctuation=True)
            dev, test = splits["dev"], splits["test"]
            with TemporaryDirectory() as tmp:
                args = argparse.Namespace(dataset="AbstRCT", component=component, limit=1024,
                                          epochs=primary["epochs"], modes=MODES, seeds=SEEDS,
                                          output=Path(tmp), preserve_punctuation=True)
                study(args, train, dev, test)
                fitted = json.loads((args.output / "summary.json").read_text())
                diagnostics = diagnostic(fitted, args.output, test, ranges)
            if diagnostics["span_fingerprint"] != episode["test"]["span_fingerprint"]:
                raise ValueError("Episode 1 predictions changed")
            distance = fit_distance(fitted, diagnostics, train, dev, test)
            episode["runs"] = {**fitted["runs"], **distance["runs"]}
            episode["contrasts"] = distance["summary"]["contrasts"]
        del model
        report["episodes"][key] = episode
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--word-scores", type=Path,
                        help="Run the linker stage with the saved TANL stage output")
    args = parser.parse_args()
    audit = json.loads((args.root / "extractor_audit.json").read_text())
    manifest = audit["AbstRCT_punctuation"]
    primary = json.loads((args.root / "AbstRCT_punctuation/summary.json").read_text())
    folder = Path(primary["component"]).parents[1]
    if (folder / manifest["selected"] != Path(primary["component"]) or
            sha256(Path(primary["component"], "pytorch_model.bin")) != manifest["weights_sha256"] or
            sha256(args.tokenizer) != audit["tokenizer_sha256"]):
        raise ValueError("Expected the audited clinical extractor and tokenizer")
    if args.word_scores is None:
        report = word_scores(folder, args.tokenizer, audit)
    else:
        report = linker_scores(args.root, folder, args.tokenizer, manifest, primary,
                               json.loads(args.word_scores.read_text()))
    args.output.write_text(json.dumps(report) + "\n")


if __name__ == "__main__":
    main()
