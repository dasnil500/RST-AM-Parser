"""Refit matched AAE linkers for the two other retained native extractors."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from transformers import PreTrainedTokenizerFast, T5ForConditionalGeneration

from experiments.aae_stability import arc_samples, interval
from experiments.analyze_discourse_study import diagnostic, grouped
from experiments.audit_extractors import sha256
from experiments.discourse_study import extract, study
from experiments.distance_control import SEEDS, fit_distance
from experiments.summarize_discourse_study import summarize


MODES = ("full", "edu", "shuffled")


def refit(component, tokenizer, reference):
    model = T5ForConditionalGeneration.from_pretrained(
        component, local_files_only=True).eval().cuda().bfloat16()
    ranges = []
    train, dev, test = [
        extract("AAEC", split, model, tokenizer, 48, reference["limit"],
                span_ranges=ranges if split == "test" else None)
        for split in ("train", "dev", "test")
    ]
    del model
    if [item[-1] for item in test] != reference["documents"]:
        raise ValueError(f"Test order changed for {component}")
    with TemporaryDirectory() as tmp:
        args = argparse.Namespace(dataset="AAEC", component=component, limit=reference["limit"],
                                  epochs=reference["epochs"], modes=MODES, seeds=SEEDS, output=Path(tmp))
        study(args, train, dev, test)
        data = json.loads((args.output / "summary.json").read_text())
        diagnostics = diagnostic(data, args.output, test, ranges)
    distance = fit_distance(data, diagnostics, train, dev, test)
    return data, diagnostics, distance


def paired_changes(documents, episodes, selected):
    essays, inverse = np.unique(documents, return_inverse=True)
    n = len(essays)
    weights = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), 10000)
    weights = np.vstack([np.ones(n, dtype=int), weights])
    gaps = {}
    for key, episode in episodes.items():
        scores = {}
        for mode in ("full", "shuffled"):
            counts = [np.asarray(episode["runs"][f"{mode}-{s}"]["strict_counts"]) for s in SEEDS]
            scores[mode] = arc_samples([grouped(c, inverse, n) for c in counts], weights)
        gaps[key] = scores["full"] - scores["shuffled"]
    return {key: interval(gap - gaps[selected]) for key, gap in gaps.items() if key != selected}


def run(root, tokenizer_path):
    folder = root / "AAEC_aligned"
    reference = json.loads((folder / "summary.json").read_text())
    original = json.loads((root / "AAEC_distance.json").read_text())
    audit = json.loads((root / "extractor_audit.json").read_text())
    manifest = audit["AAEC_aligned"]
    job = Path(reference["component"]).parents[1]
    selected = manifest["selected"]
    if (reference["dataset"] != "AAEC" or reference.get("feature_encoder") or
            job.name != manifest["job"] or job / selected != Path(reference["component"]) or
            selected not in manifest["retained"] or sha256(tokenizer_path) != audit["tokenizer_sha256"]):
        raise ValueError("Expected the audited AAE checkpoint and tokenizer")
    for split, record in manifest["splits"].items():
        if sha256(Path("data/AAEC/cleaned_data", f"data.{split}.json")) != record["linker_sha256"]:
            raise ValueError(f"AAE {split} data differ from the audited inputs")
    tok = PreTrainedTokenizerFast(tokenizer_file=str(tokenizer_path), eos_token="</s>",
                                 unk_token="<unk>", pad_token="<pad>")
    gold = np.asarray(reference["runs"]["full-42"]["strict_counts"])[:, 0]
    episodes = {}
    for key in manifest["retained"]:
        component = job / key
        print("AAE", key, flush=True)
        checksum = sha256(component / "pytorch_model.bin")
        if key == selected:
            if checksum != manifest["weights_sha256"]:
                raise ValueError("Original AAE extractor weights changed")
            data, distance = reference, original
            diagnostics = json.loads((folder / "diagnostics.json").read_text())
        else:
            data, diagnostics, distance = refit(component, tok, reference)
        if (distance["span_fingerprint"] != diagnostics["span_fingerprint"] or
                any(distance[k] != original[k] for k in ("max_gap", "train_pairs", "channel_means"))):
            raise ValueError(f"Unmatched Distance candidates or training profile for {key}")
        runs = {f"{m}-{s}": data["runs"][f"{m}-{s}"] for m in MODES for s in SEEDS}
        runs.update(distance["runs"])
        for fit in runs.values():
            np.testing.assert_array_equal(np.asarray(fit["strict_counts"])[:, 0], gold)
        summary = summarize(dict(data, runs=runs), modes=(*MODES, "distance"))
        if summary != distance["summary"]:
            raise ValueError(f"Saved and recomputed contrasts differ for {key}")
        episodes[key] = {k: diagnostics[k] for k in ("span_fingerprint", "span_counts",
                                                      "span_f1", "aligned_span_f1", "coverage")}
        episodes[key].update(weights_sha256=checksum, runs=runs, summary=summary)
        print(key, summary["contrasts"], flush=True)
    docs = reference["documents"]
    return dict(selected=selected, documents=docs, episodes=episodes,
                full_shuffled_change=paired_changes(docs, episodes, selected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    report = run(args.root, args.tokenizer)
    args.output.write_text(json.dumps(report) + "\n")
    print(report["full_shuffled_change"])


if __name__ == "__main__":
    main()
