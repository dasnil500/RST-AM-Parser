"""Check split membership and replay the retained TANL extractors on development data."""
import argparse
import ast
import hashlib
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def split_record(dataset, linker, source, seen):
    rows = json.loads(linker.read_text())
    docs = {str(row["essay_id"]) for row in rows}
    if docs & seen:
        raise ValueError(f"{linker}: document overlap across splits")
    ids, expected, changed = [], [], []
    for row in rows:
        key = (str(row["essay_id"]) if dataset == "AbstRCT" else
               f"essay{int(row['essay_id']):03d}_{row['para_id']}")
        ids.append(key)
        original = len(ast.literal_eval(row["orig_adu_spans"]))
        used = len(ast.literal_eval(row["adu_spans"]))
        if dataset == "AbstRCT" or original:
            expected.append((key, original))
        if used != original:
            changed.append([key, original, used])
    external = [(str(r["id"]), len(r["components"])) for r in json.loads(source.read_text())]
    if len(set(ids)) != len(ids) or expected != external:
        raise ValueError(f"{linker}: duplicate IDs or different extractor membership/order/counts")
    seen.update(docs)
    return {
        "documents": len(docs), "linker_rows": len(rows), "extractor_rows": len(external),
        "changed_component_counts": changed, "linker_sha256": sha256(linker),
        "extractor_sha256": sha256(source),
    }


def replay(folder, tokenizer, corpus, batch):
    # These modules belong to the external extractor trainer, not the relation environment.
    from arguments import DataTrainingArguments
    from evaluate import evaluate
    from transformers import T5ForConditionalGeneration, T5TokenizerFast

    data = json.loads((folder / "summary.json").read_text())
    selected = Path(data["component"])
    job = selected.parents[1]
    source = job.parents[1] / "data" / corpus
    linker = Path("data", data["dataset"], "cleaned_data")
    seen = set()
    splits = {s: split_record(data["dataset"], linker / f"data.{s}.json",
                              source / f"{corpus}_{s}.json", seen)
              for s in ("train", "dev", "test")}
    limit = data["limit"]
    filename = f"results-8beams-len{limit}-{corpus}-dev.json"
    aggregate = json.loads((job / filename).read_text())
    tok = T5TokenizerFast(tokenizer_file=str(tokenizer), model_max_length=limit)
    retained = {}
    with TemporaryDirectory() as tmp, open(os.devnull, "w") as quiet:
        # The external evaluator writes a cache alongside its input. Isolate it from the archive.
        dev = source / f"{corpus}_dev.json"
        local = Path(tmp, corpus)
        local.mkdir()
        (local / dev.name).symlink_to(dev.resolve())
        args = DataTrainingArguments(datasets=corpus, data_dir=tmp, num_beams=8,
                                     max_seq_length=limit, max_output_seq_length=limit,
                                     max_seq_length_eval=limit, max_output_seq_length_eval=limit)
        for path in sorted(job.glob("episode*/checkpoint-*")):
            state = json.loads((path / "trainer_state.json").read_text())
            archived = json.loads((path / filename).read_text())
            episode = int(path.parent.name[len("episode"):])
            model = T5ForConditionalGeneration.from_pretrained(path, local_files_only=True)
            # TANL prints the entire annotated document for every example.
            with redirect_stdout(quiet):
                scores = evaluate(model, corpus, args, tok, split="dev", seed=episode,
                                  gpu=0, batch_size=batch)
            del model
            key = str(path.relative_to(job))
            retained[key] = {
                "epoch": state["epoch"], "step": state["global_step"],
                "archived": [archived["aci_f1"], archived["acc_f1"]],
                "replayed": [scores["aci_f1"], scores["acc_f1"]],
            }
            print(corpus, key, retained[key], flush=True)
    key = str(selected.relative_to(job))
    if key not in retained:
        raise ValueError(f"Missing study checkpoint: {selected}")
    return {
        "corpus": corpus, "splits": splits, "job": job.name, "selected": key,
        "weights_sha256": sha256(selected / "pytorch_model.bin"),
        "aggregate_episodes": aggregate["num_episodes"], "dev_batch": batch,
        "retained": retained,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"tokenizer_sha256": sha256(args.tokenizer)}
    for name, corpus, batch in (("AAEC_aligned", "aaec_para", 16),
                                ("AAEC_v2_aligned", "aaec_para_v2", 8),
                                ("AbstRCT_punctuation", "abstrct", 8)):
        report[name] = replay(args.root / name, args.tokenizer, corpus, batch)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
