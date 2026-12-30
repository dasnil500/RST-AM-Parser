# Does RST Help Argument Linking? Matched Controls and Signal Checks

The [paper source](DABA_Short_2026/acl2023.tex) is in `DABA_Short_2026/`. Tables and the figure are generated from saved results (see [below](#reproduce)). An [earlier study](#earlier-study-superseded) with misaligned spans is documented for the record; its conclusions are superseded.

This source-only checkout includes the tokenizer but not model weights, corpora, cached parses, experiment outputs, compiled PDFs, or the review supplement. Paths under `data/` and `results/` in the reproduction instructions refer to inputs and outputs to restore or generate locally.

## Results

Differences in average precision (AP) with 95% intervals over documents and linker seeds, 30 fits per arm. AAE and AbstRCT use predicted components and DMRST parses. The microtexts use gold components and gold RST trees.

| Contrast | AAE | AbstRCT | Microtexts |
| --- | --- | --- | --- |
| **Graph − Distance** (primary) | -0.64 [-1.80, 0.53] | -2.26 [-3.65, -0.93] | -0.87 [-2.32, 0.61] |
| **Pair RST − Pair distance** (primary) | -0.10 [-1.10, 0.92] | +0.02 [-0.76, 0.80] | +6.14 [4.44, 7.83] |
| Graph − EDU text | -0.88 [-2.02, 0.22] | -2.02 [-3.39, -0.73] | -0.27 [-1.56, 1.05] |
| Graph − Relabel | +3.13 [1.70, 4.55] | +0.97 [-0.29, 2.21] | +0.38 [-0.86, 1.70] |
| Relabel − EDU text | -4.02 [-5.46, -2.52] | -2.99 [-4.12, -1.92] | -0.66 [-2.04, 0.67] |

- **Parsed RST adds nothing measurable overall** on AAE or AbstRCT, although planted links show that Pair RST could have used it.
- **Exploratory:** on AbstRCT attack links, Pair RST gains +4.44 [1.84, 7.27] AP over Pair distance.
- **Gold RST helps** on the microtexts. These also differ in size and encoder, so this does not show that parser errors explain the null results.
- **Corrupted graphs mislead:** Graph beats Relabel on AAE, but Relabel is worse than using no graph.

**Published systems.** With direction counted, labeled-link F1 is 48.7 on AAE and 40.7 on AbstRCT neoplasm. End-to-end systems from 2022–2026 with models up to FLAN-T5-base size reach 55.2–56.9 on whole AAE essays and 38.3–42.3 on AbstRCT. Without direction, ours reach 53.0 and 40.9, against 58.5 and 40.5 for DENIM. The paper's appendix has the full table.

**Link direction ignored** (AAE and AbstRCT linkers refit on unordered pairs, after the main results). AP gives the same picture; F1 on AbstRCT does not:

| Contrast | AAE AP | AbstRCT AP | AAE F1 | AbstRCT F1 |
| --- | --- | --- | --- | --- |
| Graph − Distance | -0.54 [-1.63, 0.48] | -1.60 [-2.90, -0.30] | -0.46 [-1.37, 0.42] | -0.79 [-1.98, 0.32] |
| Pair RST − Pair distance | -0.02 [-0.98, 0.96] | +0.55 [-0.28, 1.40] | +0.36 [-0.54, 1.22] | +1.08 [0.29, 1.94] |

## Data and design

| Corpus | Train / dev / test | Test links | Notes |
| --- | --- | ---: | --- |
| AAE | 290 / 32 / 80 essays | 809 | scored by paragraph |
| AbstRCT | 350 / 50 / 269 abstracts | 996 | neoplasm, glaucoma and mixed test sets without the 31 repeated abstracts |
| Microtexts | 112 texts, 5-fold cross-validation per seed | 464 | [arg-microtexts-multilayer](https://github.com/peldszus/arg-microtexts-multilayer), CC BY-NC-SA 4.0, not included here |

Components, EDUs and links share one word sequence per document, and a predicted component counts only if both boundaries are exact. AAE-FG is not used: it reannotates the same essays with the same links.

Arm names in the code: `none`, `edu` (EDU text), `uniform`, `distance`, `placement`, `relabel`, `full` (Graph), `direct` (Pair RST), `direct_distance` (Pair distance). The paper defines each one.

**Changed after a first run.** The first linkers were undertrained: Pair RST could not use even a planted gold link, and None was still improving at its last epoch. Epochs went from 16/16/40 to 48/96/160 (AAE/AbstRCT/microtexts), pair features are now standardized, and their network uses a learning rate of 0.003. These settings were chosen from planted signals and development data only, but after seeing first-run test results on AAE and the microtexts. The [first-run report](results/aligned_study/first_run_report.json) is kept.

## Files

| Path | Contents |
| --- | --- |
| [corpora.py](experiments/corpora.py) | word-level loaders, RST trees, graph controls and microtext conversion |
| [aligned_study.py](experiments/aligned_study.py) | extractor training, out-of-fold spans, linker fits |
| [signal_checks.py](experiments/signal_checks.py) | tree features without text; planted links |
| [aligned_report.py](experiments/aligned_report.py), [aligned_tables.py](experiments/aligned_tables.py) | intervals; paper tables and figure |
| `results/aligned_study/<corpus>-<extractor>-spans.json` | training folds, span F1 and predicted word spans |
| `results/aligned_study/<corpus>-<extractor>.npz` | selected epoch and threshold per fit; probability, gold and predicted label of every candidate pair |
| [report.json](results/aligned_study/report.json), [signal.json](results/aligned_study/signal.json) | all contrasts, attack-link scores and signal checks |
| `results/direction_free/` | the same files and report for linkers that ignore link direction |
| [compare_baselines.py](experiments/compare_baselines.py), [published_tables.py](experiments/published_tables.py) | component and link F1 with and without direction; table of published systems |

The review supplement is not part of this checkout. The result paths above are created by the runs below or can be populated from a separately obtained copy of the results.

## Reproduce

Recompute every interval and table from the saved scores, on CPU. `aligned_tables` rewrites only the blocks between `% BEGIN generated` and `% END generated` in the paper; without `--paper` it prints them:

```bash
python -B -m experiments.aligned_report results/aligned_study --workers 32 --output /tmp/report.json
python -B -m experiments.aligned_tables results/aligned_study --paper DABA_Short_2026/acl2023.tex
python -B -m experiments.aligned_report results/direction_free --corpora AAEC AbstRCT --workers 32 --output /tmp/free.json
python -B -m experiments.published_tables --paper DABA_Short_2026/acl2023.tex
cd DABA_Short_2026 && tectonic acl2023.tex
```

`published_tables` reads our scores from [end_to_end.json](results/direction_free/end_to_end.json). Pass `--source` with the corpus files (see below) to recompute them.

Refit from scratch. This needs the word-level corpus files (`--source`, default `../tanl/data`), cached Stage I inputs and parser outputs under `data/`, `google/flan-t5-base` and one large GPU for the extractors. For AbstRCT, put the glaucoma and mixed parses at `data/AbstRCT/abstrct_RST_logits_glaucoma.json` and `data/AbstRCT/abstrct_RST_logits_mixed.json`; they are not in this checkout's Git history. Linker fits run on CPU workers, which need the GPU hidden:

```bash
python -B -m experiments.aligned_study extract --base /path/to/flan-t5-base --work /scratch
export CUDA_VISIBLE_DEVICES=
python -B -m experiments.aligned_study fit --workers 45 --work /scratch
python -B -m experiments.aligned_study fit --undirected --output results/direction_free --workers 45 --work /scratch
python -B -m experiments.aligned_study micro --workers 25 --micro /path/to/arg-microtexts-multilayer --work /scratch
unset CUDA_VISIBLE_DEVICES
python -B -m experiments.signal_checks trees results/aligned_study --micro /path/to/arg-microtexts-multilayer --output /tmp/signal.json
python -B -m experiments.signal_checks planted results/aligned_study --work /scratch --output /tmp/signal.json
```

`fit` and `micro` skip corpora whose `.npz` files already exist in `--output`. Versions: Python 3.8, PyTorch 1.9.1, Transformers 4.18.0, tokenizers 0.12.1, NumPy 1.24.3, scikit-learn 1.3.2. Tests: `python -B -m unittest experiments.test_aligned_study experiments.test_discourse_diagnostics`.

# Earlier study (superseded)

> The results below come from the first pipeline. It gave the extractors text in a different format from their training data and used two gold punctuation conventions for AbstRCT, which left 43% of AAE links and 25% of AbstRCT links reachable even with relaxed matching. The current paper does not use these numbers.

## Included results

All paths below are under [`results/discourse_study/`](results/discourse_study/).

| Run directory | Paper evidence |
| --- | --- |
| `AAEC_aligned`, `AAEC_v2_aligned`, `AbstRCT_punctuation` | AAE, AAE-FG, and AbstRCT main runs, including Condensed |
| `AAEC_fg_encoder`, `AAEC_deberta_aligned` | Within-AAE feature-encoder controls |
| `AAEC_v2_deberta_aligned` | AAE-FG DeBERTa distance analysis |
| `AbstRCT_aligned/diagnostics.json` | Extraction and endpoint coverage before the punctuation change; not a primary run |
| `aggregate.json` | Main test results and paired contrasts |
| [extractor_audit.json](results/discourse_study/extractor_audit.json) | Split and frozen-weight hashes, checkpoint IDs, archived and replayed extractor development scores |
| [endpoint_audit.json](results/discourse_study/endpoint_audit.json), [endpoint_counts.json](results/discourse_study/endpoint_counts.json) | Endpoint sensitivity for all five systems, paired ARC differences, offset examples and anonymous per-document counts |
| [clinical_trace.json](results/discourse_study/clinical_trace.json) | Matched clinical development/test scoring, gold-boundary projection, and the separate episode 1 sensitivity run |
| [aae_stability.json](results/discourse_study/aae_stability.json) | Direct paired changes, five fresh shuffle refits per training seed, and per-essay counts |
| [aae_extractors.json](results/discourse_study/aae_extractors.json) | AAE extractor sensitivity: all three retained checkpoints, span and weight fingerprints, development selections, paragraph counts and paired ARC contrasts |
| [aae_fg_recall.json](results/discourse_study/aae_fg_recall.json) | Native AAE-FG recall interactions, development precision curves, selected thresholds and paired essay counts |
| [AAEC_distance.json](results/discourse_study/AAEC_distance.json), [AAEC_v2_distance.json](results/discourse_study/AAEC_v2_distance.json), [AbstRCT_distance.json](results/discourse_study/AbstRCT_distance.json) | Training distance profiles, three Distance fits per dataset, per-input counts and paired contrasts |

The complete runs produced fitted relation heads and test counts. To reproduce them, supply the cached Stage I inputs and EDU graphs in `data/*/cleaned_data/` and the corresponding parser outputs and source splits. The checkout includes graph-conversion scripts, not the underlying data.

## Reproduce the results

Run commands below from the repository root. The experiments used Python 3.8, PyTorch 1.9.1, PyTorch Geometric 2.3.1, Transformers 4.18.0 and tokenizers 0.12.1, with CUDA and bfloat16. NumPy 1.24.3 works for the FLAN-T5 runs; use NumPy 1.23.x for the DeBERTa checks with this Transformers version.

The frozen component weights are external to this checkout. Use the following task-fine-tuned FLAN-T5-base checkpoints (paths relative to `../tanl/experiments/` in the original setup) with the bundled `assets/flan-t5/tokenizer.json`:

| Dataset | Checkpoint | Token limit | Extraction batch |
| --- | --- | ---: | ---: |
| `AAEC` | `aaec_para-comp-flan-t5-base-ep10-len512-b16-train/episode1/checkpoint-711` | 512 | 48 |
| `AAEC_v2` | `aaec_para_v2-comp-flan-t5-base-ep10-len512-b8-train/episode2/checkpoint-790` | 512 | 32 |
| `AbstRCT` | `abstrct-comp-flan-t5-base-ep10-len1024-b8-train/episode3/checkpoint-308` | 1024 | 16 |

```bash
python -B -m experiments.discourse_study \
  --dataset AAEC --component /path/to/checkpoint \
  --tokenizer assets/flan-t5/tokenizer.json --batch-size 48 \
  --output /path/to/new-AAE-run --diagnostics
```

Use the dataset-specific limit and batch size above, and add `--preserve-punctuation` for AbstRCT. The native runner fits None, EDU, Shuffled, Full and Condensed; [Distance](#distance-only-graph-control) is a separate refit. For each seed (42–44) maximize predicted-span development ARI+ARC. Predict an arc only when its probability **exceeds** the threshold. The ascending grid is `np.r_[np.geomspace(.001, .1, 21), np.arange(.11, 1, .01)]` (110 values). Ties prefer the earliest epoch, then the lowest threshold. Gold-development threshold retuning keeps that epoch and uses the same grid.

For feature swaps, pass `--modes edu shuffled full --feature-encoder /path/to/features` while keeping the original component checkpoint. For the within-AAE FLAN-T5 swap, use the AAE-FG checkpoint as the feature encoder. For the DeBERTa swaps, use `microsoft/deberta-v3-large` at revision `64a8c8eab3e352a784c658aef62be1662607476f` with a local fast `tokenizer.json` exported from `spm.model`. With tokenizers 0.12.1, use the legacy Metaspace serialization (`add_prefix_space: true`, `replacement: "▁"`).

Rebuild the aggregate directly from the stored counts without a GPU:

```bash
python -B -m experiments.summarize_discourse_study \
  results/discourse_study/{AAEC_aligned,AAEC_v2_aligned,AbstRCT_punctuation}/summary.json \
  --output /tmp/daba-aggregate.json
```

`experiments.analyze_discourse_study` replays extraction, endpoint coverage and error strata for the primary runs; `experiments.discourse_presentation` replays their paired contrasts, EDU alignment and case candidates. Each takes a run directory, `--tokenizer`, `--batch-size`, and `--output`. Retune the oracle threshold using a copy of the run directory to preserve the released report:

```bash
python -B -m experiments.oracle_thresholds /path/to/run-copy \
  --tokenizer assets/flan-t5/tokenizer.json --batch-size 48
```

For a feature-swap replay, pass `--feature-encoder` if the same checkpoint is no longer at the recorded path. The threshold replay keeps the fitted model fixed and checks that its original oracle scores are reproduced before writing the gold-development results.

Run the focused regression tests with `python -B -m unittest experiments.test_discourse_diagnostics`.

## Component extractor provenance

**Splits.** The external TANL files are `../tanl/data/<corpus>/<corpus>_<split>.json`, with `split` in `train`, `dev`, `test` order. The linker reads `data/<dataset>/cleaned_data/data.<split>.json`. The [audit](experiments/audit_extractors.py) checks ordered input IDs, original component counts and disjoint document IDs. The [manifest](results/discourse_study/extractor_audit.json) records SHA-256 hashes of both sets of files, the tokenizer and each study checkpoint's `pytorch_model.bin`. It identifies the external weights; it does not distribute them.

| Corpus / dataset | Documents | Extractor inputs | Linker inputs |
| --- | ---: | ---: | ---: |
| `aaec_para` / `AAEC` | 290/32/80 | 1,261/144/359 | 1,314/150/369 |
| `aaec_para_v2` / `AAEC_v2` | 290/32/80 | 1,261/144/359 | 1,314/150/369 |
| `abstrct` / `AbstRCT` | 350/50/100 | 350/50/100 | 350/50/100 |

The two essay extractors omit exactly the 53/6/10 component-free paragraphs. Clinical IDs match, using `abstrct_test.json`. Five training abstracts have fewer components in the processed linker fields (`adu_spans` vs. `orig_adu_spans`): 2,244 vs. 2,267 components and 1,386 vs. 1,417 links across training. The manifest lists `[ID, original count, processed count]`. These reductions precede model tokenization; development and test counts agree.

**Fine-tuning.** Train `google/flan-t5-base` separately per corpus to copy space-joined word tokens with `[ span | Type ]` annotations, without relations. Pad/truncate both input and target to 512 tokens for essays and 1,024 for abstracts. With the bundled `T5TokenizerFast`, `len(tokenizer(" ".join(row["tokens"])).input_ids)` exceeds the cap for 3/2/0 clinical source inputs and no essay inputs. In contrast, the linker reconstructs text from processed `para_text`; its longest clinical input has 961 FLAN-T5 tokens. The separate cached EDU sequences have at most 938 tokens before retokenization.

The retained training arguments specify ten epochs, FP32, Hugging Face AdamW (betas 0.9/0.999, epsilon 1e-8), linear decay from 5e-4, no warmup, weight decay or label smoothing, gradient norm cap 1 and one batch per update. Trainer seed 42 is distinct from the episode index seeding the dataset shuffle. Training and development batch sizes are 16/8/8 in table order, using the archived arguments rather than the current trainer defaults.

**Selection and replay.** After every epoch the TANL callback generates with **eight beams** on development data. It retains the earliest maximum of `aci_f1 + acc_f1`: micro-F1 for exact source-word spans without and with the component type, respectively. Each aggregate lists five episodes, but only episodes 1–3 remain. The following sums are archived / replayed, with the checkpoint used for linking in bold. The manifest stores both F1 values separately in `[aci_f1, acc_f1]` order.

| Corpus | Episode 1 | Episode 2 | Episode 3 |
| --- | ---: | ---: | ---: |
| AAE | **1.5329 / 1.5343** | 1.5276 / 1.5313 | 1.5268 / 1.5268 |
| AAE-FG | 1.3147 / 1.3204 | **1.3609 / 1.3645** | 1.3159 / 1.3159 |
| AbstRCT | 1.5056 / 1.5406 | 1.4778 / 1.5040 | **1.5094 / 1.5220** |

All three study checkpoints rank first among the retained episodes by archived scores. Seven of nine score pairs differ on replay; only the clinical winner changes. Episode 3 ranks second to episode 1 on replay. The reason for the discrepancies and the original choice across all five episodes cannot be verified. We did not reselect models. The linker uses the same frozen extractor per corpus for **four-beam** candidate generation on all splits (batches 48/32/16). Training predictions are in-sample by ID for inputs used to fine-tune the extractor, not out-of-fold estimates.

To replay, use the external TANL source, split files, job reports and retained checkpoints in the sibling `../tanl` tree specified above. The audit uses a separate CUDA environment (Python 3.10, PyTorch 1.13.1, Transformers 4.23.1, tokenizers 0.13.3, NumPy 1.23.5). It evaluates only development data, caching in a temporary directory, without running the trainer or modifying its checkpoints.

```bash
PYTHONPATH=../tanl HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -B -m experiments.audit_extractors results/discourse_study \
  --tokenizer assets/flan-t5/tokenizer.json --output /tmp/extractor-audit.json
```

## Clinical score transition

The [clinical audit](experiments/clinical_trace.py) keeps episode 3/308 primary and changes only beam width within the original scorer. TANL decodes space-joined source words in FP32, aligns the generated copy by word edit distance and compares sets of source-word intervals. At both beam widths, the counts are identical **per abstract**. The linker instead uses the processed reconstruction, bfloat16, four beams, batch 16, a 1,024-token limit and literal source mapping on both splits.

| Episode 3 component micro-F1 (%) | Development | Test |
| --- | ---: | ---: |
| TANL, 8 or 4 beams, exact words (untyped / typed) | 77.99 / 74.21 | 78.19 / 71.12 |
| Linker, exact characters | 0.00 | 0.58 |
| Linker, exact model tokens | 1.63 (4 hits) | 1.35 (7 hits) |
| Same predictions and tokens, only gold ends changed to word convention | 51.22 (126 hits) | 51.16 (265 hits) |
| Linker, punctuation-only / local / original | 54.07 (133 hits) | 54.83 (284 hits) |
| Gold links reachable, exact / punctuation-only | 0 / 49 of 219 | 0 / 105 of 424 |

We decode BPE bytes as UTF-8 and compare text without whitespace, checking IDs, complete texts, starts and spans in annotation order. Linker gold adds a final punctuation mark to **326/326** development and **674/686** test components. No other end difference was found. The projection removes only the verified extra mark at its original location before tokenization of the bounds; it does not strip arbitrary punctuation or change predictions. It explains much of the difference but does not isolate the remaining serialization, generation or mapping effects. In the period-only token mismatches the period follows the closing bracket in 117/121 development and 237/252 test cases.

The span denominator includes 166/350 distinct mapped development/test token ranges plus 326/686 gold. An additional 46/104 nonempty generations cannot be mapped and are excluded from the linker and mapped-span F1. On test, 455 nonempty generations minus 104 unmapped and one duplicate give 350 distinct predictions. Charging the 104 as false positives instead yields relaxed F1 `200*284/(686+350+104) = 49.82`.

**Sensitivity only.** Episode 1/176 ranks first on development replay, not in the archive. We regenerate all three splits and fit all five linkers with the original seeds and selection protocol. Its exact model-token F1 is 1.61/1.76, projected F1 50.40/49.51 and relaxed F1 55.65/53.23. Exact test coverage is still zero. Relaxed test coverage is 116/424, including 2/16 attacks. ARC is 19.14 (None), 22.11 (EDU), 22.63 (Shuffled), 22.42 (Distance), 22.96 (Full); Full minus Distance is +0.54 [-0.72, 1.75]. These do not replace the primary results.

```bash
# TANL audit environment, as above
PYTHONPATH=../tanl HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -B -m experiments.clinical_trace results/discourse_study \
  --tokenizer assets/flan-t5/tokenizer.json --output /tmp/clinical-words.json
# Relation-study environment
python -B -m experiments.clinical_trace results/discourse_study \
  --tokenizer assets/flan-t5/tokenizer.json --word-scores /tmp/clinical-words.json \
  --output /tmp/clinical-trace.json
```

In [clinical_trace.json](results/discourse_study/clinical_trace.json), `selection[split][beams].counts` contains untyped then typed `[gold, predicted, hits]` per abstract. `episodes[checkpoint][split].bridge_counts` contains `[gold, distinct mapped, exact token hits, projected hits]` in the same order. Episode 1 `runs` follow the native test input order.

## AAE stability checks

The [stability replay](experiments/aae_stability.py) uses the native AAE extractor and archived AAE feature-swap predictions. It checks identical test span fingerprints, reproduces native predicted counts, reselects gold-development thresholds at frozen checkpoints, and checks all four reference contrasts against the saved intervals.

```bash
python -B -m experiments.aae_stability results/discourse_study \
  --tokenizer assets/flan-t5/tokenizer.json --output /tmp/aae-stability.json
```

This runs **15 new Shuffled fits**: permutation seeds 4201-4205 crossed with relation seeds 42-44. Each permutation seed resets per split and advances in input order. The same permutation per input is used across epochs and relation seeds. We keep the original Full fits, change Shuffled on train/dev/test, and reselect each Shuffled epoch and threshold on predicted development inputs. Temporary refit weights are discarded. The output retains selections and per-essay counts `[gold, predicted, unlabeled hits, labeled hits]` by condition, seed and essay, plus `[unchanged graphs, total graphs]` by test EDU count.

For each of 10,000 paired bootstrap draws, the same 80 sampled essays are used in all terms. We recompute micro-F1 per seed before averaging seeds and differencing. Values in `summary` are `[estimate, lower, upper]` in ARC points, except the scalar sample SD. Intervals are conditional on the fitted seeds and permutations.

| Contrast | Estimate | Paired 95% interval |
| --- | ---: | ---: |
| Gold Full minus EDU, tuned minus fixed | -3.77 | [-5.07, -2.53] |
| Predicted Full minus Shuffled, AAE-FG encoder minus native | -2.21 | [-3.56, -0.91] |
| Predicted Full minus Shuffled, mean of five fresh draws only | +1.04 | [0.17, 1.96] |

The five fresh three-seed gaps range from +0.67 to +1.35 (SD 0.29). All are smaller than the original +1.69; two individual intervals include zero. Full wins 12/15 comparisons; all three reversals occur at seed 42. Each seed reuses the same Full fit, so these are not 15 independent replications. The original contrast's post hoc Bonferroni interval is [0.26, 3.18], using percentile tails of 0.025/6 for two native predicted-span contrasts (Full vs. EDU and Shuffled) across three datasets. This check does not cover the exploratory analyses.

## AAE extractor sensitivity

The [checkpoint experiment](experiments/aae_extractors.py) uses the relation-study environment, not the eight-beam extractor audit environment. It reads the [manifest](results/discourse_study/extractor_audit.json) and requires the three retained AAE checkpoints under `../tanl/experiments/aaec_para-comp-flan-t5-base-ep10-len512-b16-train/`.

```bash
python -B -m experiments.aae_extractors results/discourse_study \
  --tokenizer assets/flan-t5/tokenizer.json --output /tmp/aae-extractors.json
```

Episode 1 uses the original `AAEC_aligned` and `AAEC_distance.json` runs. For episodes 2 and 3 we regenerate **both candidates and encoder features** on train/dev/test (four beams, batch 48, limit 512). Each checkpoint supplies one shared set of inputs for Full, EDU text, Shuffled and Distance. We refit all four linkers for seeds 42–44 (24 new fits), selecting each epoch and threshold on predicted development ARI+ARC. The original shuffle seed (4200 per split), train-only distance profile and test document order stay fixed. The [report](results/discourse_study/aae_extractors.json) includes all 36 fits' per-paragraph counts and selections; temporary refit heads are discarded.

Test ARC uses relaxed matching. Covered counts gold links with both endpoints matched. Differences use unrounded three-seed means and paired 95% essay bootstrap intervals.

| Episode/step | Covered | EDU text | Shuffled | Distance | Full | Full − EDU text | Full − Shuffled | Full − Distance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1/711 (primary) | 351/809 | 38.22 | 37.81 | 38.38 | 39.50 | +1.28 [-0.12, 2.70] | +1.69 [0.61, 2.78] | +1.12 [-0.05, 2.27] |
| 2/632 | 385/809 | 40.07 | 39.95 | 40.66 | 39.93 | -0.14 [-1.41, 1.08] | -0.02 [-0.72, 0.67] | -0.73 [-2.24, 0.70] |
| 3/790 | 323/809 | 35.58 | 34.41 | 35.33 | 35.03 | -0.56 [-1.67, 0.51] | +0.62 [-0.19, 1.47] | -0.30 [-1.17, 0.56] |

Full minus Distance in ARC points, recomputed per seed from `strict_counts` before averaging:

| AAE episode | Seed 42 | Seed 43 | Seed 44 |
| --- | ---: | ---: | ---: |
| 1 | -1.03 | +1.97 | +2.43 |
| 2 | -0.42 | +0.89 | -2.67 |
| 3 | -0.88 | -1.07 | +1.05 |

`full_shuffled_change` subtracts episode 1's Full − Shuffled gap within each of the same 10,000 essay draws, after recomputing micro-F1 per seed and averaging seeds. The changes are **-1.71 [-2.94, -0.41]** for episode 2 and **-1.07 [-2.14, -0.02]** for episode 3. These exploratory intervals condition on the fitted checkpoints, linkers and permutation. Unlike the encoder-only swap, this comparison varies spans and representations together. It does not attribute the smaller gaps to either change alone.

## Distance-only graph control

The [locality experiment](experiments/distance_control.py) replaces Full's edge weights on **all splits** with channel means from the corresponding training split. Each unordered EDU pair contributes once to its absolute index gap, with gaps of 10 or more pooled to cover unseen distances. Gap zero preserves the Association-only unit diagonal. At inference the graph depends only on EDU positions, not on the input's RST edge labels. This is not parser-free: all memory arms share parser-derived segmentation and the distance profile summarizes training parses.

```bash
for run in AAEC_aligned AAEC_v2_aligned AbstRCT_punctuation; do
  python -B -m experiments.distance_control "results/discourse_study/$run" \
    --tokenizer assets/flan-t5/tokenizer.json --output "/tmp/$run-distance.json"
done
```

The runner verifies input order, the span/assignment fingerprint and the original Full counts, then refits the unchanged Full architecture in a temporary directory with seeds 42-44. It reselects the epoch and threshold on predicted development spans. `train_pairs` and `channel_means` are indexed by gap 0 through 10+ (Association, Cause, Expansion). Each `distance-*` run includes the development selection and `strict_counts` in the native `summary.json` document order. Temporary weights are discarded.

| Dataset | Distance ARC | Full minus Distance [95% CI] | Distance minus EDU text [95% CI] |
| --- | ---: | ---: | ---: |
| AAE | 38.38 | +1.12 [-0.05, 2.27] | +0.16 [-1.33, 1.61] |
| AAE-FG | 43.71 | -0.58 [-1.65, 0.42] | +0.17 [-1.04, 1.37] |
| AbstRCT | 20.92 | 0.00 [-0.90, 0.84] | -0.16 [-1.33, 1.25] |

These exploratory contrasts use relaxed predicted-span ARC and 10,000 paired essay/abstract bootstrap draws, recomputing micro-F1 per seed before averaging. They are outside the six-comparison sensitivity check above. All Full minus Distance intervals include zero; the AAE shuffle result alone does not establish an advantage beyond this distance profile. The intervals are not tests of equivalence.

## AAE-FG recall by component distance

The [recall replay](experiments/aae_fg_recall.py) compares **Full minus EDU text** on native AAE-FG predicted spans, not the Distance graph arm. Adjacent gold links join consecutive components in text order; nonadjacent links skip at least one. The denominators include all 364 adjacent and 445 nonadjacent links, including missing endpoints.

```bash
python -B -m experiments.aae_fg_recall results/discourse_study/AAEC_v2_aligned \
  --tokenizer assets/flan-t5/tokenizer.json --output /tmp/aae-fg-recall.json
```

The replay checks all six saved development selections, test span assignments, per-input counts and original recall intervals. With checkpoints fixed, it takes the median overall labeled precision at the original six development operating points (45.88%). Each fit uses the threshold on the original grid minimizing absolute development precision error, excluding empty predictions and breaking ties by more labeled hits, then lower threshold. No threshold uses test data or varies by stratum. Mean development precision at the new settings is 45.81% for EDU text and 45.65% for Full. This is a shared **development target**, not equal test precision.

| Setting | Test precision (EDU / Full) | Adjacent recall gap | Nonadjacent recall gap | Nonadjacent minus adjacent |
| --- | ---: | ---: | ---: | ---: |
| Original | 44.31 / 42.14 | 0.00 [-1.76, 1.61] | +2.02 [0.37, 3.75] | +2.02 [-0.02, 4.18] |
| Shared target | 44.02 / 43.32 | -0.09 [-1.86, 1.49] | +1.05 [-0.41, 2.54] | +1.14 [-0.70, 3.04] |

For each of 10,000 paired bootstrap draws of 80 essays, we compute micro-recall per seed and stratum, average seeds, and subtract the adjacent gap from the nonadjacent gap **within the draw**. Neither exploratory 95% interval for this interaction excludes zero. The separate nonadjacent interval at the original thresholds does not establish a distance-specific benefit.

In `evidence.selections`, `original` and `target` index `evidence.grid` and `dev_counts` (gold, predictions, unlabeled hits, labeled hits). Each `evidence.counts` row follows `evidence.essays` and stores `[predictions, adjacent gold, nonadjacent gold, adjacent labeled hits, nonadjacent labeled hits]`. `summary` gives percentages or `[difference in points, lower, upper]`. The intervals condition on the fitted models and chosen thresholds.

## Predicted-endpoint audit

The saved `strict_counts` are **predicted-span counts with relaxed matching**, not exact-offset scores. They do not identify individual arcs. The [audit](experiments/audit_endpoints.py) replays the 36 saved heads. Because the nine original Distance heads were temporary, `--distance` regenerates them, requiring matching training profiles, test span/mapping fingerprints, development selections, scores and every input's original counts. These checks do not prove bitwise identity of the recovered weights. Pair scores, labels and thresholds are then frozen across endpoint rules; no rule triggers refitting or threshold search.

```bash
python -B -m experiments.audit_endpoints \
  results/discourse_study/{AbstRCT_punctuation,AAEC_aligned,AAEC_v2_aligned} \
  --tokenizer assets/flan-t5/tokenizer.json --distance \
  --counts /tmp/endpoint-counts.json --output /tmp/endpoint-audit.json
```

**Results.** Coverage counts gold links with both endpoints available. ARC is labeled-link micro-F1 in points, averaged over seeds 42, 43 and 44. Differences use unrounded scores and 10,000 paired document resamples, grouping paragraphs by essay. The JSON also reports Full minus None and separate rows for every rule.

| Dataset | Rule | Span F1 | Coverage | None | EDU text | Shuffled | Distance | Full | Full - EDU [95% CI] | Full - Shuffled [95% CI] | Full - Distance [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| AbstRCT | Exact character | 0.58 | 0/424 | 0 | 0 | 0 | 0 | 0 | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| AbstRCT | Exact token | 1.35 | 0/424 | 0 | 0 | 0 | 0 | 0 | 0 [0, 0] | 0 [0, 0] | 0 [0, 0] |
| AbstRCT | Punctuation / one-to-one relaxed / original | 54.83 | 105/424 | 18.35 | 21.08 | 21.06 | 20.92 | 20.92 | -0.16 [-1.45, 1.33] | -0.14 [-1.15, 0.79] | 0.00 [-0.90, 0.84] |
| AAE | Exact character / token | 66.03 | 350/809 | 37.46 | 38.14 | 37.68 | 38.24 | 39.40 | +1.27 [-0.14, 2.69] | +1.72 [0.63, 2.82] | +1.17 [-0.002, 2.31] |
| AAE | Punctuation / one-to-one relaxed | 66.13 | 351/809 | 37.59 | 38.22 | 37.81 | 38.38 | 39.50 | +1.28 [-0.12, 2.70] | +1.69 [0.61, 2.78] | +1.12 [-0.05, 2.27] |
| AAE-FG | Exact character / token | 74.63 | 455/809 | 41.51 | 43.45 | 43.11 | 43.58 | 43.04 | -0.41 [-1.61, 0.72] | -0.06 [-0.99, 0.95] | -0.54 [-1.60, 0.45] |
| AAE-FG | Punctuation / one-to-one relaxed | 74.72 | 456/809 | 41.63 | 43.53 | 43.19 | 43.71 | 43.12 | -0.41 [-1.61, 0.72] | -0.06 [-0.99, 0.95] | -0.58 [-1.65, 0.42] |

**Clinical boundary check.** Of 284 original matches, 7 have identical token bounds and 3 have identical character bounds. All 277 token mismatches start at the same character and omit only a final `.` (252), `).` (20), `,` (4) or `;` (1). None of those generated component strings ends in the full missing suffix; in 237 of the 252 period-only cases the period follows the closing annotation bracket. Preserving punctuation *inside* a generated component cannot recover punctuation placed outside it.

For example, abstract 10210927 has linker gold `[631,905)` ending in `performance score.`. The generator ends the component at `performance score | Evidence ].` and maps it to `[631,904)` (tokens 161-222 instead of 161-223), consistent with the extractor's word annotation. Both exact linker rules reject it; stripping boundary punctuation at the same occurrence accepts it. Exact ARC is zero because no link is reachable, not because the heads failed to classify reachable links. Even under relaxed scoring, **0/16 attack links** are reachable with the primary extractor.

**Repeated text.** In essay 277, paragraph 0, the original fallback matched `[0,72)` to a different occurrence at `[336,408)` in both essay sets. Removing this match lowers the original span F1s from 66.23 and 74.82 to 66.13 and 74.72, respectively, without changing coverage, any arm's ARC or the paired intervals. No original mapping reused a gold endpoint in these runs.

### Verifying the endpoint table without a GPU

`endpoint_counts.json` maps dataset, rule and `mode-seed` to aligned rows of `[gold, predicted, unlabeled hits, labeled hits]`, summed by essay or abstract in sorted document-ID order. This check runs from the repository root. It recomputes the scores and paired percentile intervals for all five rules; the CI for AAE exact Full minus Distance starts at -0.00235, not a positive value.

```python
import json
from pathlib import Path
import numpy as np

root = Path("results/discourse_study")
results = json.loads((root / "endpoint_audit.json").read_text())
for dataset, rules in json.loads((root / "endpoint_counts.json").read_text()).items():
    n = results[dataset]["documents"]
    draws = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), 10000)
    for rule, runs in rules.items():
        stats = results[dataset]["rules"][rule]
        scores = {}
        for mode, mean in stats["arc"].items():
            rows = np.array([runs[f"{mode}-{seed}"] for seed in (42, 43, 44)])
            totals = np.vstack([np.ones(n), draws]) @ rows
            scores[mode] = (200 * totals[..., 3] / totals[..., :2].sum(-1)).mean(0)
            np.testing.assert_allclose(scores[mode][0], mean)
        for mode, gap in stats["full_minus"].items():
            delta = scores["full"] - scores[mode]
            np.testing.assert_allclose(delta[0], gap["arc_delta"], atol=1e-12)
            np.testing.assert_allclose(np.percentile(delta[1:], [2.5, 97.5]), gap["arc_95_ci"])
    print(dataset, "verified")
```

### Matching and counting

- Character intervals are zero-based and half-open on the reconstructed, trimmed model input, not offsets in the original publication. Token bounds are inclusive. Gold characters come from the trimmed annotated BPE ranges before token projection.
- The [source aligner](pipeline/helpers.py) collapses generated whitespace, searches case-insensitively from the previous match's end, then retries from the beginning. It strips boundary punctuation; the clinical option preserves a literal punctuated match only at the same occurrence. Nonempty generations without a usable source/token range never reach the linker (104 on AbstRCT). Span F1 keeps the draft's distinct token-range denominators across rules: 350 predicted and 686 gold on AbstRCT, with one additional duplicate predicted range.
- **Original:** for each prediction, scan gold components in annotation order. The first equal token range, equal projected character range, or normalized text match wins, even before a later exact match. Compare the mapped slice to the gold token slice or decoded gold IDs; if unsuccessful, retry with the predicted token slice. Normalization strips `_BOUNDARY_PUNCT` at both ends and lowercases. There is no uniqueness or distance constraint.
- **Audit rules:** exact character and exact token require equal respective bounds. Punctuation accepts exact characters or identical nonempty character intervals after trimming the helper's boundary punctuation and whitespace from both ends. Relaxed prioritizes exact characters, then equal tokens, then punctuation, then equal normalized source text (mapped or token-projected prediction versus token-projected gold) with character overlap and at most one token's displacement at each boundary. All four use greedy one-to-one assignment within each input, prioritizing exact character matches, then rule strength, total absolute character displacement, prediction index and gold index.
- The [link scorer](experiments/discourse_study.py) counts every above-threshold ordered pair of distinct predictions, including unmatched and duplicate arcs. Each directed gold pair earns at most one hit, requiring the right label for ARC. Missing endpoints never remove gold links from the denominator.
