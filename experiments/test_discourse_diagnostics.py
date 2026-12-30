import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments.aae_extractors import paired_changes
from experiments.aae_fg_recall import paired_recall, precision_indices
from experiments.aae_stability import arc_samples, interval, permute, unchanged
from experiments.analyze_discourse_study import masks_for_links
from experiments.audit_endpoints import assignments, mapped_predictions
from experiments.audit_extractors import split_record
from experiments.clinical_trace import bridge, gold_suffixes
from experiments.discourse_presentation import graph_diagnostics
from experiments.discourse_study import aligned_span_ranges, counts
from experiments.distance_control import distance_graph, distance_profile, with_distance
from pipeline.helpers import extract_component_spans_and_labels


class ExtractorSplitTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.linker = Path(tmp.name, "linker.json")
        self.source = Path(tmp.name, "extractor.json")

    def test_essay_omits_only_empty_paragraphs_and_checks_document_overlap(self):
        self.linker.write_text(json.dumps([
            {"essay_id": 7, "para_id": 0, "orig_adu_spans": "[]", "adu_spans": "[]"},
            {"essay_id": 7, "para_id": 1, "orig_adu_spans": "[(1, 2)]", "adu_spans": "[(1, 2)]"},
        ]))
        self.source.write_text(json.dumps([{"id": "essay007_1", "components": [{}]}]))
        seen = set()
        record = split_record("AAEC", self.linker, self.source, seen)
        self.assertEqual((record["documents"], record["linker_rows"], record["extractor_rows"]), (1, 2, 1))
        self.linker.write_text(json.dumps([
            {"essay_id": 7, "para_id": 2, "orig_adu_spans": "[]", "adu_spans": "[]"},
        ]))
        self.source.write_text("[]")
        with self.assertRaisesRegex(ValueError, "document overlap"):
            split_record("AAEC", self.linker, self.source, seen)

    def test_abstracts_keep_all_ids_and_compare_original_counts_in_order(self):
        self.linker.write_text(json.dumps([
            {"essay_id": 8, "orig_adu_spans": "[(1, 2), (4, 5)]", "adu_spans": "[(1, 2)]"},
            {"essay_id": 9, "orig_adu_spans": "[]", "adu_spans": "[]"},
        ]))
        rows = [{"id": "8", "components": [{}, {}]}, {"id": "9", "components": []}]
        self.source.write_text(json.dumps(rows))
        record = split_record("AbstRCT", self.linker, self.source, set())
        self.assertEqual(record["changed_component_counts"], [["8", 2, 1]])
        for bad in (rows[::-1], rows[:1], [{"id": "8", "components": [{}]}, rows[1]]):
            self.source.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "membership/order/counts"):
                split_record("AbstRCT", self.linker, self.source, set())


class DiscourseDiagnosticsTest(unittest.TestCase):
    def test_clinical_gold_comparison_checks_the_occurrence_after_byte_decoding(self):
        raw = {"id": "8", "tokens": ["caf\u00e9", ".", "caf\u00e9", "."],
               "components": [{"start": 2, "end": 2}]}
        row = {"essay_id": 8, "para_text": "caf\u00c3\u00a9 . \u0120caf\u00c3\u00a9 .",
               "adu_spans": "[(2, 3)]"}
        self.assertEqual(gold_suffixes(raw, row), ["."])
        with self.assertRaisesRegex(ValueError, "Different component start"):
            gold_suffixes(raw, dict(row, adu_spans="[(0, 1)]"))

    def test_projection_removes_only_verified_suffix_and_counts_duplicate_once(self):
        records = [(0, "a. b.", [(0, 2), (3, 5)], [(0, 1), (1, 2), (3, 4), (4, 5)], "")]
        ranges = [([[0, 1], [2, 3]], [[0, 0], [0, 0], [2, 2]])]
        self.assertEqual(bridge(ranges, records, [[".", ""]]), [[2, 2, 0, 1]])
        with self.assertRaisesRegex(ValueError, "Gold suffix"):
            bridge(ranges, records, [[",", ""]])

    def test_extractor_change_pairs_the_same_essays_across_checkpoints(self):
        def fit(hits):
            return {"strict_counts": [[1, 1, hit, hit] for hit in hits]}

        original, other = {}, {}
        for seed in (42, 43, 44):
            original[f"full-{seed}"] = fit([1, 0, 0])
            original[f"shuffled-{seed}"] = fit([0, 0, 0])
            other[f"full-{seed}"] = fit([0, 0, 1])
            other[f"shuffled-{seed}"] = fit([1, 1, 1] if seed != 44 else [0, 0, 0])
        # The hit moves between paragraphs of essay A. Only the Shuffled gain remains.
        change = paired_changes(["A", "B", "A"],
                                {"other": {"runs": other}, "original": {"runs": original}}, "original")
        np.testing.assert_allclose(change["other"], [-200 / 3] * 3)

    def test_common_precision_uses_dev_median_and_prefers_more_hits(self):
        curves = np.array([[[10, 12, 4, 3], [10, 6, 4, 3], [10, 4, 3, 2], [10, 0, 0, 0]],
                           [[10, 8, 6, 3], [10, 4, 4, 3], [10, 2, 2, 1], [10, 0, 0, 0]]])
        target, indices = precision_indices(curves, [0, 1])
        self.assertEqual(target, .5)
        self.assertEqual(indices, [1, 2])
        with self.assertRaisesRegex(ValueError, "Undefined precision"):
            precision_indices(curves, [0, 3])

    def test_recall_interaction_pairs_essays_and_keeps_stratum_denominators(self):
        weights = np.array([[1, 1], [2, 0], [0, 2]])
        edu = [[[3, 1, 3, 1, 0], [4, 3, 1, 0, 1]]]
        full = [[[3, 1, 3, 0, 3], [4, 3, 1, 3, 0]]]
        result = paired_recall(edu, full, weights)
        np.testing.assert_allclose(result["adjacent"], [50, -95, 95])
        np.testing.assert_allclose(result["nonadjacent"], [50, -95, 95])
        np.testing.assert_allclose(result["interaction"], [0, -190, 190])

    def test_distance_profile_counts_pairs_and_pools_the_tail(self):
        graph = torch.zeros(3, 12, 12)
        graph[0].fill_diagonal_(1)
        graph[1, 0, 1] = graph[1, 1, 0] = .6
        graph[2, 0, 11] = graph[2, 11, 0] = .9
        small = graph[:, :2, :2].clone()
        profile, pairs = distance_profile([graph, small])
        self.assertEqual(pairs.tolist(), [14, 12, 10, 9, 8, 7, 6, 5, 4, 3, 3])
        result = distance_graph(profile, 15)
        self.assertTrue(torch.equal(result, result.transpose(1, 2)))
        self.assertEqual(result[:, 4, 4].tolist(), [1., 0., 0.])
        self.assertAlmostEqual(result[1, 4, 5].item(), .1)
        self.assertAlmostEqual(result[2, 0, 10].item(), .3)
        self.assertTrue(torch.equal(result[:, 0, 10], result[:, 0, 14]))

    def test_distance_control_does_not_use_held_out_edges(self):
        profile = torch.tensor([[1., 0., 0.], [.1, .2, .3]])
        edu = torch.ones(2, 3)
        items = [(None, None, [0, 1], edu, graph, graph, "doc")
                 for graph in (torch.zeros(3, 2, 2), torch.ones(3, 2, 2))]
        left, right = with_distance(items, profile)
        self.assertTrue(torch.equal(left[4], right[4]))
        self.assertIs(left[3], edu)
        self.assertIs(left[2], items[0][2])

    def test_paired_change_recomputes_micro_f1_before_averaging_seeds(self):
        weights = np.array([[1, 1], [2, 0], [0, 2]])
        a = [[[1, 1, 1, 1], [3, 1, 0, 0]], [[1, 0, 0, 0], [3, 3, 3, 3]]]
        b = [[[1, 1, 0, 0], [3, 1, 0, 0]], [[1, 0, 0, 0], [3, 3, 0, 0]]]
        diff = arc_samples(a, weights) - arc_samples(b, weights)
        np.testing.assert_allclose(diff, [100 * (1 / 6 + 3 / 7), 50, 50])
        np.testing.assert_allclose(interval(diff - diff), [0, 0, 0])

    def test_shuffle_checks_graph_equality_not_permutation_identity(self):
        graph = torch.tensor([[[1., .4], [.4, 1.]], [[0., .8], [.8, 0.]]])
        item = (None, None, [], torch.ones(2, 3), graph, torch.zeros_like(graph), "essay")
        shuffled = permute([item], 1)
        self.assertEqual(unchanged(shuffled), {2: [1, 1]})
        self.assertIs(shuffled[0][3], item[3])
        self.assertTrue(torch.equal(shuffled[0][5], graph))

    def test_punctuation_outside_annotation_does_not_move_the_endpoint(self):
        text = "Alpha. Beta."
        offsets = [(0, 5), (5, 6), (7, 12)]
        spans, lost = mapped_predictions(
            text, "[ Alpha | Claim ]. [ Beta | Evidence ]. [Absent | Claim]", offsets, True
        )
        self.assertEqual(lost, 1)
        result = assignments(text, [(0, 6), (7, 12)], [s[1] for s in spans],
                             [[0, 1], [2, 2]], [s[2] for s in spans], offsets)
        self.assertEqual(result["exact_char"], [-1, -1])
        self.assertEqual(result["exact_token"], [-1, 1])
        self.assertEqual(result["punctuation"], [0, 1])
        self.assertEqual(result["relaxed"], [0, 1])

    def test_repeated_text_cannot_steal_a_different_occurrence(self):
        result = assignments("Alpha then Alpha.", [(11, 17)], [(0, 5), (11, 16)],
                             [[2, 3]], [[0, 0], [2, 2]], [(0, 5), (6, 10), (11, 16), (16, 17)])
        self.assertEqual(result["punctuation"], [-1, 0])
        self.assertEqual(result["relaxed"], [-1, 0])

    def test_exact_match_wins_and_duplicate_arc_still_costs_precision(self):
        result = assignments("A. B", [(0, 2), (3, 4)], [(0, 1), (0, 2), (3, 4)],
                             [[0, 1], [2, 2]], [[0, 0], [0, 1], [2, 2]], [(0, 1), (1, 2), (3, 4)])
        self.assertEqual(result["relaxed"], [-1, 0, 1])
        probs = np.zeros((3, 3))
        probs[:2, 2] = .9
        gold = np.array([[-100, 0], [-100, -100]])
        scored = counts(gold, result["relaxed"], probs, np.zeros_like(probs), [.5])
        np.testing.assert_array_equal(scored, [[1, 2, 1, 1]])

    def test_punctuation_requires_literal_match_at_the_original_occurrence(self):
        source = "Alpha, then Alpha."
        literal = extract_component_spans_and_labels(
            source, [("Claim", "Alpha,")], preserve_punctuation=True
        )
        fallback = extract_component_spans_and_labels(
            source, [("Claim", "Alpha.")], preserve_punctuation=True
        )
        legacy = extract_component_spans_and_labels(source, [("Claim", "Alpha,")])
        self.assertEqual((literal[0]["char_end"], literal[0]["text"]), (6, "Alpha,"))
        self.assertEqual((fallback[0]["char_start"], fallback[0]["text"]), (0, "Alpha"))
        self.assertEqual(legacy[0]["text"], "Alpha")

    def test_gold_ranges_are_shifted_to_trimmed_input(self):
        sample = {
            "input": "Alpha beta, gamma.",
            "bpe_tokens": ["ĠAlpha", "Ġbeta", ",", "Ġgamma", "."],
            "gold_adu_spans": [(0, 1), (3, 3)],
        }
        offsets = [(0, 5), (6, 10), (10, 11), (12, 17), (17, 18), (0, 0)]
        self.assertEqual(aligned_span_ranges(sample, offsets), [[0, 1], [3, 3]])

    def test_gold_distance_uses_text_order_and_label_keeps_direction(self):
        labels = np.full((3, 3), -100)
        labels[2, 0] = 1
        labels[1, 2] = 0
        _, adjacent, nonadjacent, support, attack = masks_for_links(
            [[10, 11], [4, 7], [20, 23]], labels, 2
        )
        self.assertTrue(adjacent[2, 0] and nonadjacent[1, 2])
        self.assertTrue(support[1, 2] and attack[2, 0])
        self.assertFalse(attack[0, 2])

    def test_graph_boundary_overlap_excludes_nonmatching_reconstructions(self):
        complete = {
            "para_text": "ĠAlpha Ġbeta Ġgamma .",
            "adu_spans": "[(1, 2)]",
            "EDU_index": [[1, 1], [3, 5]],
            "EDU_text_cat": ["<s>", "ĠAlpha", "</s>", "Ġbeta", "Ġgamma", "."],
        }
        broken = {**complete, "EDU_text_cat": [*complete["EDU_text_cat"][:-1], "!"]}
        result = graph_diagnostics([complete, broken])
        self.assertEqual(result["median_edus"], 2)
        self.assertEqual(result["matched_inputs"], 1)
        self.assertEqual(result["comparable_boundaries"], 2)
        self.assertEqual(result["aligned_boundaries"], 1)
