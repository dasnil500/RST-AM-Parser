import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from experiments import aligned_study
from experiments.aligned_report import seed_mean, summarize, weighted_scores
from experiments.aligned_study import (ARMS, align, annotate, average_precision, edu_shares, link_target,
                                       project, read_components)
from experiments.compare_baselines import drop_direction
from experiments.corpora import (join_forest, NN, NS, SN, RELATIONS, by_gap, edu_words, gap_means, gold_tree,
                                 merge_siblings, pair_features, symmetric_graph)

KINDS = ("Claim", "Evidence")


def node(a, b, c, d, nuclearity, name):
    return a, b, c, d, nuclearity, name, np.eye(18)[RELATIONS.index(name)]


class SpanTest(unittest.TestCase):
    def test_punctuation_after_the_bracket_stays_outside_and_repeats_keep_their_position(self):
        words = "it works . so it works .".split()
        gold = [(0, 2, "Claim"), (4, 6, "Evidence")]
        self.assertEqual(read_components(words, annotate(words, gold), KINDS), gold)
        self.assertEqual(read_components(words, "it works . so [ it works | Evidence ] .", KINDS), [gold[1]])

    def test_changed_or_missing_words_do_not_shift_later_spans(self):
        words = "a b c d e f g".split()
        self.assertEqual(read_components(words, "a X d [ e f | Claim ] g", KINDS), [(4, 6, "Claim")])
        self.assertEqual(align(words, words), {i: i for i in range(7)})

    def test_untyped_and_unknown_components_are_dropped(self):
        self.assertEqual(read_components("a b".split(), "[ a ] [ b | Other ]", KINDS), [])

    def test_links_need_both_exact_endpoints_and_keep_direction(self):
        doc = dict(components=[(0, 2, "Claim"), (3, 5, "Evidence")], links=[(1, 0, 1)])
        self.assertEqual(link_target([(0, 2), (3, 5)], doc).tolist(), [[-1, -1], [1, -1]])
        self.assertEqual(link_target([(0, 2), (3, 6)], doc).tolist(), [[-1, -1], [-1, -1]])


class DirectionFreeTest(unittest.TestCase):
    def setUp(self):
        for name, value in (("DIRECTED", False), ("DEVICE", "cpu")):
            self.addCleanup(setattr, aligned_study, name, getattr(aligned_study, name))
            setattr(aligned_study, name, value)

    def test_each_pair_is_scored_once_whatever_the_link_direction(self):
        tree = {"edus": [(0, 2), (2, 4), (4, 6)], "nodes": [node(0, 1, 1, 2, NS, "Cause"), node(0, 2, 2, 3, NN, "Joint")]}
        spans = [(0, 2, "Claim"), (2, 4, "Evidence"), (4, 6, "Evidence")]
        docs = [dict(components=spans, links=links, raw=tree, merged=tree) for links in ([(2, 0, 1)], [(0, 2, 1)])]
        torch.manual_seed(0)
        states = [(torch.randn(6, 8), torch.ones(6, dtype=torch.long))] * 2
        data = aligned_study.Split(docs, states, [spans] * 2, *aligned_study.profiles(docs))
        doc, probability, gold, _ = aligned_study.score(aligned_study.Scorer("direct", 8, 2), data, 1)
        self.assertEqual(doc.tolist(), [0, 0, 0, 1, 1, 1])
        self.assertEqual(gold.tolist(), [-1, 1, -1] * 2)
        np.testing.assert_allclose(probability[:3], probability[3:], rtol=1e-5)


class DropDirectionTest(unittest.TestCase):
    def test_the_more_probable_direction_supplies_the_label(self):
        # Pairs (0,1), (0,2), (1,0), (1,2), (2,0), (2,1), then a second document with two components.
        doc = np.array([0] * 6 + [1] * 2)
        p = np.array([.2, .1, .9, .4, .3, .6, .7, .8])
        gold = np.array([1, -1, -1, -1, 0, -1, -1, 1])
        kind = np.array([0, 0, 1, 0, 0, 1, 0, 1])
        d, g, k, on = drop_direction(doc, p, gold, kind, p > .5)
        self.assertEqual((d.tolist(), g.tolist(), k.tolist(), on.tolist()),
                         ([0, 0, 0, 1], [1, 0, -1, 1], [1, 0, 1, 1], [True, False, True, True]))


class TreeTest(unittest.TestCase):
    def test_joined_paragraphs_keep_their_own_ancestors(self):
        part = {"edus": [(0, 1), (1, 3)], "nodes": [node(0, 1, 1, 2, NN, "Joint")]}
        joined = join_forest([part, part], [0, 3])
        self.assertEqual(joined["edus"], [(0, 1), (1, 3), (3, 4), (4, 6)])
        graph = symmetric_graph(joined["nodes"], 4)
        self.assertEqual((graph[0, 0, 1], graph[0, 2, 3], graph[:, 1, 2].sum()), (1, 1, 0))

    def test_edus_cover_all_words_despite_spacing_and_literal_newlines(self):
        words = "He left , and she ( his boss ) stayed .".split()
        edus, exact = edu_words(["\\nHe left,", "and she (his boss) stayed."], words)
        self.assertEqual((edus, exact), ([(0, 3), (3, 11)], True))

    def test_merge_shifts_later_units_and_repeats_until_stable(self):
        nodes = [node(0, 1, 1, 2, NN, "Same-Unit"), node(0, 2, 2, 3, NS, "Attribution"),
                 node(0, 3, 3, 4, SN, "Cause")]
        texts, kept = merge_siblings(list("abcd"), nodes)
        self.assertEqual(texts, ["a b c", "d"])
        self.assertEqual([n[:6] for n in kept], [(0, 1, 1, 2, SN, "Cause")])

    def test_relabel_keeps_the_tree_partition_and_the_multiset_of_weights(self):
        nodes = [node(0, 1, 1, 2, NN, "Joint"), node(0, 2, 2, 3, NS, "Cause")]
        full, swapped = symmetric_graph(nodes, 3), symmetric_graph(nodes, 3, np.array([1, 0]))
        self.assertEqual((full[0, 0, 1], full[1, 0, 2], full[1, 1, 2]), (1, 1, 1))
        self.assertEqual((swapped[1, 0, 1], swapped[0, 0, 2], swapped[0, 1, 2]), (1, 1, 1))
        np.testing.assert_array_equal(swapped, swapped.transpose(0, 2, 1))

    def test_pair_features_mark_the_satellite_in_both_directions(self):
        grid = pair_features([node(0, 1, 1, 2, NS, "Cause")], 2)
        self.assertEqual((grid[18, 0, 1], grid[19, 1, 0], grid[19, 0, 1]), (1, 1, 0))
        pairs = project(grid, edu_shares([(0, 2), (2, 4), (1, 3)], [(0, 2), (2, 4)]))
        self.assertEqual((pairs[2, 0, 1], pairs[22, 0, 1], pairs[2, 0, 2], pairs[22, 0, 2]), (1, 0, .5, .5))

    def test_signed_distance_profile_keeps_order_and_pools_long_gaps(self):
        grid = np.zeros((1, 3, 3), dtype=np.float32)
        grid[0, 0, 1], grid[0, 0, 2] = 1, .5
        means, _ = gap_means([grid], True, limit=1)
        self.assertEqual(by_gap(means, 4, True)[0, 0].tolist(), [0, .5, .5, .5])
        self.assertEqual(by_gap(means, 4, True)[0, 3].tolist(), [0, 0, 0, 0])

    def test_gold_tree_attaches_the_nearest_satellite_first(self):
        text = """<rst><header><relations><rel name="cause" type="rst"/><rel name="list" type="multinuc"/>
        </relations></header><body><segment id="1" parent="2" relname="cause">a</segment>
        <segment id="2" parent="5" relname="list">b</segment><segment id="3" parent="2" relname="concession">c</segment>
        <segment id="4" parent="5" relname="list">d</segment><group id="5" type="multinuc"/></body></rst>"""
        with TemporaryDirectory() as tmp:
            path = Path(tmp, "x.rs3")
            path.write_text(text)
            found = [n[:6] for n in gold_tree(path)]
        self.assertEqual(found, [(0, 1, 1, 2, SN, "Cause"), (0, 2, 2, 3, NS, "Contrast"), (0, 3, 3, 4, NN, "Joint")])


class ScoreTest(unittest.TestCase):
    def test_weights_equal_repeating_documents_and_missed_links_lower_precision(self):
        p, hit = np.array([.9, .8, .7, .6]), np.array([1, 0, 1, 1], dtype=bool)
        group, links = np.array([0, 1, 1, 0]), np.array([3, 2])
        ap, f1 = weighted_scores(p, hit, p > .65, group, links, np.array([[1, 1], [2, 0]]))
        self.assertAlmostEqual(ap[0], average_precision(p, hit, 5), places=4)
        self.assertAlmostEqual(ap[1], 100 * 4 / 6, places=4)
        np.testing.assert_allclose(f1, [100 * 4 / 8, 100 * 4 / 8])

    def test_interval_includes_seed_variation(self):
        rng = np.random.default_rng(0)
        table = np.zeros((2, len(ARMS), 3, 10, 2001))
        table[:, ARMS.index("full")] = rng.normal(0, 3, (1, 3, 10, 1))
        gap = summarize(table, dict(arms=list(ARMS), seeds=list(range(10)), groups=1, links=1,
                                    reachable=[1]))["metrics"]["ap"]["contrasts"]["full-distance"]
        self.assertEqual(gap["ci_documents"][0], gap["ci_documents"][1])
        self.assertGreater(gap["ci"][1] - gap["ci"][0], 1)
        self.assertEqual(seed_mean(np.array([[[1.], [3.]]]), np.array([[[2.], [0.]]])).item(), 1)


if __name__ == "__main__":
    unittest.main()
