"""Portable policy and paired learning checks using synthetic observations."""

import math
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from frozen_agent import nav_policy as nav
from frozen_agent import timing
from frozen_agent.learning import advantage, paired_navigation, terminal_score, update


class FeedbackTest(unittest.TestCase):
    def test_episode_measurement(self):
        self.assertEqual(terminal_score(True, 200_000), 0.875)
        self.assertEqual(terminal_score(False, 200_000), -0.125)
        self.assertIsNone(terminal_score(True, 0))
        self.assertIsNone(terminal_score(None, 20))
        with self.assertRaises(ValueError):
            terminal_score(True, -1)

    def test_paired_advantage(self):
        self.assertEqual(advantage(1, 0, 900, 10), 1)
        self.assertEqual(advantage(0, 1, 10, 900), -1)
        self.assertEqual(advantage(0, 0, 10, 900), 0)
        self.assertEqual(advantage(1, 1, 50, 150), 0.25)
        self.assertEqual(advantage(1, 1, 0, 0), 0)
        with self.assertRaises(ValueError):
            advantage(1, 2, 5, 1)

    def test_shared_step_cap(self):
        w = {"candidate": [1.0], "category": [1.0], "gate": [3.0]}
        g = {"candidate": [3.0], "category": [4.0]}
        out, detail = paired_navigation(w, g, 0, 1, 20, 50)
        self.assertEqual(detail, dict(grad_norm=5.0, clipped=True, scale=-0.1, value=-1.0))
        self.assertAlmostEqual(out["candidate"][0], 0.7)
        self.assertAlmostEqual(out["category"][0], 0.6)
        self.assertEqual(out["gate"], [3.0])
        self.assertEqual(w["category"], [1.0])
        self.assertEqual(update(w, g, 0.0)[0], w)
        with self.assertRaises(ValueError):
            update(w, {"category": []}, 1.0)


def follow(relation, dst, **fields):
    return dict(kind="FOLLOW", edge=dict(relation=relation, dst=dst, **fields))


class JointPolicyTest(unittest.TestCase):
    def setUp(self):
        self.base = [{"kind": "SKIP"}, {"kind": "END"},
                     follow("task_mentions_app", "app:music")]

    def test_category_count_correction_and_read_prior(self):
        a = self.base + [follow("task_mentions_app", "app:notes")]
        s = nav.score_step(a, [{}] * 4, {}, nav.zeros())
        for actual, expected in zip(s["probability"], [0.1, 0.1, 0.4, 0.4]):
            self.assertAlmostEqual(actual, expected)
        self.assertEqual(nav.choose_action(s, random.Random(1)), 1)
        later = nav.score_step(a, [{}] * 4, {}, nav.zeros(), before_read=False)
        self.assertAlmostEqual(later["probability"][0], 1 / 3)

    def test_shared_goal_and_recovery_priors(self):
        actions = self.base + [follow("memory_episode", "case:previous"),
                               follow("verified_field_source", "tool:music.list", condition_match=True)]
        contexts = [{}, {}, {}, {"goal": 0.75}, {"task_rel": 0.5}]
        s = nav.score_step(actions, contexts, {}, nav.zeros())
        p = s["probability"]
        self.assertAlmostEqual(p[3] / p[2], math.exp(2))
        self.assertAlmostEqual(p[4] / p[2], math.exp(2))
        self.assertEqual(s["xf"][4][nav.BASE.index("feedback_fail_x_hit")], 1.0)

    def test_exported_features_and_score_gradient(self):
        actions = self.base + [follow("memory_episode", "case:previous")]
        contexts = [{}, {}, {}, {"goal": 0.4, "node_tokens": {"note"}, "read": True}]
        w = nav.zeros()
        w["category"][3] = 0.4
        w["candidate"][-1] = -0.3
        s = nav.score_step(actions, contexts, {"feedback_seen": 1}, w,
                           task_tokens={"query"}, feedback_tokens={"ok"})
        labels = [nav.category_of(a) for a in actions]

        def replay():
            return nav.score_features(s["xf"], s["xc"], labels, w)["probability"]

        self.assertEqual(s["probability"], replay())
        self.assertEqual(len(s["xc"][0]), 172)
        self.assertEqual(len(s["xf"][0]), 596)
        self.assertEqual(s["xf"][3][16:272], s["xf"][3][272:528])
        self.assertTrue(any(s["xf"][3][528:592]))
        grad = nav.gradient_for(s, 3)
        for block, i in (("category", 3), ("candidate", -1)):
            base = w[block][i]
            h = 1e-6
            w[block][i] = base + h
            hi = math.log(replay()[3])
            w[block][i] = base - h
            lo = math.log(replay()[3])
            w[block][i] = base
            self.assertAlmostEqual((hi - lo) / (2 * h), grad[block][i], places=8)


class TimingTest(unittest.TestCase):
    def test_context_and_replicated_efficiency(self):
        key = timing.context_key("notes.add", "heading", ["title", "name"])
        self.assertEqual(key, timing.context_key("notes.add", "heading", ["name", "title"]))
        record = dict(key=key, kind="review", both=True, win=0, eff=0.03)

        def decision(*records):
            return timing.value(records, "review", key)["decision"]

        self.assertEqual(decision(record), 0)
        self.assertEqual(decision(record, record), 1)
        self.assertEqual(decision(record, dict(record, eff=0.025)), 0)
        self.assertEqual(decision(record, dict(record, kind="early")), 0)
        self.assertEqual(decision(record, dict(record, key="other")), 0)
        loss = dict(record, both=False, win=-1, eff=0)
        self.assertEqual(decision(record, record, loss), -1)
        self.assertEqual(decision(record, record, loss, dict(loss, win=1)), 0)

    def test_control_and_intervention_rules(self):
        positive = dict(decision=1)
        gap = dict(required=False)
        self.assertFalse(timing.review_action("B", gap, positive))
        self.assertFalse(timing.review_action("C0", gap, positive))
        self.assertTrue(timing.review_action("R", gap, positive))
        self.assertTrue(timing.review_action("L", gap, dict(decision=-1)))
        opportunity = dict(ready=True, fit=0.2, known=False, used=False)
        self.assertTrue(timing.early_action("R", positive, **opportunity))
        self.assertFalse(timing.early_action("R", dict(decision=0), **opportunity))
        self.assertTrue(timing.early_action("E", dict(decision=0), **opportunity))
        self.assertFalse(timing.early_action("E", positive, **opportunity, already_offered=True))
        self.assertFalse(timing.early_action("E", positive, **dict(opportunity, fit=0.199)))

    def test_matched_credit_and_ambiguous_interventions(self):
        first = dict(hash="a", response="x", input=500, output=10, kind="draft")
        review = dict(first, hash="b", input=40, kind="review")
        plain = dict(first, hash="c", input=140)
        event = dict(kind="review", key="k", api="notes.add", send=True, calls=1, turn=1)
        l = dict(checker="passed", request_trace=[first, review], gap_events=[event])
        b = dict(checker="passed", request_trace=[first, plain], gap_events=[])

        def prior(summary, turn):
            return summary.get("prefix", "")[:turn]

        bank, diagnostics = timing.update_bank([], {"L": l, "E": l, "B": b}, "trial", prior, {"k"})
        self.assertEqual(len(bank), 1)
        self.assertEqual(bank[0]["eff"], 0.25)
        self.assertEqual(bank[0]["tokens"], [50, 150])
        self.assertEqual(diagnostics[1]["reason"], "identical")
        self.assertEqual(timing.contrast(l, b, "review", prior, set())["reason"],
                         "unobserved_by_writer")
        l["gap_events"].append(dict(event, key="other"))
        self.assertEqual(timing.contrast(l, b, "review", prior, {"k"})["reason"],
                         "no_unique_anchor")


if __name__ == "__main__":
    unittest.main()
