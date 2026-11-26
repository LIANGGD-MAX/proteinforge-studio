# -*- coding: utf-8 -*-
"""自治搜索、跨轮去重、提前安全拒绝与取消行为的离线回归测试。"""

import json
import os
import random
import sys
import tempfile
import threading
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proteinforge import autonomous as AU
from proteinforge import pipeline as PL


def candidate(seq, total=60.0, commercial=60.0, risk="safe", model_ok=True):
    return {
        "sequence": seq,
        "length": len(seq),
        "strategy": "random_de_novo",
        "strategy_label": "随机从头设计",
        "model": {"ok": model_ok, "method_label": "测试模型", "structure": {"large": [0] * 100}},
        "energy": {"ok": True, "total_energy": -10.0, "structure": {"large": [0] * 100}},
        "function": {"ok": True, "category": "测试功能"},
        "safety": {"ok": True, "risk_level": risk},
        "score": {
            "parts": {"design": 70.0, "functional": 50.0, "developability": 65.0},
            "total_score": total,
            "commercial_score": commercial,
            "risk_level": risk,
        },
        "recommendation": "推荐",
    }


class FakeRunner:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return {"ok": True, "ranked": outcome}


class AutonomousSearchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.state_path = os.path.join(self.temp.name, "state.json")

    def tearDown(self):
        self.temp.cleanup()

    def config(self, **changes):
        values = {
            "batch_size": 2,
            "min_length": 10,
            "max_length": 10,
            "state_path": self.state_path,
            "max_rounds": 5,
            "stagnation_rounds": 5,
        }
        values.update(changes)
        return AU.AutonomousConfig(**values)

    def test_stops_at_target_and_advances_seed(self):
        runner = FakeRunner([
            [candidate("AAAAAAAAAA", 60.0, 60.0)],
            [candidate("CCCCCCCCCC", 80.0, 75.0)],
        ])
        result = AU.run_autonomous_search(self.config(), runner=runner)
        self.assertTrue(result["ok"])
        self.assertEqual(result["stop_reason"], "target_met")
        self.assertEqual(result["rounds"], 2)
        self.assertEqual(result["best_candidate"]["sequence"], "CCCCCCCCCC")
        self.assertEqual(runner.calls[0]["seed"], 42 + 1000003)
        self.assertEqual(runner.calls[1]["seed"], 42 + 2 * 1000003)
        self.assertIn("AAAAAAAAAA", runner.calls[1]["exclude_sequences"])
        with open(self.state_path, "r", encoding="utf-8") as handle:
            saved = json.load(handle)
        self.assertNotIn("structure", saved["best_candidate"]["model"])
        self.assertNotIn("structure", saved["best_candidate"]["energy"])

    def test_resume_keeps_history_and_best(self):
        first = FakeRunner([[candidate("AAAAAAAAAA", 70.0, 65.0)]])
        result = AU.run_autonomous_search(self.config(max_rounds=1), runner=first)
        self.assertEqual(result["stop_reason"], "max_rounds")
        second = FakeRunner([[candidate("GGGGGGGGGG", 60.0, 55.0)]])
        result = AU.run_autonomous_search(
            self.config(max_rounds=2, resume=True), runner=second)
        self.assertEqual(result["rounds"], 2)
        self.assertEqual(result["evaluated_candidates"], 2)
        self.assertEqual(result["best_candidate"]["sequence"], "AAAAAAAAAA")
        self.assertIn("AAAAAAAAAA", second.calls[0]["exclude_sequences"])

    def test_high_unknown_and_model_failure_cannot_become_best(self):
        runner = FakeRunner([
            [candidate("AAAAAAAAAA", 99.0, 99.0, risk="high"),
             candidate("CCCCCCCCCC", 99.0, 99.0, risk="unknown"),
             candidate("GGGGGGGGGG", 99.0, 99.0, model_ok=False)],
            [candidate("TTTTTTTTTT", 80.0, 75.0, risk="low")],
        ])
        result = AU.run_autonomous_search(self.config(), runner=runner)
        self.assertTrue(result["ok"])
        self.assertEqual(result["best_candidate"]["sequence"], "TTTTTTTTTT")
        self.assertEqual(result["evaluated_candidates"], 4)
        self.assertEqual(len(result["ranked"]), 1)

    def test_retries_transient_failures(self):
        runner = FakeRunner([
            RuntimeError("temporary"),
            RuntimeError("temporary"),
            [candidate("AAAAAAAAAA", 80.0, 75.0)],
        ])
        result = AU.run_autonomous_search(
            self.config(max_consecutive_failures=3), runner=runner)
        self.assertTrue(result["ok"])
        self.assertEqual(len(runner.calls), 3)

    def test_stops_after_consecutive_failures(self):
        runner = FakeRunner([RuntimeError("down") for _ in range(3)])
        result = AU.run_autonomous_search(self.config(), runner=runner)
        self.assertEqual(result["stop_reason"], "consecutive_failures")
        self.assertEqual(result["rounds"], 3)

    def test_stops_after_stagnation(self):
        runner = FakeRunner([
            [candidate("AAAAAAAAAA", 60.0, 60.0)],
            [candidate("CCCCCCCCCC", 60.0, 60.0)],
            [candidate("GGGGGGGGGG", 60.0, 60.0)],
        ])
        result = AU.run_autonomous_search(
            self.config(stagnation_rounds=2), runner=runner)
        self.assertEqual(result["stop_reason"], "stagnation")
        self.assertEqual(result["rounds"], 3)

    def test_stop_event_prevents_new_round(self):
        stop = threading.Event()
        stop.set()
        runner = FakeRunner([[candidate("AAAAAAAAAA", 80.0, 75.0)]])
        result = AU.run_autonomous_search(self.config(), runner=runner, stop_event=stop)
        self.assertEqual(result["stop_reason"], "stopped")
        self.assertEqual(result["rounds"], 0)
        self.assertEqual(runner.calls, [])

    def test_invalid_state_is_not_silently_reset(self):
        with open(self.state_path, "w", encoding="utf-8") as handle:
            handle.write("{broken")
        with self.assertRaises(json.JSONDecodeError):
            AU.run_autonomous_search(
                self.config(resume=True), runner=FakeRunner([]))


class PipelineSearchSafetyTests(unittest.TestCase):
    def test_cys_count_can_be_reduced(self):
        rng = random.Random(1)
        self.assertEqual(PL._force_cys_count("CCCCAAAA", 0, rng).count("C"), 0)
        self.assertEqual(PL._force_cys_count("CCCCAAAA", 2, rng).count("C"), 2)
        self.assertEqual(PL._force_cys_count("AAAAAAAA", 2, rng).count("C"), 2)

    def test_excluded_sequences_are_not_regenerated(self):
        first = PL.generate_candidates(n_candidates=4, min_length=20, max_length=20, seed=9)
        second = PL.generate_candidates(
            n_candidates=4, min_length=20, max_length=20, seed=9,
            exclude_sequences=[row["sequence"] for row in first])
        self.assertEqual(len(first), 4)
        self.assertEqual(len(second), 4)
        self.assertFalse({row["sequence"] for row in first} &
                         {row["sequence"] for row in second})

    def test_high_risk_candidate_is_rejected_before_modeling(self):
        screened = {"ok": True, "risk_level": "high", "hits": [], "summary": "test"}
        with mock.patch.object(PL.BS, "screen_sequence", return_value=screened), \
                mock.patch.object(PL.SP, "predict_structure") as predict:
            result = PL.run_pipeline(
                n_candidates=1, min_length=10, max_length=10, backend="local", seed=3)
        self.assertTrue(result["ok"])
        self.assertTrue(result["ranked"][0]["rejected"])
        self.assertEqual(result["ranked"][0]["score"]["risk_level"], "high")
        predict.assert_not_called()

    def test_cancel_is_checked_between_stages(self):
        stop = threading.Event()

        def cancel_after_edit(*args, **kwargs):
            stop.set()
            return {}

        safe = {"ok": True, "risk_level": "safe", "hits": [], "summary": "test"}
        with mock.patch.object(PL, "_stage_safety", return_value=safe), \
                mock.patch.object(PL, "_stage_edit", side_effect=cancel_after_edit), \
                mock.patch.object(PL, "_stage_model") as model:
            with self.assertRaises(PL.PipelineCancelled):
                PL.run_pipeline(
                    n_candidates=2, min_length=10, max_length=10,
                    backend="local", seed=3, cancel_event=stop)
        model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
