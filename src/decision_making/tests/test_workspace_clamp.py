# AI attribution: generated with AI coding assistance (OpenAI Codex) and reviewed by the team. See ATTRIBUTION.md.
"""Hardware-free workspace adaptation checks (unittest, NumPy only)."""
import unittest
from decision_making.hardware.workspace import runtime_limits, constrain_target
from decision_making.hardware.policy import Policy
from pathlib import Path


class WorkspaceClampTests(unittest.TestCase):
    def setUp(self):
        self.model = dict(interface='interception_2d_v3', x_min=.059864,
                          x_max=.603076, y_min=.0367, y_max=.6423,
                          defense_y=.207645)
        self.hardware = dict(xmin=59.864, xmax=603.076, ymin=60.245, ymax=634.445)

    def test_strict_default_rejects_mismatch(self):
        with self.assertRaisesRegex(ValueError, 'trained XY'):
            runtime_limits(self.model, self.hardware)

    def test_intersection_and_unchanged_model_mapping(self):
        original = dict(self.model)
        limits = runtime_limits(self.model, self.hardware, True)
        self.assertEqual(self.model, original)
        self.assertEqual(limits['y_min'], .060245)
        self.assertEqual(limits['y_max'], .634445)
        self.assertEqual(constrain_target([.3, .0367], limits), [.3, .060245])
        self.assertEqual(constrain_target([.3, .6423], limits), [.3, .634445])
        self.assertEqual(constrain_target([.3, .2], limits), [.3, .2])
        self.assertEqual(constrain_target([-1, 2], limits), [.059864, .634445])

    def test_rejects_disjoint_invalid_or_unreachable_parking(self):
        for changes in (dict(ymin=700, ymax=800), dict(ymin=300),
                        dict(xmin=float('nan')), dict(ymin=700, ymax=600)):
            with self.assertRaises(ValueError):
                runtime_limits(self.model, dict(self.hardware, **changes), True)
        with self.assertRaises(ValueError):
            constrain_target([.3, float('nan')], self.model)

    def test_bundled_actor_mapping_preserved(self):
        path = Path(__file__).resolve().parents[3]/'models/other_runs/misc/interception_2d_slow.npz'
        policy = Policy(path)
        before = policy.target([0., -1.])
        limits = runtime_limits(policy.meta, self.hardware, True)
        self.assertEqual(policy.target([0., -1.]), before)
        self.assertEqual(before[1], .0367)
        self.assertEqual(constrain_target(before, limits)[1], .060245)


if __name__ == '__main__':
    unittest.main()
