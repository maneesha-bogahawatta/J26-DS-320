import unittest
import torch
from src.cpu_discriminant_study import describe, estimate, fit, predict


class TestDiscriminant(unittest.TestCase):
    def test_prefix(self):
        x = torch.rand(16, 4, 6)
        torch.testing.assert_close(describe(x[:8]), describe(x)[:8])

    def test_unlabelled_excluded(self):
        y = {'a': torch.tensor([0, 1, -1])}
        x = {'a': torch.rand(3, 5)}
        before = estimate(x, y)
        x['a'][2] += 500
        torch.testing.assert_close(before, estimate(x, y))

    def test_missing_class(self):
        with self.assertRaises(ValueError):
            estimate({'a': torch.rand(2, 4)}, {'a': torch.ones(2)})

    def test_group_weights_and_replay(self):
        x = {'a': torch.tensor([[0.], [0.], [3.]]), 'b': torch.tensor([[2.], [4.]])}
        y = {'a': torch.tensor([0, 0, 1]), 'b': torch.tensor([0, 1])}
        params = estimate(x, y)
        torch.testing.assert_close(params[0], torch.tensor([[1.], [3.5]]))
        model = fit(params, .25, .5)
        scores = predict(model, x)
        self.assertEqual(scores[1], predict(model, {'b': x['b']})[0])
        self.assertGreater(scores[0][2], scores[0][0])
