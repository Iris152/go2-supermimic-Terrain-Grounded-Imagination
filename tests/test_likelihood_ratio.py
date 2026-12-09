# Copyright (c) 2026-2027 zh
"""
内容：
    验证高斯分数梯度的停止梯度边界、方向和基线默认值。

用法：
    PYTHONPATH=. python tests/test_likelihood_ratio.py
"""

import unittest

import torch

from agents.supermimic.config import SuperMimicConfig
from agents.supermimic.imagine import conditional_gaussian_log_probability, likelihood_ratio_loss


class LikelihoodRatioTests(unittest.TestCase):
    def test_score_gradient_increases_probability_of_positive_advantage_sample(self):
        actor = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.zeros_(actor.weight)
        history = torch.tensor([[1.0], [2.0]], requires_grad=True)
        sampled_action = torch.tensor([[0.4], [-0.4]], requires_grad=True)
        advantages = torch.tensor([1.0, -1.0], requires_grad=True)
        survivals = torch.ones(2, requires_grad=True)

        log_probability = conditional_gaussian_log_probability(actor, history, sampled_action, 0.2)
        loss, normalized = likelihood_ratio_loss(log_probability, advantages, survivals, 0.1)
        weight_gradient, *blocked = torch.autograd.grad(
            loss, (actor.weight, history, sampled_action, advantages, survivals), allow_unused=True)

        self.assertLess(float(weight_gradient), 0.0)
        self.assertEqual(blocked, [None] * 4)
        self.assertAlmostEqual(float(normalized.mean()), 0.0)
        self.assertGreater(float(normalized[0]), 0.0)
        self.assertLess(float(normalized[1]), 0.0)

    def test_zero_coefficient_is_baseline_configuration(self):
        config = SuperMimicConfig()
        self.assertEqual(config.likelihood_ratio_coef, 0.0)
        self.assertEqual(config.imagination_action_noise, 0.0)

    def test_later_score_does_not_backpropagate_through_predicted_history(self):
        actor = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.ones_(actor.weight)
        initial_history = torch.tensor([[0.2]])
        first_action = actor(initial_history)
        predicted_history = 3.0 * first_action
        second_action = actor(predicted_history) + 0.1

        log_probability = conditional_gaussian_log_probability(actor, predicted_history, second_action, 0.2)
        action_gradient = torch.autograd.grad(log_probability, first_action, allow_unused=True)[0]

        self.assertIsNone(action_gradient)

    def test_score_function_requires_nonzero_sampling_noise(self):
        with self.assertRaisesRegex(ValueError, "positive imagination_action_noise"):
            SuperMimicConfig(likelihood_ratio_coef=0.1, imagination_action_noise=0.0)


if __name__ == "__main__":
    unittest.main()
