import unittest

from rl.train_q_policy import Trial, brightness_state, reward_for, train_q_policy


class QPolicyTests(unittest.TestCase):
    def test_brightness_bins(self) -> None:
        self.assertEqual(brightness_state(20), "dark")
        self.assertEqual(brightness_state(120), "normal")
        self.assertEqual(brightness_state(220), "bright")

    def test_false_acceptance_has_strongest_penalty(self) -> None:
        false_accept = reward_for(score=90, label=0, threshold=80)
        false_reject = reward_for(score=70, label=1, threshold=80)
        self.assertLess(false_accept, false_reject)

    def test_policy_uses_supported_thresholds(self) -> None:
        trials = [
            Trial(92, 1, 45), Trial(88, 1, 45), Trial(72, 0, 45),
            Trial(90, 1, 130), Trial(86, 1, 130), Trial(76, 0, 130),
            Trial(94, 1, 210), Trial(89, 1, 210), Trial(74, 0, 210),
        ]
        policy = train_q_policy(trials, episodes=40, seed=7)
        for threshold in policy["threshold_by_brightness"].values():
            self.assertIn(threshold, (65.0, 70.0, 75.0, 80.0, 85.0, 90.0))
        self.assertEqual(policy["consecutive_frames"], 3)


if __name__ == "__main__":
    unittest.main()

