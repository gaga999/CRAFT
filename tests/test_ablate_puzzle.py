"""Button statistics of the puzzle ablation script."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from ablate_puzzle import summarize


def press(button, left):
    return [0, {"pressed": [button], "left": left}]


class SummarizeTest(unittest.TestCase):
    def test_first_press_is_not_judged(self):
        rows = [
            {"success": True, "events": [press(0, 2), press(4, 1), press(8, 0)]},
            {"success": False, "events": [press(3, 1), press(3, 2)]},
            {"success": False, "events": []},
        ]
        result = summarize(rows)
        self.assertEqual(result["success"], 33.3)
        self.assertEqual(result["correct_presses"], 66.7)
        self.assertEqual(result["repeats"], 20.0)
        self.assertEqual(result["presses_per_episode"], 1.7)


if __name__ == "__main__":
    unittest.main()
