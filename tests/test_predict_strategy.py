import csv
import io
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import predict_strategy


def draw(issue, draw_date, numbers, special=49, waves=None):
    waves = waves or ["red", "blue", "green", "red", "blue", "green"]
    row = {
        "issue": str(issue),
        "date": draw_date,
        "special": special,
        "z_special": "馬",
        "w_special": "green",
        "e_special": "金",
    }
    for index, number in enumerate(numbers, start=1):
        row[f"n{index}"] = number
        row[f"z{index}"] = "馬"
        row[f"w{index}"] = waves[index - 1]
        row[f"e{index}"] = "金"
    return row


def make_draws():
    return [
        draw(3, "2024-01-03", [1, 12, 23, 30, 38, 47], special=49),
        draw(1, "2024-01-01", [2, 11, 22, 31, 40, 49], special=48),
        draw(2, "2024-01-02", [3, 14, 21, 32, 39, 46], special=45),
        draw(4, "2024-01-04", [4, 13, 24, 33, 42, 45], special=44),
    ]


def write_csv(path, rows):
    columns = list(predict_strategy.REQUIRED_COLUMNS)
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


class PredictStrategyTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.temp_path = Path(self.temp_dir.name)

    def test_load_draws_sorts_chronologically_and_preserves_utf8(self):
        path = self.temp_path / "draws.csv"
        write_csv(path, make_draws())

        loaded = predict_strategy.load_draws(path)

        self.assertEqual([row["issue"] for row in loaded], ["1", "2", "3", "4"])
        self.assertEqual(loaded[0]["z1"], "馬")
        self.assertEqual(loaded[0]["e1"], "金")
        self.assertEqual(loaded[0]["w1"], "red")

    def test_load_draws_reports_missing_columns(self):
        path = self.temp_path / "incomplete.csv"
        path.write_text("issue,date,n1\n", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "missing required columns"):
            predict_strategy.load_draws(path)

    def test_walk_forward_scores_use_only_prior_draws(self):
        rows = make_draws()
        seen_issues = []
        real_compute_scores = predict_strategy.compute_scores

        def tracking_scorer(training, *args, **kwargs):
            seen_issues.append([row["issue"] for row in training])
            return real_compute_scores(training, *args, **kwargs)

        with (
            mock.patch.object(predict_strategy, "compute_scores", tracking_scorer),
            mock.patch.object(
                predict_strategy,
                "generate_candidates",
                side_effect=lambda scores, wave_mapping, count, rng: [
                    (1, 12, 23, 30, 38, 47)
                ] * count,
            ),
        ):
            result = predict_strategy.run_backtest(rows, 2, count=1, seed=7)

        self.assertEqual(seen_issues, [["1", "2"], ["1", "2", "3"]])
        self.assertEqual(
            [item["issue"] for item in result["evaluations"]], ["3", "4"]
        )
        self.assertTrue(
            all(
                target not in evaluation["training_issues"]
                for target, evaluation in zip(("3", "4"), result["evaluations"])
            )
        )

    def test_balanced_filter_boundaries(self):
        cases = [
            ((1, 12, 23, 30, 38, 47), True),  # odd=3, small=3, sum=151
            ((2, 12, 23, 30, 38, 47), True),  # odd=2
            ((1, 11, 23, 31, 38, 48), True),  # odd=4
            ((1, 24, 30, 38, 41, 47), True),  # small=2
            ((1, 12, 23, 24, 30, 47), True),  # small=4
            ((2, 12, 24, 30, 38, 47), False),  # odd=1
            ((1, 11, 23, 25, 38, 47), False),  # odd=5
            ((1, 25, 30, 38, 41, 47), False),  # small=1
            ((2, 3, 20, 21, 23, 49), False),  # small=5
            ((2, 4, 6, 8, 10, 12), False),  # all even
            ((1, 2, 25, 26, 27, 34), True),  # inclusive sum lower boundary
            ((1, 24, 38, 39, 40, 43), True),  # inclusive sum upper boundary
            ((1, 2, 25, 26, 27, 33), False),  # sum below range
            ((1, 24, 38, 39, 40, 44), False),  # sum above range
        ]
        for numbers, expected in cases:
            with self.subTest(numbers=numbers):
                mapping = {
                    number: ("red" if number % 3 == 0 else "blue")
                    for number in numbers
                }
                mapping[47] = "green"
                self.assertIs(predict_strategy.passes_filters(numbers, mapping), expected)

    def test_colour_filter_requires_two_waves_and_32_is_green(self):
        numbers = (1, 12, 23, 30, 38, 47)
        one_wave = {number: "red" for number in numbers}
        two_waves = dict(one_wave)
        two_waves[47] = "green"

        self.assertFalse(predict_strategy.passes_filters(numbers, one_wave))
        self.assertTrue(predict_strategy.passes_filters(numbers, two_waves))
        self.assertEqual(predict_strategy.infer_wave_mapping([])[32], "green")

    def test_seeded_cli_output_is_deterministic(self):
        rows = sorted(make_draws(), key=lambda row: (row["date"], int(row["issue"])))
        waves = {number: ("red" if number % 2 else "blue") for number in range(1, 50)}
        outputs = []
        with (
            mock.patch.object(predict_strategy, "load_draws", return_value=rows),
            mock.patch.object(
                predict_strategy, "infer_wave_mapping", return_value=waves
            ),
        ):
            for _ in range(2):
                output = io.StringIO()
                with mock.patch("sys.stdout", output):
                    status = predict_strategy.main(["--seed", "123", "--count", "3"])
                self.assertEqual(status, 0)
                outputs.append(output.getvalue())

        self.assertEqual(outputs[0], outputs[1])

    def test_banker_system_expands_six_lines_and_reports_stakes(self):
        scores = {number: float(number) for number in range(1, 50)}
        banker, legs, tickets = predict_strategy.generate_banker_tickets(scores)

        self.assertEqual(banker, 49)
        self.assertEqual(legs, (48, 47, 46, 45, 44, 43))
        self.assertEqual(len(tickets), 6)
        self.assertEqual(len(set(tickets)), 6)
        self.assertTrue(
            all(
                len(ticket) == 6 and banker in ticket and len(set(ticket)) == 6
                for ticket in tickets
            )
        )
        self.assertEqual(
            {frozenset(ticket) - {banker} for ticket in tickets},
            {
                frozenset(legs) - {leg}
                for leg in legs
            },
        )

        output = io.StringIO()
        with (
            mock.patch.object(predict_strategy, "load_draws", return_value=make_draws()),
            mock.patch.object(predict_strategy, "compute_scores", return_value=scores),
            mock.patch("sys.stdout", output),
        ):
            status = predict_strategy.main(["--banker"])

        self.assertEqual(status, 0)
        self.assertIn("膽 (Banker): 49", output.getvalue())
        self.assertIn("配腳 (Legs): 48 47 46 45 44 43", output.getvalue())
        self.assertIn("6 x HK$5 = HK$30", output.getvalue())
        self.assertIn("6 x HK$10 = HK$60", output.getvalue())
        self.assertEqual(output.getvalue().count("\n"), 11)

    def test_include_special_updates_frequency_and_gap_scores(self):
        rows = [
            draw(1, "2024-01-01", [1, 2, 3, 4, 5, 6], special=49),
            draw(2, "2024-01-02", [1, 2, 3, 4, 5, 6], special=48),
        ]
        without_special = predict_strategy.compute_scores(rows, decay=1, gap_weight=0)
        with_special = predict_strategy.compute_scores(
            rows, decay=1, gap_weight=0, include_special=True
        )
        self.assertGreater(with_special[49], without_special[49])
        self.assertLess(with_special[1], without_special[1])

        without_special_gap = predict_strategy.compute_scores(
            rows, decay=1, gap_weight=1
        )
        with_special_gap = predict_strategy.compute_scores(
            rows, decay=1, gap_weight=1, include_special=True
        )
        self.assertLess(with_special_gap[49], without_special_gap[49])


if __name__ == "__main__":
    unittest.main()
