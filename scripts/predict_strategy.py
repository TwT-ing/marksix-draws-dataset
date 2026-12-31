#!/usr/bin/env python3
"""Generate balanced Mark Six number sets and evaluate them walk-forward."""

import argparse
import csv
from itertools import combinations
import random
import secrets
import sys
from collections import Counter
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
NUMBERS = tuple(range(1, 50))
MAIN_COLUMNS = tuple(f"n{i}" for i in range(1, 7))
REQUIRED_COLUMNS = (
    "issue",
    "date",
    *MAIN_COLUMNS,
    "special",
    *(f"z{i}" for i in range(1, 7)),
    "z_special",
    *(f"w{i}" for i in range(1, 7)),
    "w_special",
    *(f"e{i}" for i in range(1, 7)),
    "e_special",
)
MAX_ATTEMPTS = 10_000


def _issue_key(issue):
    return (0, int(issue)) if issue.isdigit() else (1, issue)


def sort_draws(draws):
    return sorted(draws, key=lambda draw: (draw["date"], _issue_key(draw["issue"])))


def load_draws(path):
    """Load and validate a CSV, returning draws ordered by date then issue."""
    try:
        with Path(path).open(encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames is None:
                raise ValueError(f"{path}: CSV is missing its header row")
            missing = [column for column in REQUIRED_COLUMNS if column not in reader.fieldnames]
            if missing:
                raise ValueError(f"{path}: missing required columns: {', '.join(missing)}")

            draws = []
            for line_number, row in enumerate(reader, start=2):
                if None in row:
                    raise ValueError(f"{path}: row {line_number} has more values than the header")
                missing_values = [
                    column for column in REQUIRED_COLUMNS
                    if row.get(column) is None or not row[column].strip()
                ]
                if missing_values:
                    raise ValueError(
                        f"{path}: row {line_number} is missing values for "
                        f"{', '.join(missing_values)}"
                    )
                try:
                    date.fromisoformat(row["date"])
                    numbers = [int(row[column]) for column in (*MAIN_COLUMNS, "special")]
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"{path}: row {line_number} has an invalid date or draw number"
                    ) from exc
                if any(number not in NUMBERS for number in numbers):
                    raise ValueError(f"{path}: row {line_number} has a number outside 1..49")
                if len(set(numbers[:6])) != 6:
                    raise ValueError(f"{path}: row {line_number} has duplicate main numbers")
                waves = [row[f"w{i}"] for i in range(1, 7)] + [row["w_special"]]
                if any(wave not in ("red", "blue", "green") for wave in waves):
                    raise ValueError(f"{path}: row {line_number} has an invalid colour wave")
                draw = dict(row)
                for column, number in zip((*MAIN_COLUMNS, "special"), numbers):
                    draw[column] = number
                draws.append(draw)
    except OSError as exc:
        raise ValueError(f"Unable to read dataset {path}: {exc}") from exc

    if not draws:
        raise ValueError(f"{path}: dataset contains no draw rows")
    return sort_draws(draws)


def compute_scores(draws, decay=0.95, gap_weight=0.2, include_special=False):
    """Return normalized scores using only the supplied, prior draws."""
    if not 0 < decay <= 1:
        raise ValueError("decay must be greater than 0 and at most 1")
    if not 0 <= gap_weight <= 1:
        raise ValueError("gap-weight must be between 0 and 1")

    frequency = {number: 0.0 for number in NUMBERS}
    last_seen = {number: None for number in NUMBERS}
    for draw_index, draw in enumerate(draws):
        age_weight = decay ** (len(draws) - 1 - draw_index)
        values = [draw[column] for column in MAIN_COLUMNS]
        if include_special:
            values.append(draw["special"])
        for value in values:
            number = int(value)
            frequency[number] += age_weight
            last_seen[number] = draw_index

    frequency_total = sum(frequency.values())
    if frequency_total:
        frequency = {number: value / frequency_total for number, value in frequency.items()}
    else:
        frequency = {number: 1 / len(NUMBERS) for number in NUMBERS}

    gaps = {
        number: (len(draws) if last_seen[number] is None else len(draws) - 1 - last_seen[number])
        for number in NUMBERS
    }
    maximum_gap = max(gaps.values(), default=0)
    gap_scores = {
        number: (gaps[number] / maximum_gap if maximum_gap else 0.0)
        for number in NUMBERS
    }
    scores = {
        number: (1 - gap_weight) * frequency[number] + gap_weight * gap_scores[number]
        for number in NUMBERS
    }
    total = sum(scores.values())
    return {number: score / total for number, score in scores.items()}


def infer_wave_mapping(draws):
    """Use each number's latest observed training wave."""
    mapping = {}
    for draw in reversed(draws):
        for index, number in enumerate(draw[column] for column in MAIN_COLUMNS):
            mapping.setdefault(int(number), draw[f"w{index + 1}"])
        mapping.setdefault(int(draw["special"]), draw["w_special"])
    # The fixed colour table identifies 32 as green even in short training windows.
    mapping.setdefault(32, "green")
    return mapping


def passes_filters(numbers, wave_mapping):
    odd_count = sum(number % 2 for number in numbers)
    small_count = sum(1 <= number <= 24 for number in numbers)
    total = sum(numbers)
    waves = [wave_mapping.get(number) for number in numbers]
    return (
        odd_count in (2, 3, 4)
        and small_count in (2, 3, 4)
        and 115 <= total <= 185
        and all(wave is not None for wave in waves)
        and len(set(waves)) >= 2
    )


def _weighted_sample(scores, rng):
    remaining = list(NUMBERS)
    weights = [scores[number] for number in remaining]
    selected = []
    for _ in range(6):
        number = rng.choices(remaining, weights=weights, k=1)[0]
        index = remaining.index(number)
        selected.append(number)
        remaining.pop(index)
        weights.pop(index)
    return tuple(sorted(selected))


def generate_candidates(scores, wave_mapping, count=5, rng=None):
    if count < 1:
        raise ValueError("count must be at least 1")
    rng = rng or random.Random()
    candidates = []
    for _ in range(count):
        for _attempt in range(MAX_ATTEMPTS):
            candidate = _weighted_sample(scores, rng)
            if passes_filters(candidate, wave_mapping):
                candidates.append(candidate)
                break
        else:
            raise RuntimeError(
                f"Could not find a balanced candidate in {MAX_ATTEMPTS} attempts; "
                "the training data or constraints may be too restrictive."
            )
    return candidates


def generate_banker_tickets(scores):
    """Choose the top-scoring banker and six legs, then expand the banker system."""
    ranked = sorted(scores, key=lambda number: (-scores[number], number))
    banker = ranked[0]
    legs = tuple(ranked[1:7])
    tickets = [
        tuple(sorted((banker, *leg_selection)))
        for leg_selection in combinations(legs, 5)
    ]
    return banker, legs, tickets


def run_backtest(
    draws,
    n,
    count=5,
    decay=0.95,
    gap_weight=0.2,
    include_special=False,
    seed=None,
):
    draws = sort_draws(draws)
    if n < 1:
        raise ValueError("backtest N must be at least 1")
    if n >= len(draws):
        raise ValueError("backtest N must be smaller than the number of draws")
    seed_base = seed if seed is not None else secrets.randbits(64)
    hit_counts = {"weighted": Counter(), "baseline": Counter()}
    special_hits = {"weighted": 0, "baseline": 0}
    ticket_totals = {"weighted": 0, "baseline": 0}
    evaluations = []

    for offset, target_index in enumerate(range(len(draws) - n, len(draws))):
        training = draws[:target_index]
        target = draws[target_index]
        scores = compute_scores(training, decay, gap_weight, include_special)
        wave_mapping = infer_wave_mapping(training)
        draw_seed = seed_base + offset
        weighted_tickets = generate_candidates(
            scores, wave_mapping, count, random.Random(draw_seed)
        )
        baseline_rng = random.Random(draw_seed)
        baseline_tickets = [
            tuple(sorted(baseline_rng.sample(NUMBERS, 6))) for _ in range(count)
        ]
        actual = {int(target[column]) for column in MAIN_COLUMNS}
        special = int(target["special"])

        for strategy, tickets in (
            ("weighted", weighted_tickets),
            ("baseline", baseline_tickets),
        ):
            for ticket in tickets:
                hits = len(set(ticket) & actual)
                hit_counts[strategy][hits] += 1
                special_hits[strategy] += special in ticket
                ticket_totals[strategy] += 1
        evaluations.append(
            {
                "issue": target["issue"],
                "training_issues": tuple(draw["issue"] for draw in training),
            }
        )

    metrics = {}
    for strategy in ("weighted", "baseline"):
        total_tickets = ticket_totals[strategy]
        metrics[strategy] = {
            "hit_distribution": {
                hits: hit_counts[strategy].get(hits, 0) for hits in range(7)
            },
            "mean_hits": sum(
                hits * amount for hits, amount in hit_counts[strategy].items()
            ) / total_tickets,
            "special_match_rate": special_hits[strategy] / total_tickets,
            "tickets": total_tickets,
        }
    return {"metrics": metrics, "evaluations": evaluations}


def _print_metrics(name, metrics):
    distribution = ", ".join(
        f"{hits}:{metrics['hit_distribution'][hits]}" for hits in range(7)
    )
    print(
        f"{name}: hits [0..6] {{{distribution}}}; "
        f"mean hits/ticket {metrics['mean_hits']:.3f}; "
        f"special match rate {metrics['special_match_rate']:.3%}"
    )


def _print_banker_system(banker, legs, tickets):
    print(f"膽 (Banker): {banker:02d}")
    print(f"配腳 (Legs): {' '.join(f'{number:02d}' for number in legs)}")
    print("Tickets:")
    for index, ticket in enumerate(tickets, start=1):
        print(f"{index}: {' '.join(f'{number:02d}' for number in ticket)}")
    print(f"Half-unit stake: 6 x HK$5 = HK$30")
    print(f"Full-unit stake: 6 x HK$10 = HK$60")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", choices=("hkjc", "macau"), default="hkjc")
    parser.add_argument("--decay", type=float, default=0.95)
    parser.add_argument("--gap-weight", type=float, default=0.2)
    parser.add_argument("--count", type=int, default=5)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--include-special", action="store_true")
    parser.add_argument("--backtest", type=int, metavar="N")
    parser.add_argument(
        "--banker",
        action="store_true",
        help="print one top-scoring banker with six legs (six tickets)",
    )
    args = parser.parse_args(argv)

    try:
        draws = load_draws(ROOT / "data" / f"{args.market}.csv")
        if args.count < 1:
            raise ValueError("--count must be at least 1")
        if args.banker and args.backtest is not None:
            raise ValueError("--banker cannot be combined with --backtest")
        if args.backtest is not None:
            result = run_backtest(
                draws,
                args.backtest,
                args.count,
                args.decay,
                args.gap_weight,
                args.include_special,
                args.seed,
            )
            _print_metrics("Weighted + filtered", result["metrics"]["weighted"])
            _print_metrics("Uniform baseline", result["metrics"]["baseline"])
            print(
                "Draws are independent random events; historical metrics are "
                "for statistical study only."
            )
        else:
            scores = compute_scores(
                draws, args.decay, args.gap_weight, args.include_special
            )
            if args.banker:
                _print_banker_system(*generate_banker_tickets(scores))
            else:
                wave_mapping = infer_wave_mapping(draws)
                rng = random.Random(args.seed)
                for index, candidate in enumerate(
                    generate_candidates(scores, wave_mapping, args.count, rng), start=1
                ):
                    print(f"{index}: {' '.join(f'{number:02d}' for number in candidate)}")
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
