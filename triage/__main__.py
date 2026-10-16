import argparse
from dataclasses import asdict
import json
from math import ceil
from statistics import median
import sys
from time import perf_counter

from triage.bootstrap import create_screen, load_cases
from triage.domain import Route


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("check", "benchmark"))
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
    screen = create_screen()

    if args.command == "check":
        print(json.dumps(asdict(screen.run(sys.stdin.read(8001)))))
        return 0
    if not 1 <= args.repetitions <= 50:
        parser.error("Use 1 to 50 repetitions.")

    cases = load_cases()
    screen.run(cases[0]["text"])
    elapsed = []
    mismatches = false_negatives = 0
    for _ in range(args.repetitions):
        for case in cases:
            started = perf_counter()
            result = screen.run(case["text"])
            elapsed.append((perf_counter() - started) * 1000)
            expected = Route(case["expected_route"])
            mismatches += result.route is not expected
            false_negatives += expected is Route.HOLD and result.route is Route.ELIGIBLE

    elapsed.sort()
    print(
        json.dumps(
            {
                "samples": len(elapsed),
                "cases": len(cases),
                "min_input_chars": min(len(case["text"]) for case in cases),
                "max_input_chars": max(len(case["text"]) for case in cases),
                "concurrency": 1,
                "mismatches": mismatches,
                "unsafe_releases": false_negatives,
                "warm_p50_ms": round(median(elapsed), 3),
                "warm_p95_ms": round(elapsed[ceil(len(elapsed) * 0.95) - 1], 3),
            },
            indent=2,
        )
    )
    return int(mismatches != 0)


if __name__ == "__main__":
    raise SystemExit(main())
