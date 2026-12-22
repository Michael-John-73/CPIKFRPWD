"""Verify all release files and reproduce the archived H4 results from the workbook."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent


def verify_files():
    entries = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    if not entries:
        raise ValueError("SHA256SUMS is empty")
    for entry in entries:
        digest, relative = entry.split("  ", 1)
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError(f"Path outside the package: {relative}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != actual:
            raise ValueError(f"Checksum mismatch: {relative}")
    return len(entries)


def compare(actual, expected, trail="$"):
    """Compare all outputs, allowing small platform variation in floating-point values."""
    if type(actual) is not type(expected):
        raise ValueError(f"Type mismatch at {trail}")
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"Missing or extra fields at {trail}")
        for key in expected:
            compare(actual[key], expected[key], f"{trail}.{key}")
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            raise ValueError(f"List length mismatch at {trail}")
        for index, (a, e) in enumerate(zip(actual, expected)):
            compare(a, e, f"{trail}[{index}]")
    elif isinstance(expected, float):
        if not math.isclose(actual, expected, rel_tol=1e-11, abs_tol=1e-16):
            raise ValueError(f"Different numeric value at {trail}: {actual!r} versus {expected!r}")
    elif actual != expected:
        raise ValueError(f"Different value at {trail}: {actual!r} versus {expected!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the complete replay result to a new file.")
    args = parser.parse_args()

    number_of_files = verify_files()
    replay = runpy.run_path(str(ROOT / "reproduction" / "Supplementary_Code_1.py"))
    results = replay["run"]()
    # JSON normalizes tuples and converts the integer budget keys to strings.
    normalized = json.loads(json.dumps(results, allow_nan=False))
    expected = json.loads((ROOT / "results" / "expected_h4.json").read_text(encoding="utf-8"))
    compare(normalized, expected)

    if args.output is not None:
        with args.output.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(normalized, handle, indent=2, allow_nan=False)
            handle.write("\n")

    print(f"Verified {number_of_files} files, {len(results['cells'])} H4 cells and "
          f"{len(results['budgets'])} eligible inspection budgets.")
    print(f"H4 supported on the evaluated rosters: {results['H4']}")


if __name__ == "__main__":
    main()
