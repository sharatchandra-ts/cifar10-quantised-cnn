#!/usr/bin/env python3
"""Compare UART-captured CNN layer outputs with the Python golden outputs.

Expected defaults (run from the cifar10-quantised-cnn project root):
  Golden:   models/INT4/layer{1..4}_golden.npy
  Hardware: hardware_outputs/layer{1..4}_hardware.npy

The UART receiver currently interprets payload bytes as CHW (C,H,W), matching
run_integer_cnn()'s [C,H,W] output arrays. This script deliberately checks
shapes instead of silently transposing data: memory-layout mismatches must be
resolved explicitly, not hidden by the comparator.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

LAYER_SHAPES: dict[int, tuple[int, int, int]] = {
    1: (16, 16, 16),
    2: (32, 8, 8),
    3: (64, 4, 4),
    4: (64, 2, 2),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare four UART-captured CNN activation maps with Python golden outputs."
    )
    parser.add_argument(
        "--golden-dir", type=Path, default=Path("models/INT4"),
        help="Directory containing layerN_golden.npy (default: models/INT4)",
    )
    parser.add_argument(
        "--hardware-dir", type=Path, default=Path("hardware_outputs"),
        help="Directory containing layerN_hardware.npy (default: hardware_outputs)",
    )
    parser.add_argument(
        "--report-dir", type=Path, default=Path("comparison_report"),
        help="Directory for CSV and JSON reports (default: comparison_report)",
    )
    parser.add_argument(
        "--allow-non-uint8", action="store_true",
        help="Allow arrays not stored as uint8 (normally they should be uint8).",
    )
    return parser.parse_args()


def load_layer(path: Path, expected_shape: tuple[int, int, int], label: str,
               allow_non_uint8: bool) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label} file: {path}")
    arr = np.load(path, allow_pickle=False)
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{label} is not a NumPy array: {path}")
    if arr.shape != expected_shape:
        raise ValueError(
            f"{label} has shape {arr.shape}; expected {expected_shape}. "
            "Check the DPRAM byte ordering / tensor layout before comparison."
        )
    if not allow_non_uint8 and arr.dtype != np.uint8:
        raise TypeError(f"{label} has dtype {arr.dtype}; expected uint8")
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"{label} must contain integer activations, got {arr.dtype}")
    return arr


def compare_one(layer_id: int, golden: np.ndarray, hardware: np.ndarray) -> dict[str, Any]:
    # Widen before subtraction so uint8 wraparound cannot corrupt error metrics.
    diff = hardware.astype(np.int16) - golden.astype(np.int16)
    abs_diff = np.abs(diff.astype(np.int32))
    mismatch_positions = np.argwhere(diff != 0)
    total = int(golden.size)
    mismatch_count = int(mismatch_positions.shape[0])

    first_mismatch = None
    if mismatch_count:
        c, h, w = (int(v) for v in mismatch_positions[0])
        first_mismatch = {
            "coordinate_chw": [c, h, w],
            "golden": int(golden[c, h, w]),
            "hardware": int(hardware[c, h, w]),
            "signed_error_hardware_minus_golden": int(diff[c, h, w]),
        }

    return {
        "layer": layer_id,
        "shape": list(golden.shape),
        "dtype_golden": str(golden.dtype),
        "dtype_hardware": str(hardware.dtype),
        "total_values": total,
        "mismatch_count": mismatch_count,
        "match_count": total - mismatch_count,
        "mismatch_percent": 100.0 * mismatch_count / total,
        "max_absolute_error": int(abs_diff.max()) if total else 0,
        "mean_absolute_error": float(abs_diff.mean()) if total else 0.0,
        "exact_match": mismatch_count == 0,
        "first_mismatch": first_mismatch,
    }


def main() -> int:
    args = parse_args()
    results: list[dict[str, Any]] = []

    try:
        for layer_id, shape in LAYER_SHAPES.items():
            golden_path = args.golden_dir / f"layer{layer_id}_golden.npy"
            hardware_path = args.hardware_dir / f"layer{layer_id}_hardware.npy"
            golden = load_layer(golden_path, shape, f"Layer {layer_id} golden output", args.allow_non_uint8)
            hardware = load_layer(hardware_path, shape, f"Layer {layer_id} hardware output", args.allow_non_uint8)
            results.append(compare_one(layer_id, golden, hardware))
    except (OSError, ValueError, TypeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    args.report_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.report_dir / "layer_comparison.json"
    csv_path = args.report_dir / "layer_comparison.csv"

    report = {
        "comparison": "UART hardware activations vs Python integer golden outputs",
        "golden_directory": str(args.golden_dir),
        "hardware_directory": str(args.hardware_dir),
        "tensor_layout_assumed": "CHW",
        "comparison_rule": "exact uint8 value equality",
        "all_layers_exact_match": all(item["exact_match"] for item in results),
        "layers": results,
    }
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    fieldnames = [
        "layer", "shape", "total_values", "match_count", "mismatch_count",
        "mismatch_percent", "max_absolute_error", "mean_absolute_error", "exact_match",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in results:
            row = {key: item[key] for key in fieldnames}
            row["shape"] = "x".join(str(v) for v in item["shape"])
            writer.writerow(row)

    print("\nCNN layer comparison")
    print("=" * 76)
    print(f"{'Layer':<8}{'Values':>10}{'Mismatches':>14}{'Mismatch %':>14}{'Max |error|':>14}{'Result':>12}")
    print("-" * 76)
    for item in results:
        status = "PASS" if item["exact_match"] else "FAIL"
        print(
            f"{item['layer']:<8}{item['total_values']:>10}"
            f"{item['mismatch_count']:>14}{item['mismatch_percent']:>13.4f}%"
            f"{item['max_absolute_error']:>14}{status:>12}"
        )
        if item["first_mismatch"] is not None:
            fm = item["first_mismatch"]
            print(
                f"         First mismatch CHW={fm['coordinate_chw']}: "
                f"golden={fm['golden']}, hardware={fm['hardware']}, "
                f"error={fm['signed_error_hardware_minus_golden']}"
            )
    print("-" * 76)
    print("Overall:", "PASS (all four layers bit-exact)" if report["all_layers_exact_match"]
          else "FAIL (one or more layer values differ)")
    print(f"JSON report: {json_path}")
    print(f"CSV report:  {csv_path}")
    return 0 if report["all_layers_exact_match"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
