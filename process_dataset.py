"""Process antenna S11 frequency-sweep data into labelled datasets for supervised learning.

Labels:
    0 -> without_tumor (WITHOUT TUMOR)
    1 -> with_tumor    (WITH TUMOR)
"""

from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


LABEL_WITHOUT_TUMOR = 0
LABEL_WITH_TUMOR = 1
CLASS_NAMES = {
    LABEL_WITHOUT_TUMOR: "without_tumor",
    LABEL_WITH_TUMOR: "with_tumor",
}


def load_from_csv(csv_path: Path) -> List[Tuple[float, float, float]]:
    """Load paired (frequency_ghz, without_tumor_s11_db, with_tumor_s11_db) rows from CSV."""
    records: List[Tuple[float, float, float]] = []
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            freq = float(row["frequency_ghz"])
            without_tumor = float(row["without_tumor_s11_db"])
            with_tumor = float(row["with_tumor_s11_db"])
            records.append((freq, without_tumor, with_tumor))
    records.sort(key=lambda item: item[0])
    return records


def load_from_xlsx(xlsx_path: Path, sheet_name: str = "ANTENNA S11") -> List[Tuple[float, float, float]]:
    """Load paired S11 data from an Excel workbook sheet."""
    try:
        import openpyxl  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "openpyxl is required to read .xlsx files directly. "
            "Install it with `pip install openpyxl` or pass a CSV file."
        ) from exc

    workbook = openpyxl.load_workbook(xlsx_path, data_only=True)
    if sheet_name not in workbook.sheetnames:
        raise ValueError(f"Sheet '{sheet_name}' not found. Available: {workbook.sheetnames}")

    sheet = workbook[sheet_name]
    records: List[Tuple[float, float, float]] = []
    for row in sheet.iter_rows(min_row=2, values_only=True):
        if row[0] is None or row[1] is None or row[2] is None:
            continue
        try:
            freq = float(row[0])
            without_tumor = float(row[1])
            with_tumor = float(row[2])
        except (TypeError, ValueError):
            continue
        records.append((freq, without_tumor, with_tumor))

    records.sort(key=lambda item: item[0])
    return records


def compute_derivatives(freqs: Sequence[float], values: Sequence[float]) -> Tuple[List[float], List[float]]:
    """Compute first and second derivatives of S11 (dB) with respect to frequency (GHz)."""
    n = len(values)
    if n < 2:
        return [0.0] * n, [0.0] * n

    first: List[float] = []
    for i in range(n):
        if i == 0:
            df = freqs[1] - freqs[0]
            dv = values[1] - values[0]
        elif i == n - 1:
            df = freqs[-1] - freqs[-2]
            dv = values[-1] - values[-2]
        else:
            df = freqs[i + 1] - freqs[i - 1]
            dv = values[i + 1] - values[i - 1]
        first.append(dv / df if df != 0 else 0.0)

    second: List[float] = []
    for i in range(n):
        if i == 0:
            df = freqs[1] - freqs[0]
            d2 = first[1] - first[0]
        elif i == n - 1:
            df = freqs[-1] - freqs[-2]
            d2 = first[-1] - first[-2]
        else:
            df = freqs[i + 1] - freqs[i - 1]
            d2 = first[i + 1] - first[i - 1]
        second.append(d2 / df if df != 0 else 0.0)

    return first, second


def build_sweep_rows(
    freqs: Sequence[float],
    s11_values: Sequence[float],
    label: int,
) -> List[Dict[str, object]]:
    """Build labelled feature rows for a single antenna sweep."""
    ds11_df, d2s11_df2 = compute_derivatives(freqs, s11_values)
    class_name = CLASS_NAMES[label]
    rows: List[Dict[str, object]] = []

    for freq, s11_db, d1, d2 in zip(freqs, s11_values, ds11_df, d2s11_df2):
        gamma_mag = math.pow(10.0, s11_db / 20.0)
        power_ratio = math.pow(10.0, s11_db / 10.0)
        vswr = (1.0 + gamma_mag) / max(1.0 - gamma_mag, 1e-12)
        rows.append(
            {
                "frequency_ghz": round(freq, 6),
                "s11_db": round(s11_db, 7),
                "s11_linear": round(gamma_mag, 8),
                "reflected_power_ratio": round(power_ratio, 8),
                "vswr": round(vswr, 8),
                "ds11_df_db_per_ghz": round(d1, 6),
                "d2s11_df2": round(d2, 6),
                "label": label,
                "class_name": class_name,
            }
        )
    return rows


def write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Dict[str, object]]) -> None:
    """Write dictionary rows to a CSV file."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def stratified_split(
    rows: Sequence[Dict[str, object]],
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Split rows into stratified train and test sets preserving class balance."""
    rng = random.Random(seed)
    by_label: Dict[int, List[Dict[str, object]]] = {
        LABEL_WITHOUT_TUMOR: [],
        LABEL_WITH_TUMOR: [],
    }
    for row in rows:
        by_label[int(row["label"])].append(dict(row))

    train_rows: List[Dict[str, object]] = []
    test_rows: List[Dict[str, object]] = []

    for label_rows in by_label.values():
        rng.shuffle(label_rows)
        n_test = max(1, int(round(len(label_rows) * test_ratio)))
        test_rows.extend(label_rows[:n_test])
        train_rows.extend(label_rows[n_test:])

    rng.shuffle(train_rows)
    rng.shuffle(test_rows)
    return train_rows, test_rows


def build_wide_sweeps(
    freqs: Sequence[float],
    without_tumor: Sequence[float],
    with_tumor: Sequence[float],
) -> Tuple[List[str], List[Dict[str, object]]]:
    """Build sweep-level wide format (1 row per sweep, frequency points as features)."""
    freq_cols = [f"s11_{freq:.2f}GHz" for freq in freqs]
    fieldnames = ["sample_id", "label", "class_name", *freq_cols]

    rows: List[Dict[str, object]] = []
    for sample_id, label, values in (
        ("sweep_without_tumor_01", LABEL_WITHOUT_TUMOR, without_tumor),
        ("sweep_with_tumor_01", LABEL_WITH_TUMOR, with_tumor),
    ):
        row: Dict[str, object] = {
            "sample_id": sample_id,
            "label": label,
            "class_name": CLASS_NAMES[label],
        }
        for col, val in zip(freq_cols, values):
            row[col] = round(val, 7)
        rows.append(row)

    return fieldnames, rows


def process_dataset(input_path: Path, output_dir: Path, test_ratio: float, seed: int) -> None:
    """Process input antenna S11 dataset and write all supervised-learning CSV outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)

    if input_path.suffix.lower() in {".xlsx", ".xlsm"}:
        records = load_from_xlsx(input_path)
    else:
        records = load_from_csv(input_path)

    freqs = [r[0] for r in records]
    without_tumor = [r[1] for r in records]
    with_tumor = [r[2] for r in records]

    rows_without = build_sweep_rows(freqs, without_tumor, LABEL_WITHOUT_TUMOR)
    rows_with = build_sweep_rows(freqs, with_tumor, LABEL_WITH_TUMOR)
    all_feature_rows = rows_without + rows_with

    base_fields = ["frequency_ghz", "s11_db", "label", "class_name"]
    base_rows = [{k: row[k] for k in base_fields} for row in all_feature_rows]
    write_csv(output_dir / "antenna_s11_labelled.csv", base_fields, base_rows)

    feature_fields = [
        "frequency_ghz",
        "s11_db",
        "s11_linear",
        "reflected_power_ratio",
        "vswr",
        "ds11_df_db_per_ghz",
        "d2s11_df2",
        "label",
        "class_name",
    ]
    write_csv(output_dir / "antenna_s11_labelled_features.csv", feature_fields, all_feature_rows)

    train_rows, test_rows = stratified_split(all_feature_rows, test_ratio=test_ratio, seed=seed)
    write_csv(output_dir / "antenna_s11_train.csv", feature_fields, train_rows)
    write_csv(output_dir / "antenna_s11_test.csv", feature_fields, test_rows)

    wide_fields, wide_rows = build_wide_sweeps(freqs, without_tumor, with_tumor)
    write_csv(output_dir / "antenna_s11_wide_sweeps.csv", wide_fields, wide_rows)

    print(f"Processed {len(records)} frequency points per class ({len(all_feature_rows)} total labelled rows).")
    print(f"Label mapping: {LABEL_WITHOUT_TUMOR} = without_tumor, {LABEL_WITH_TUMOR} = with_tumor")
    print(f"Train split: {len(train_rows)} rows | Test split: {len(test_rows)} rows (seed={seed})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create labelled S11 datasets for supervised learning.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("raw_antenna_s11.csv"),
        help="Input CSV or .xlsx workbook path (default: raw_antenna_s11.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Directory to write processed CSV files (default: current directory)",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.2,
        help="Fraction of samples reserved for test split (default: 0.2)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for stratified train/test split (default: 42)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    process_dataset(args.input, args.output_dir, args.test_ratio, args.seed)
