#!/usr/bin/env python3
"""Regenerate and validate the study's numerical results without model or simulator calls."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from frozen_agent.replay import replay, require, table
from analysis import efficiency, tables


def integrity():
    entries = (ROOT / 'checksums.sha256').read_text().splitlines()
    for line in entries:
        expected, name = line.split("  ", 1)
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        require(expected == actual, f"Checksum mismatch for {name}")
    print(f"Verified {len(entries)} data, configuration and reference files.")


def build_tables(dest):
    data = table(ROOT / "data/observations.csv")
    dest.mkdir(parents=True, exist_ok=True)
    eff = list(efficiency.tables(data))
    columns = list(eff[0])
    summary = {}
    for file, rows in [
        ("paired_results.csv", tables.report(data)),
        ("mechanism_totals.csv", tables.report(data, mechanisms=True)),
        ("efficiency.csv", [columns, *([r.get(k, "") for k in columns] for r in eff)]),
    ]:
        path = dest / file
        with path.open("w", newline="", encoding="utf8") as stream:
            csv.writer(stream,lineterminator="\n").writerows(rows)
        actual = table(path)
        reference = table(ROOT/"results"/file)
        require(actual == reference, f"{file} differs from the archived table")
        print(f"{file}: {len(actual)} rows matched.")
        if file == "paired_results.csv":
            for row in actual:
                if row["sample"] in ("All_Pooled","First10_Pooled"):
                    summary[row["sample"]+"_"+row["reference"]] = {
                        k:int(row[k]) for k in ["n","online_passes","reference_passes","wins","losses"]}
    return summary


def check_replay():
    report = replay(ROOT)
    for field, expected in json.loads((ROOT/"results/expected.json").read_text()).items():
        require(report[field] == expected, f"Unexpected {field}: {report[field]}")
    print("Verified 1,120 logged branch scores, 160 first actions and updates, "
          "and 245 review or warning decisions.")
    print("Maximum absolute error:", {k:v for k,v in report.items() if k.startswith("max_")})
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["all", "tables", "replay", "integrity"], nargs="?", default="all")
    cli.add_argument("--output-dir", type=Path, default=ROOT/"build")
    args = cli.parse_args()
    dest = args.output_dir.resolve()
    for subdir in ("results","data","configs"):
        require(not dest.is_relative_to(ROOT/subdir), "Use a separate output directory")
    integrity()
    if args.mode=="integrity":
        return
    dest.mkdir(parents=True, exist_ok=True)
    report = {}
    if args.mode in ("all","tables"):
        report["pairs"] = build_tables(dest)
        print("Passes in the 160-task streams: R 127, static 122, no graph 126.")
        print("Early same-graph subset: R 34 and G 31 out of the original first 40.")
    if args.mode in ("all","replay"):
        report["learning"] = check_replay()
    path = dest / (args.mode + ".json")
    path.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n", encoding="utf8")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
