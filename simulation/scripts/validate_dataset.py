#!/usr/bin/env python3
"""Check a paired dataset: files, labels, alignment of the pairs, duplicates and leakage.

    python simulation/scripts/validate_dataset.py --dataset-dir /data/pilot
    python simulation/scripts/validate_dataset.py --dataset-dir /data/pilot --require-splits --min-samples 300

Checked for every sample: all files exist, PNG without loss, equal sizes, binary masks, LabelMe file
(own strict checker, and the labelme package when it is installed), polygons against masks, metadata
against simulation/dataset/metadata.schema.json, recorded camera poses, depth against the pipe
geometry, and the shift between the two pictures where the contrast allows to measure it.
Checked for the dataset: near-duplicates, and splits that share a section, defect or duplicate.
The result goes to the terminal and to reports/validation.json and .txt inside the dataset.
Exit code 0 = passed, 1 = failed, 2 = could not run.
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from auvsim import dataset_checks as checks  # noqa: E402
from auvsim import dataset_schema, paths  # noqa: E402
from auvsim.dataset_common import (  # noqa: E402
    SPLITS, DatasetError, Layout, default_dataset_dir, run_cli, write_json)


def _work(task):
    layout, sample, schema, labelme = task
    try:
        return checks.check_sample(layout, sample, schema, labelme)
    except (DatasetError, ValueError, KeyError) as error:
        result = checks.SampleResult(sample)
        result.errors.append(f"{type(error).__name__}: {error}")
        return result


def run(layout, schema, workers, labelme):
    """Check every sample, in parallel for larger datasets."""
    tasks = [(layout, sample, schema, labelme) for sample in layout.samples()]
    if workers <= 1 or len(tasks) < 6:
        return [_work(task) for task in tasks]
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(_work, tasks, chunksize=2))


def report_text(report):
    """Short text form of the report."""
    s = report["statistics"]
    lines = [f"dataset: {report['samples']} samples, {'PASSED' if report['passed'] else 'FAILED'}",
             f"  samples with errors {len(report['errors'])}, with warnings {len(report['warnings'])}, "
             f"near-duplicates {len(report['near_duplicates'])}",
             f"  labelme package: {report['labelme']}"]
    if s["samples"]:
        def row(name, table):
            return f"  {name}: " + ", ".join(f"{k} {v}" for k, v in table.items())
        lines += [row("category", s["category"]), row("samples with", s["samples_with"]),
                  row("defect labels", s["defect_labels"])
                  + f", {s['defect_instances']} instances, {s['instances_seen_twice_or_more']} seen twice or more",
                  row("subtypes", s["subtypes"]), row("visibility", s["visibility"]), row("water", s["water"]),
                  row("lighting", s["lighting"])]
        for name, unit in (("distance_m", "distance [m]"), ("crack_width_px", "crack width [px]"),
                           ("pair_shift_px", "measured pair shift [px]"),
                           ("pipe_radius_error_mm", "depth against pipe geometry [mm]"),
                           ("label_offset_px", "label against projected defect [px]")):
            if s[name]:
                lines.append(f"  {unit}: median {s[name]['median']}, 5-95 % {s[name]['p5']} to {s[name]['p95']}, "
                             f"max {s[name]['max']}")
        lines.append(f"  pairs whose shift could be measured: {s['pairs_with_measurable_shift']} of {s['samples']}")
        for name, spread in s["polygon_mask_iou"].items():
            if spread:
                lines.append(f"  polygon/mask IoU {name}: median {spread['median']}, min {spread['min']}")
    if report["splits"] is None:
        lines.append("  splits: not made yet")
    else:
        lines.append("  splits: " + ", ".join(f"{k} {v}" for k, v in report["splits"].items())
                     + f", leaks {len(report['leakage'])}")
    for sample, texts in list(report["errors"].items())[:25]:
        lines += [f"  ERROR {sample}: {text}" for text in texts[:4]]
    lines += [f"  LEAK {text}" for text in report["leakage"][:15]]
    lines += [f"  DUPLICATE {a} and {b}: {bits} of 64 bits differ, correlation {c}"
              for a, b, bits, c in report["near_duplicates"][:15]]
    lines += [f"  ERROR {text}" for text in report["dataset_errors"]]
    return "\n".join(lines)


def main(argv=None):
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="\n".join(__doc__.splitlines()[1:]))
    parser.add_argument("--dataset-dir", default=str(default_dataset_dir()), metavar="DIR",
                        help="dataset folder (default: simulation/dataset)")
    parser.add_argument("--schema", metavar="FILE", help="metadata schema "
                                                         "(default: simulation/dataset/metadata.schema.json)")
    parser.add_argument("--require-splits", action="store_true", help="fail when the dataset is not split")
    parser.add_argument("--min-samples", type=int, default=1, help="fail with fewer samples (default 1)")
    parser.add_argument("--allow-duplicates", type=int, default=0, metavar="N",
                        help="accept up to N near-duplicate pairs inside one split (default 0)")
    parser.add_argument("--jobs", type=int, default=4, help="parallel processes (default 4)")
    parser.add_argument("--no-report", action="store_true", help="do not write reports/ into the dataset")
    args = parser.parse_args(argv)
    layout = Layout(args.dataset_dir)
    if not layout.root.is_dir():
        raise DatasetError(f"{layout.root} does not exist")
    schema = dataset_schema.load(args.schema or paths.simulation_root() / "dataset" / "metadata.schema.json")
    labelme = checks.labelme_available()
    begin = time.time()
    results = run(layout, schema, args.jobs, labelme)
    duplicates = checks.near_duplicates(results)
    assignment = checks.read_splits(layout)
    dataset_errors, leaks = [], []
    if len(results) < args.min_samples:
        dataset_errors.append(f"only {len(results)} samples, at least {args.min_samples} are needed")
    if assignment is None:
        if args.require_splits:
            dataset_errors.append("splits/train.txt, val.txt and test.txt are missing")
    else:
        leaks = checks.leakage(assignment, results, duplicates)
        if args.require_splits and not all(assignment[name] for name in SPLITS):
            dataset_errors.append("a split is empty")
    if len(duplicates) > args.allow_duplicates:
        dataset_errors.append(f"{len(duplicates)} near-duplicate pair(s)")
    errors = {r.sample: r.errors for r in results if r.errors}
    report = {
        "passed": not (errors or dataset_errors or leaks), "samples": len(results),
        "labelme": "used" if labelme else "not installed, own checker used",
        "errors": errors, "warnings": {r.sample: r.warnings for r in results if r.warnings},
        "dataset_errors": dataset_errors, "near_duplicates": [list(d) for d in duplicates],
        "splits": {name: len(ids) for name, ids in assignment.items()} if assignment else None,
        "leakage": leaks, "statistics": checks.statistics(results),
        "limits": {"pair_shift_px": checks.MAX_SHIFT_PX, "polygon_mask_iou": checks.MIN_IOU,
                   "pipe_radius_error_mm": checks.MAX_RADIUS_ERROR_MM,
                   "label_offset_px": checks.MAX_LABEL_OFFSET_PX}}
    text = report_text(report)
    print(text)
    print(f"  checked in {time.time() - begin:.0f} s")
    if not args.no_report:
        write_json(layout.root / "reports" / "validation.json", report)
        (layout.root / "reports" / "validation.txt").write_text(text + "\n", encoding="utf-8", newline="\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(run_cli(main))
