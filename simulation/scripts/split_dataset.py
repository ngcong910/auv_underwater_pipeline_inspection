#!/usr/bin/env python3
"""Split a dataset into train, val and test without leakage.

    python simulation/scripts/split_dataset.py --dataset-dir /data/pilot
    python simulation/scripts/split_dataset.py --dataset-dir /data/pilot --blocks 13 --ratios 0.7 0.15 0.15

The pipeline is cut into blocks of consecutive sections with an unused guard section between them,
and every block belongs to one split. A sample is used only when all pipe sections it clearly shows
and all defects it contains lie in one block; the others are listed as excluded in the report.
Pictures are never distributed at random. By default the blocks of the survey plan are used.
Exit code 1 means that two splits still share something (section, defect, defect asset or pair).
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from auvsim import dataset_splits as splits  # noqa: E402
from auvsim.dataset_common import (  # noqa: E402
    SPLITS, DatasetError, Layout, default_dataset_dir, read_json, rounded, run_cli, write_json)
from auvsim.dataset_scene import section_record  # noqa: E402


def planned_blocks(layout, samples):
    """Blocks per scene from the plans of the runs, None when they are missing or disagree."""
    found = {}
    for run in sorted({m["run_id"] for m in samples}):
        path = layout.runs / run / "plan.json"
        if not path.is_file():
            return None
        plan = read_json(path)
        if found.setdefault(plan["scene"], plan["blocks"]) != plan["blocks"]:
            return None
    return {scene: [splits.Block(**block) for block in blocks] for scene, blocks in found.items()}


def computed_blocks(layout, samples, args):
    """Blocks per scene from the pipeline catalogue and the command line."""
    out = {}
    for scene in sorted({m["scene"]["id"] for m in samples}):
        catalog = read_json(layout.catalog(scene))
        sections = [section_record(item) for item in catalog["sections"]]
        defects = [(int(d["section_id"]), d["class"]) for d in catalog["defects"]]
        out[scene] = splits.make_blocks(sections, defects, args.blocks, args.ratios, args.guard, args.seed)
    return out


def statistics(ids, by_id):
    """Counts that describe one split."""
    group = [by_id[sample] for sample in ids]
    defects = {(m["scene"]["id"], d["id"]): d for m in group for d in m["defects"]}
    return {
        "samples": len(ids),
        "with_crack": sum(any(d["class"] == "crack" for d in m["defects"]) for m in group),
        "with_corrosion": sum(any(d["class"] == "corrosion" for d in m["defects"]) for m in group),
        "without_defect": sum(not m["defects"] for m in group),
        "defect_instances": dict(sorted(Counter(d["class"] for d in defects.values()).items())),
        "subtypes": dict(sorted(Counter(d["subtype"] for d in defects.values()).items())),
        "water": dict(sorted(Counter(m["degraded"]["water"]["profile"] for m in group).items())),
        "lighting": dict(sorted(Counter(m["degraded"]["lighting"]["profile"] for m in group).items())),
        "visibility": dict(sorted(Counter(d["visibility"] for m in group for d in m["defects"]).items()))}


def main(argv=None):
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="\n".join(__doc__.splitlines()[1:]))
    parser.add_argument("--dataset-dir", default=str(default_dataset_dir()), metavar="DIR",
                        help="dataset folder (default: simulation/dataset)")
    parser.add_argument("--blocks", type=int, help="cut the line anew into this many blocks")
    parser.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15),
                        metavar=("TRAIN", "VAL", "TEST"), help="with --blocks: shares of the splits")
    parser.add_argument("--guard", type=int, default=1, help="with --blocks: sections between two blocks")
    parser.add_argument("--seed", type=int, default=1, help="with --blocks: seed of the assignment")
    parser.add_argument("--min-section-fraction", type=float, default=splits.MIN_SECTION_FRACTION,
                        metavar="F", help="a section counts as shown from this share of the picture on "
                                          f"(default {splits.MIN_SECTION_FRACTION})")
    args = parser.parse_args(argv)
    layout = Layout(args.dataset_dir)
    names = [s for s in layout.samples() if layout.metadata(s).is_file()]
    if not names:
        raise DatasetError(f"{layout.root} contains no sample with metadata")
    samples = [read_json(layout.metadata(s)) for s in names]
    by_id = {m["sample_id"]: m for m in samples}
    blocks = None if args.blocks else planned_blocks(layout, samples)
    source = "survey plan" if blocks else "command line"
    if blocks is None:
        blocks = computed_blocks(layout, samples, args)
    assignment, excluded = splits.assign_samples(samples, blocks, args.min_section_fraction)
    problems = splits.overlaps(assignment, samples, args.min_section_fraction)
    report = {
        "method": "blocks of consecutive pipe sections with guard sections, no random split of pictures",
        "blocks_from": source, "min_section_fraction": args.min_section_fraction,
        "blocks": {scene: [rounded(b.as_dict(), 3) for b in group] for scene, group in blocks.items()},
        "splits": {name: statistics(ids, by_id) for name, ids in assignment.items()},
        "excluded": excluded, "overlaps": problems}
    layout.splits.mkdir(parents=True, exist_ok=True)
    for name in SPLITS:
        text = "".join(f"{sample}\n" for sample in assignment[name])
        (layout.splits / f"{name}.txt").write_bytes(text.encode("ascii"))
    write_json(layout.splits / "split_report.json", report)
    for name in SPLITS:
        s = report["splits"][name]
        print(f"{name:<6}{s['samples']:>5} samples, {s['with_crack']} with crack, {s['with_corrosion']} with "
              f"corrosion, {s['without_defect']} without defect, instances {s['defect_instances']}")
    print(f"excluded {len(excluded)} of {len(samples)} samples (they show more than one block or a guard section)")
    empty = [name for name in SPLITS if not assignment[name]]
    if empty:
        print(f"note: {', '.join(empty)} empty; the line is too short for more independent blocks "
              "or --blocks is too small")
    for text in problems[:20]:
        print(f"LEAK: {text}")
    if problems:
        print(f"{len(problems)} overlap(s) between the splits")
        return 1
    print("no section, defect, defect asset or pair is shared between two splits")
    return 0


if __name__ == "__main__":
    sys.exit(run_cli(main))
