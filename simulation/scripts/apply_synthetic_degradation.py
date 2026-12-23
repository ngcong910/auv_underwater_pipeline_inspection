#!/usr/bin/env python3
"""Add synthetic blur, noise or backscatter to copies of the degraded pictures of a dataset.

    python simulation/scripts/apply_synthetic_degradation.py --dataset-dir /data/pilot \
        --out /data/pilot_synthetic --preset medium --effects motion_blur sensor_noise --seed 5

This is separate, optional post-processing for robustness experiments. It is NOT a validated model
of underwater image formation. The original dataset is never changed: the new pictures go to
<out>/degraded and copies of the metadata, in which every step is recorded under
degradation.synthetic, go to <out>/metadata. Reference pictures, masks, annotations and splits of
the original dataset stay valid, because no effect moves the picture; --copy-labels copies them too,
which makes <out> a complete dataset.
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from auvsim import dataset_degrade as degrade  # noqa: E402
from auvsim.dataset_common import (  # noqa: E402
    CLASSES, SPLITS, DatasetError, Layout, default_dataset_dir, read_json, read_png, run_cli, write_json,
    write_png)


def copy_labels(source, target, sample):
    """Copy everything of a sample that the effects do not change."""
    pairs = [(source.reference(sample), target.reference(sample)),
             (source.annotation(sample), target.annotation(sample))]
    pairs += [(source.mask(sample, name), target.mask(sample, name)) for name in CLASSES]
    for old, new in pairs:
        new.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(old, new)


def main(argv=None):
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="\n".join(__doc__.splitlines()[1:]))
    parser.add_argument("--dataset-dir", default=str(default_dataset_dir()), metavar="DIR",
                        help="original dataset, only read (default: simulation/dataset)")
    parser.add_argument("--out", required=True, metavar="DIR", help="folder for the new dataset")
    parser.add_argument("--effects", nargs="+", choices=degrade.EFFECTS, default=list(degrade.EFFECTS),
                        help="effects to apply (default: all), always in the order "
                             + ", ".join(degrade.EFFECTS))
    parser.add_argument("--preset", choices=sorted(degrade.PRESETS), default="medium",
                        help="strength (default medium); the values are drawn per sample")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--samples", nargs="+", metavar="ID", help="only these samples")
    parser.add_argument("--copy-labels", action="store_true",
                        help="also copy references, masks, annotations and splits")
    args = parser.parse_args(argv)
    source, target = Layout(args.dataset_dir), Layout(args.out)
    if target.root.resolve() == source.root.resolve():
        raise DatasetError("--out must be another folder, the original pictures are never overwritten")
    samples = args.samples or [s for s in source.samples() if source.is_finished(s)]
    if not samples:
        raise DatasetError(f"{source.root} contains no finished sample")
    existing = [s for s in samples if target.degraded(s).exists()]
    if existing:
        raise DatasetError(f"{target.degraded(existing[0])} exists already; choose an empty folder")
    for sample in samples:
        metadata = read_json(source.metadata(sample))
        seed = degrade.sample_seed(args.seed, sample)
        steps = degrade.draw_parameters(args.effects, args.preset, np.random.default_rng(seed))
        picture = degrade.apply(read_png(source.degraded(sample), "RGB"), steps, seed)
        write_png(target.degraded(sample), picture)
        write_json(target.metadata(sample), degrade.mark(metadata, steps, args.preset, args.seed,
                                                         metadata["pair_id"]))
        if args.copy_labels:
            copy_labels(source, target, sample)
    if args.copy_labels:
        for name in (*(f"{split}.txt" for split in SPLITS), "split_report.json"):
            if (source.splits / name).is_file():
                target.splits.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source.splits / name, target.splits / name)
        for path in source.runs.glob("*_catalog.json"):
            target.runs.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target.runs / path.name)
    print(f"{len(samples)} pictures with {', '.join(args.effects)} ({args.preset}) in {target.root}")
    print(f"note: {degrade.DISCLAIMER}")
    return 0


if __name__ == "__main__":
    sys.exit(run_cli(main))
