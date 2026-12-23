#!/usr/bin/env python3
"""Masks, LabelMe annotations and metadata from the raw label pass of a dataset. No GPU needed.

    python simulation/scripts/export_annotations.py --dataset-dir /data/pilot
    python simulation/scripts/export_annotations.py --dataset-dir /data/pilot --samples 000001

capture_pairs.py calls this for every new sample. Run it again after a change of the label or
visibility rules: it reads raw/ and the generated pipeline files and replaces masks/, annotations/
and metadata/. The pictures are only read.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from auvsim import dataset_metadata  # noqa: E402
from auvsim.dataset_common import (  # noqa: E402
    DatasetError, Layout, default_dataset_dir, read_json, run_cli)
from auvsim.dataset_scene import open_scene  # noqa: E402


def export(layout, samples, scene, workers, say=print):
    """Export samples of one scene; raises DatasetError when one fails."""
    failed = dataset_metadata.export_samples(layout, samples, scene.folder, scene.data_root,
                                             workers)
    for sample, error in sorted(failed.items()):
        say(f"  {sample}: {error}")
    if failed:
        raise DatasetError(f"{len(failed)} of {len(samples)} samples could not be exported")
    counts = Counter()
    for sample in samples:
        for defect in read_json(layout.metadata(sample))["defects"]:
            counts[defect["visibility"]] += 1
    text = ", ".join(f"{k} {counts[k]}" for k in dataset_metadata.VISIBILITY_CLASSES if counts[k])
    say(f"annotations: {len(samples)} samples, labelled defects by visibility: {text or 'none'}")


def main(argv=None):
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="\n".join(__doc__.splitlines()[1:]))
    parser.add_argument("--dataset-dir", default=str(default_dataset_dir()), metavar="DIR",
                        help="dataset folder (default: simulation/dataset)")
    parser.add_argument("--samples", nargs="+", metavar="ID", help="only these samples")
    parser.add_argument("--assets", metavar="DIR",
                        help="folder with the generated pipeline files "
                             "(default: simulation/assets/pipelines/<scene>)")
    parser.add_argument("--jobs", type=int, default=4, help="parallel processes (default 4)")
    args = parser.parse_args(argv)
    layout = Layout(args.dataset_dir)
    samples = args.samples or layout.captured()
    if not samples:
        raise DatasetError(f"{layout.raw / 'records'} contains no captured sample")
    by_scene = {}
    for sample in samples:
        by_scene.setdefault(read_json(layout.record(sample))["scene"], []).append(sample)
    for name, group in sorted(by_scene.items()):
        scene = open_scene(name, args.assets)
        stored = layout.catalog(name)
        current = (scene.folder / "catalog.json").read_bytes()
        if stored.is_file() and stored.read_bytes() != current:
            raise DatasetError(f"{scene.folder} is not the pipeline these samples were taken from; "
                               "generate the same version again or use --assets")
        export(layout, group, scene, args.jobs)
    return 0


if __name__ == "__main__":
    sys.exit(run_cli(main))
