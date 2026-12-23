#!/usr/bin/env python3
"""Label overlays and contact sheets of a dataset, for looking at the data.

    python simulation/scripts/visualize_labels.py --dataset-dir /data/pilot --out /tmp/overlays
    python simulation/scripts/visualize_labels.py --dataset-dir /data/pilot --sheet sheet.jpg --count 12
    python simulation/scripts/visualize_labels.py --dataset-dir /data/pilot --crops crops.png --count 24

--out writes one overlay per sample (pipeline outline blue, crack red, corrosion orange),
--sheet a contact sheet (degraded, reference, overlay per sample), --crops enlarged cut-outs of the
labelled defects with the LabelMe polygons. The dataset itself is only read.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

from auvsim import dataset_draw as draw  # noqa: E402
from auvsim.dataset_common import (  # noqa: E402
    CLASSES, DatasetError, Layout, default_dataset_dir, read_json, read_png, run_cli, write_png)


def choose(layout, samples, count, seed):
    """Samples to show: the given ones, or a spread over categories and conditions."""
    everything = samples or [s for s in layout.samples() if layout.is_finished(s)]
    if not everything:
        raise DatasetError(f"{layout.root} contains no finished sample")
    if count is None or count >= len(everything) or samples:
        return everything[:count]
    groups = {}
    for sample in everything:
        metadata = read_json(layout.metadata(sample))
        key = (metadata["capture"]["category"], metadata["degraded"]["water"]["profile"])
        groups.setdefault(key, []).append(sample)
    generator = np.random.default_rng(seed)
    queues = [list(generator.permutation(groups[key])) for key in sorted(groups)]
    generator.shuffle(queues)
    chosen = []
    while len(chosen) < count:
        for queue in queues:
            if queue and len(chosen) < count:
                chosen.append(str(queue.pop()))
    return sorted(chosen)


def load(layout, sample):
    """Pictures, masks, annotation and metadata of a sample."""
    masks = {name: read_png(layout.mask(sample, name), "L") > 0 for name in CLASSES}
    return (read_png(layout.degraded(sample), "RGB"), read_png(layout.reference(sample), "RGB"), masks,
            read_json(layout.annotation(sample)), read_json(layout.metadata(sample)))


def save(path, image, quality, limit=None):
    """Save a sheet; a JPEG is compressed more strongly until it fits `limit` bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() not in (".jpg", ".jpeg"):
        write_png(path, image)
        return
    while True:
        Image.fromarray(image).save(path, quality=quality, optimize=True)
        if limit is None or path.stat().st_size <= limit or quality <= 40:
            return
        quality -= 5


def main(argv=None):
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="\n".join(__doc__.splitlines()[1:]))
    parser.add_argument("--dataset-dir", default=str(default_dataset_dir()), metavar="DIR")
    parser.add_argument("--samples", nargs="+", metavar="ID", help="only these samples")
    parser.add_argument("--count", type=int, help="number of samples, spread over the conditions")
    parser.add_argument("--seed", type=int, default=0, help="seed of the selection")
    parser.add_argument("--out", metavar="DIR", help="folder for one overlay per sample")
    parser.add_argument("--on", choices=("reference", "degraded"), default="reference",
                        help="picture below the overlay (default reference)")
    parser.add_argument("--sheet", metavar="FILE", help="contact sheet (.png or .jpg)")
    parser.add_argument("--width", type=int, default=420, help="width of one picture on the sheet")
    parser.add_argument("--columns", type=int, help="samples per row of the sheet")
    parser.add_argument("--quality", type=int, default=88, help="JPEG quality of the sheet")
    parser.add_argument("--max-bytes", type=int, metavar="N", help="largest size of a JPEG sheet")
    parser.add_argument("--crops", metavar="FILE", help="sheet with enlarged defects")
    args = parser.parse_args(argv)
    if not (args.out or args.sheet or args.crops):
        raise DatasetError("nothing to do: give --out, --sheet or --crops")
    layout = Layout(args.dataset_dir)
    samples = choose(layout, args.samples, args.count, args.seed)
    tiles, crops = [], []
    for sample in samples:
        degraded, reference, masks, document, metadata = load(layout, sample)
        if args.out:
            picture = reference if args.on == "reference" else degraded
            write_png(Path(args.out) / f"{sample}_overlay.png", draw.draw_masks(picture, masks))
        if args.sheet:
            tiles.append(draw.sample_tile(degraded, reference, masks, metadata, args.width))
        if args.crops:
            crops += draw.defect_crops(degraded, reference, document, metadata)
    if args.sheet:
        columns = args.columns or draw.columns_for(len(tiles), 3.0)
        save(args.sheet, draw.grid(tiles, columns), args.quality, args.max_bytes)
        print(f"sheet with {len(tiles)} samples: {args.sheet}")
    if args.crops:
        if not crops:
            raise DatasetError("the chosen samples show no defect")
        save(args.crops, draw.grid(crops, 1 if len(crops) < 6 else 2), args.quality, args.max_bytes)
        print(f"{len(crops)} defects: {args.crops}")
    if args.out:
        print(f"{len(samples)} overlays: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(run_cli(main))
