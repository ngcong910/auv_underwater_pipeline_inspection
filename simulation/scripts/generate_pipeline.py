#!/usr/bin/env python3
"""Generate a pipeline scene (pipe, welds, seabed, cracks, corrosion) for the simulator.

    python simulation/scripts/generate_pipeline.py --preset development
    python simulation/scripts/generate_pipeline.py --preset pipeline_1000m --stats
    python simulation/scripts/generate_pipeline.py --library cracks --count 4

The result goes to simulation/assets/pipelines/<name>/ and is not part of the repository.  Nothing
is done when the folder already holds the result of the same preset (use --force to repeat).
--library writes stand-alone sample assets to simulation/assets/<kind>/; no pipeline needs them.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from auvsim import paths, pipeline  # noqa: E402


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    what = p.add_mutually_exclusive_group(required=True)
    what.add_argument("--preset",
                      help="name in simulation/assets/pipelines/presets/ or a YAML file")
    what.add_argument("--library", choices=sorted(pipeline.LIBRARIES), help="write sample assets")
    p.add_argument("--count", type=int, default=4, help="library: assets per subtype")
    p.add_argument("--out", help="target folder (default: simulation/assets/pipelines/<name>)")
    p.add_argument("--seed", type=int, help="replace the seed of the preset")
    p.add_argument("--force", action="store_true", help="generate again even if nothing changed")
    p.add_argument("--stats", action="store_true", help="print the statistics of the result")
    p.add_argument("--workers", type=int, default=pipeline.WORKERS,
                   help=f"worker processes, at most {pipeline.WORKERS}")
    return p.parse_args(argv)


def print_statistics(catalog: dict) -> None:
    """Print the numbers that matter for quality and performance."""
    route, stats = catalog["route"], catalog["statistics"]
    print(json.dumps({
        "length_m": catalog["length_m"], "straights": route["straights"],
        "elbows_deg": route["elbows_deg"], "max_slope_deg": route["max_slope_deg"],
        "min_vertical_radius_m": route["min_vertical_radius_m"],
        "min_self_distance_m": route["min_self_distance_m"],
        "sections": len(catalog["sections"]), "defects": len(catalog["defects"]),
        "burial": catalog["burial"]["measured"], **stats}, indent=1))


def main(argv: list[str] | None = None) -> int:
    """Run the generator."""
    args = parse(argv)
    try:
        if args.library:
            out = pipeline.generate_library(args.library, args.out, args.count, args.seed or 1,
                                            args.workers, print)
            print(f"written to {out}")
            return 0
        preset = pipeline.load_preset(args.preset)
        if args.seed is not None:
            preset["seed"] = args.seed
        out = Path(args.out) if args.out else (paths.simulation_root() / pipeline.PIPELINES
                                               / preset["name"])
        if pipeline.is_current(out, preset) and not args.force:
            print(f"{out} is up to date (seed {preset['seed']}); use --force to generate it again")
            catalog = json.loads((out / "catalog.json").read_text(encoding="utf-8"))
        else:
            start = time.perf_counter()
            catalog = pipeline.generate(preset, out, workers=args.workers,
                                        log=lambda text: print(
                                            f"[{time.perf_counter() - start:6.1f} s] {text}",
                                            flush=True))
            print(f"[{time.perf_counter() - start:6.1f} s] written to {out}")
    except pipeline.PresetError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    if args.stats:
        print_statistics(catalog)
    return 0


if __name__ == "__main__":
    sys.exit(main())
