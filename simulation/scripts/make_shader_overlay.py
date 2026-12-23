#!/usr/bin/env python3
"""Copy the Stonefish shaders and correct the distance law of the lamps in the copy.

    python simulation/scripts/make_shader_overlay.py --out /tmp/shaders
    export STONEFISH_SHADER_PATH=$(python simulation/scripts/make_shader_overlay.py --out /tmp/shaders)

lighting.frag writes the inverse square law as "1.0/dist*dist", which is always 1, so the light of
a lamp on a surface does not get weaker with distance. The copy contains "1.0/(dist*dist)" in the
two lines concerned and is otherwise identical. The library is not changed. The path of the copy is
the only line on the standard output. capture_pairs.py makes the copy by itself.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from auvsim import dataset_shaders  # noqa: E402
from auvsim.dataset_common import run_cli  # noqa: E402


def main(argv=None):
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="\n".join(__doc__.splitlines()[1:]))
    parser.add_argument("--out", required=True, metavar="DIR", help="folder for the corrected copy")
    parser.add_argument("--source", metavar="DIR", help="shader folder of the library (default: "
                                                        "simulation/stonefish/Library/shaders)")
    args = parser.parse_args(argv)
    info = dataset_shaders.make_overlay(args.out, args.source)
    for change in info["changes"]:
        print(f"{info['file']}\n  before: {change['before']}\n  after:  {change['after']}",
              file=sys.stderr)
    print(info["path"])
    return 0


if __name__ == "__main__":
    sys.exit(run_cli(main))
