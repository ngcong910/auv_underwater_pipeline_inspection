#!/usr/bin/env python3
r"""Compose a simulator scenario from a pipeline, environment profiles and the robot.

    python simulation/scripts/compose_scenario.py --scenario development
    python simulation/scripts/compose_scenario.py --scenario development --water turbid \
        --lighting low_ambient --current cross_flow --set deployment.right_m=2.0
    python simulation/scripts/compose_scenario.py --scenario pipeline_1000m --no-robot
    python simulation/scripts/compose_scenario.py --list
    python simulation/scripts/compose_scenario.py --write-defaults   update the committed scenarios
    python simulation/scripts/compose_scenario.py --check            fail if they are out of date

The path of the written file is the only line on the standard output.  Launch files import
`compose` from this module (see auvsim/compose.py for the parameters).
"""

import argparse
import difflib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from auvsim import environment  # noqa: E402
from auvsim.compose import (  # noqa: E402
    ComposeError, Composition, MissingAssets, committed_file, compose, scenario_list)

__all__ = ["ComposeError", "Composition", "MissingAssets", "compose", "main"]


def _print_list():
    print("scenarios:")
    for name, defaults in scenario_list().items():
        print(f"  {name}: " + ", ".join(f"{k}={v}" for k, v in defaults.items()))
    for kind in environment.FOLDERS:
        print(f"{kind}:")
        for name in environment.profile_names(kind):
            text = " ".join(environment.load_profile(kind, name)["description"].split())
            print(f"  {name:<20} {text}")


def _is_current(name):
    """Compare one committed scenario with a fresh composition and show the first differences."""
    path = committed_file(name)
    fresh = compose(name, write=False).text
    stored = path.read_text(encoding="utf-8") if path.is_file() else ""
    if stored == fresh:
        print(f"{name}.scn is up to date", file=sys.stderr)
        return True
    print(f"{name}.scn differs from a fresh composition, first differences:", file=sys.stderr)
    difference = difflib.unified_diff(stored.splitlines(), fresh.splitlines(), "committed",
                                      "fresh", lineterm="", n=0)
    for _, line in zip(range(12), difference):
        print(f"  {line}", file=sys.stderr)
    print("run: python simulation/scripts/compose_scenario.py --write-defaults", file=sys.stderr)
    return False


def _committed(names, check):
    """Check or write the committed scenarios; goes on with the next one after an error."""
    code = 0
    for name in names:
        try:
            if not check:
                print(compose(name, out=committed_file(name)).path)
            elif not _is_current(name):
                code = max(code, 1)
        except ComposeError as error:
            print(f"error: {error}", file=sys.stderr)
            code = 2
    return code


def main(argv=None):
    """Command line entry point; exit code 1 = out of date, 2 = cannot be composed."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="\n".join(__doc__.splitlines()[1:]))
    parser.add_argument("--scenario", help="development or pipeline_1000m (default development; "
                                           "with --check and --write-defaults: all)")
    for kind in environment.FOLDERS:
        parser.add_argument(f"--{kind}", metavar="NAME", help=f"{kind} profile")
    parser.add_argument("--no-robot", action="store_true", help="world only")
    parser.add_argument("--set", action="append", default=[], metavar="GROUP.KEY=VALUE",
                        dest="overrides", help="change one value, can be repeated")
    parser.add_argument("--out", metavar="FILE", help="file to write "
                                                      "(default: simulation/scenarios/generated/)")
    parser.add_argument("--list", action="store_true", help="show scenarios and profiles")
    parser.add_argument("--check", action="store_true",
                        help="compare the committed scenarios with a fresh composition")
    parser.add_argument("--write-defaults", action="store_true",
                        help="write the committed scenarios (default profiles)")
    args = parser.parse_args(argv)

    try:
        if args.list:
            _print_list()
            return 0
        if args.check or args.write_defaults:
            chosen = [args.scenario] if args.scenario else list(scenario_list())
            return _committed(chosen, args.check)
        result = compose(args.scenario or "development",
                         **{kind: getattr(args, kind) for kind in environment.FOLDERS},
                         robot=not args.no_robot, overrides=args.overrides, out=args.out)
        print(result.path)
        return 0
    except (ComposeError, environment.ProfileError, FileNotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
