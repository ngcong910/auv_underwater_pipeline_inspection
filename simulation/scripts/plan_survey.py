#!/usr/bin/env python3
"""Plan the camera poses of a paired dataset (AUTO_SURVEY). Nothing is steered, nothing is rendered.

    python simulation/scripts/plan_survey.py --scenario development --samples 12 --out plan.json
    python simulation/scripts/plan_survey.py --scenario pipeline_1000m --samples 400 --out plan.json
    python simulation/scripts/plan_survey.py --waypoints route.csv --spacing 0.5 --out plan.json
    python simulation/scripts/plan_survey.py --pose-log pose_log.csv --out plan.json

The automatic survey mixes about 60 % views with a defect, 25 % undamaged pipe with welds, joints
or stains and 15 % hard negatives. Waypoint files need the columns x,y,z,yaw (rad) or yaw_deg, NED;
pose logs are the ones written by the ROS 2 node dataset_recorder.
Output: the plan (JSON, input of capture_pairs.py) and the same poses as <plan>_jobs.csv.
"""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from auvsim import dataset_capture, dataset_splits, dataset_survey  # noqa: E402
from auvsim.dataset_common import (  # noqa: E402
    POSE_COLUMNS, Camera, DatasetError, run_cli, write_csv, write_json)
from auvsim.dataset_scene import open_scene  # noqa: E402


def add_arguments(parser):
    """Options shared with capture_pairs.py, which can make a plan on the fly."""
    parser.add_argument("--samples", type=int, default=400, help="number of poses (default 400)")
    parser.add_argument("--seed", type=int, default=1, help="random seed of the survey (default 1)")
    parser.add_argument("--waypoints", metavar="CSV",
                        help="use these poses instead of the automatic survey")
    parser.add_argument("--spacing", type=float, metavar="M",
                        help="with --waypoints: add poses every M metres between the waypoints")
    parser.add_argument("--pose-log", metavar="CSV",
                        help="replay the poses recorded by dataset_recorder")
    parser.add_argument("--min-distance", type=float, default=0.15, metavar="M",
                        help="a given pose closer than this to an earlier one is skipped, "
                             "(default 0.15)")
    parser.add_argument("--min-angle", type=float, default=5.0, metavar="DEG",
                        help="unless it is turned by at least this angle (default 5)")
    parser.add_argument("--blocks", type=int, help="number of pipeline blocks for the splits "
                                                   "(default: from the length of the line)")
    parser.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15),
                        metavar=("TRAIN", "VAL", "TEST"),
                        help="shares of the splits (default 0.70 0.15 0.15)")
    parser.add_argument("--guard", type=int, default=1,
                        help="unused sections between two blocks (default 1)")
    parser.add_argument("--assets", metavar="DIR",
                        help="folder with catalog.json, centerline.csv and fragment.xml "
                             "(default: the generated files of the scenario)")
    parser.add_argument("--distance", type=float, nargs=2, metavar=("NEAR", "FAR"),
                        help="lens to pipe surface in metres (default 0.7 2.5); short distances "
                             "together with --rig rig_closeup resolve thin cracks")
    parser.add_argument("--rig", metavar="DIR", help="folder with camera.csv and the lamp files "
                                                     "(default: simulation/vehicles/auv_white/rig)")


def make_plan(args):
    """Plan from the parsed options; returns (plan, scene)."""
    if args.waypoints and args.pose_log:
        raise DatasetError("give either --waypoints or --pose-log")
    scene = open_scene(args.scenario, args.assets)
    rig = Path(args.rig) if args.rig else dataset_capture.rig_folder()
    camera = Camera.read(rig / "camera.csv")
    lamps = dataset_capture.lamp_points(rig)
    defects = [(d.section, d.label) for d in scene.defects.values()]
    blocks = dataset_splits.make_blocks(scene.sections, defects, args.blocks, args.ratios,
                                        args.guard, args.seed)
    thinning = {"min_distance_m": args.min_distance, "min_angle_deg": args.min_angle}
    if args.waypoints or args.pose_log:
        if args.waypoints:
            kind = "waypoints"
            poses = dataset_survey.read_waypoints(args.waypoints, args.spacing)
            items = [{"pose": pose} for pose in poses]
            thinning["spacing_m"] = args.spacing
        else:
            kind = "pose_log"
            items = dataset_survey.read_pose_log(args.pose_log)
        kept = dataset_survey.thin_out([item["pose"] for item in items], args.min_distance,
                                       args.min_angle)
        plan = dataset_survey.replay_plan(kind, scene, camera, [items[i] for i in kept], blocks,
                                          thinning, lamps)
        plan["statistics"]["near_duplicates_skipped"] = len(items) - len(kept)
    else:
        if args.samples < 1:
            raise DatasetError("--samples must be positive")
        settings = dataset_survey.Settings(samples=args.samples, seed=args.seed)
        if args.distance:
            settings.with_distance(*args.distance)
        plan = dataset_survey.survey_plan(scene, camera, settings, blocks, lamps)
    plan["split_settings"] = {"ratios": list(args.ratios), "guard_sections": args.guard,
                              "seed": args.seed}
    return plan, scene


def report(plan, say=print):
    """Short summary of a plan."""
    statistics = plan["statistics"]
    say(f"plan: {len(plan['poses'])} poses on {plan['scene']} ({plan['kind']})")
    for name in ("category", "hard_kind", "pass", "direction", "distance", "split"):
        if statistics.get(name):
            say(f"  {name}: " + ", ".join(f"{k} {v}" for k, v in sorted(statistics[name].items())))
    coverage = statistics.get("views_per_defect")
    if coverage:
        guard = statistics["defects_in_guard_sections"]
        usable = [name for name in coverage if name not in guard]
        twice = sum(coverage[name] >= 2 for name in usable)
        say(f"  defects: {len(usable)} usable, {twice} planned from two or more viewpoints, "
            f"{len(statistics['defects_without_view'])} without a view, {len(guard)} in guard "
            "sections")
    for name in ("refused", "near_duplicates_skipped"):
        if statistics.get(name):
            value = statistics[name]
            say(f"  {name}: {len(value) if isinstance(value, list) else value}")
    distances = sorted(p["distance_m"] for p in plan["poses"]
                       if p["distance_m"] is not None and math.isfinite(p["distance_m"]))
    if distances:
        say(f"  distance to the target: median {distances[len(distances) // 2]:.2f} m, "
            f"{distances[0]:.2f} to {distances[-1]:.2f} m")


def main(argv=None):
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="\n".join(__doc__.splitlines()[1:]))
    parser.add_argument("--scenario", default="development",
                        help="development (default) or pipeline_1000m")
    parser.add_argument("--out", metavar="FILE", default="survey_plan.json", help="plan to write")
    add_arguments(parser)
    args = parser.parse_args(argv)
    plan, _ = make_plan(args)
    out = write_json(args.out, plan)
    write_csv(out.with_name(out.stem + "_jobs.csv"), ("sample_id", *POSE_COLUMNS, "conditions"),
              [[p["sample_id"], *(p["pose"][k] for k in POSE_COLUMNS), "reference"]
               for p in plan["poses"]])
    report(plan)
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(run_cli(main))
