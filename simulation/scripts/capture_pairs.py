#!/usr/bin/env python3
"""Capture aligned image pairs (degraded water / reference water) with their labels.

    python simulation/scripts/capture_pairs.py --plan plan.json --dataset-dir /data/pilot
    python simulation/scripts/capture_pairs.py --scenario development --samples 12 --dataset-dir /data/dev
    python simulation/scripts/capture_pairs.py --plan plan.json --dataset-dir /data/pilot --dry-run

Without --plan the automatic survey is planned first (options of plan_survey.py). The scenario is
composed without the robot; the capture tool sets the camera and lamps of the vehicle to the
planned poses. Finished samples are skipped, so an interrupted run is simply started again.
On a shared computer --runner puts a command in front of the tool, for example a memory guard.

Needs: the generated pipeline (generate_pipeline.py), the vehicle files (generate_vehicle.py) and
auv_sim_tool (simulation/scripts/sim_tool, found in its build folder, in AUV_SIM_TOOL or with --tool).
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import export_annotations  # noqa: E402
import plan_survey  # noqa: E402
from auvsim import dataset_capture as capture  # noqa: E402
from auvsim import paths  # noqa: E402
from auvsim.dataset_common import (  # noqa: E402
    Camera, DatasetError, Layout, default_dataset_dir, read_json, run_cli, sha256, write_json)
from auvsim.dataset_scene import open_scene  # noqa: E402


def load_plan(args, layout):
    """Plan from --plan, or a new one that is stored in the dataset."""
    if args.plan:
        plan = read_json(args.plan)
        if plan.get("format_version") != 1:
            raise DatasetError(f"{args.plan}: unknown plan format")
        if args.assets:
            return plan, open_scene(plan["scene"], args.assets)
        return plan, open_scene(args.scenario or plan["scene"])
    args.scenario = args.scenario or "development"
    plan, scene = plan_survey.make_plan(args)
    plan_survey.report(plan)
    if not args.dry_run:
        write_json(layout.runs / f"plan_{scene.name}_seed{args.seed}.json", plan)
    return plan, scene


def compose_world(args, plan, layout):
    """Scenario file without the robot."""
    if args.scenario_file:
        path = Path(args.scenario_file)
        if not path.is_file():
            raise DatasetError(f"{path} does not exist")
        return path.resolve()
    from auvsim.compose import compose
    out = layout.runs / f"{plan['scene']}_world.scn"
    return Path(compose(args.scenario or plan["scene"], robot=False, out=out).path)


def describe(poses, assignment, conditions, say=print):
    """Print how the samples are spread over the conditions."""
    table = Counter(assignment[p["sample_id"]] for p in poses)
    lamp_sets = {conditions.lamp_key(lighting) for _, lighting in table}
    say(f"capture: {len(poses)} samples, {len(table)} degraded conditions, "
        f"{len(lamp_sets | {conditions.lamp_key(capture.REFERENCE_LIGHTING)})} lamp set(s)")
    lights = sorted({lighting for _, lighting in table})
    say("  " + "water / lighting".ljust(20) + "".join(name.rjust(18) for name in lights))
    for water in sorted({water for water, _ in table}, key=lambda w: conditions.water[w]["jerlov"]):
        say("  " + water.ljust(20) + "".join(str(table[water, name]).rjust(18) for name in lights))


def main(argv=None):
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="\n".join(__doc__.splitlines()[1:]))
    parser.add_argument("--plan", metavar="JSON", help="pose plan of plan_survey.py")
    parser.add_argument("--scenario", help="scenario to compose (default: the one of the plan)")
    parser.add_argument("--dataset-dir", default=str(default_dataset_dir()), metavar="DIR",
                        help="dataset folder, any disk (default: simulation/dataset)")
    parser.add_argument("--limit", type=int, metavar="N", help="only the first N samples of the plan")
    parser.add_argument("--dry-run", action="store_true",
                        help="check the inputs and show what would be captured")
    parser.add_argument("--tool", metavar="FILE", help="auv_sim_tool program")
    parser.add_argument("--runner", default="", metavar="COMMAND",
                        help="command put in front of the tool, for example "
                             "'python gpu_guard.py --' (use forward slashes)")
    parser.add_argument("--batch", type=int, default=100, metavar="N",
                        help="samples per start of the simulator (default 100)")
    parser.add_argument("--rgb-scale", type=int, default=2, metavar="K",
                        help="render colour K times finer and average in linear light (default 2)")
    parser.add_argument("--label-scale", type=int, default=3, metavar="K",
                        help="render labels K times finer (default 3)")
    parser.add_argument("--quality", choices=("low", "medium", "high"), default="high")
    parser.add_argument("--render-radius", type=float, default=25.0, metavar="M",
                        help="objects farther away are not drawn (default 25)")
    parser.add_argument("--stock-shaders", action="store_true",
                        help="use the shaders of the library, where lamp light on surfaces does not "
                             "fall with distance")
    parser.add_argument("--scenario-file", metavar="SCN",
                        help="use this scenario without a robot instead of composing one")
    parser.add_argument("--keep-raw", action="store_true", help="keep the pictures of the tool")
    parser.add_argument("--no-export", action="store_true",
                        help="only capture; run export_annotations.py later")
    parser.add_argument("--jobs", type=int, default=4, help="parallel processes (default 4)")
    plan_survey.add_arguments(parser)
    args = parser.parse_args(argv)
    if args.batch < 1 or args.jobs < 1 or not 1 <= args.rgb_scale <= 4 or not 1 <= args.label_scale <= 6:
        raise DatasetError("--batch and --jobs must be positive, --rgb-scale 1 to 4, --label-scale 1 to 6")

    layout = Layout(args.dataset_dir)
    plan, scene = load_plan(args, layout)
    if plan["scene"] != scene.name:
        raise DatasetError(f"the plan was made for {plan['scene']}, not for {scene.name}")
    if (plan["scene_seed"], plan["generator_version"]) != (scene.catalog.get("seed"),
                                                           scene.catalog.get("generator_version")):
        raise DatasetError("the plan was made for another version of this pipeline; plan again")
    assignment = capture.assign_conditions(plan["poses"], capture.CONDITION_TABLE,
                                           plan["settings"].get("seed") or args.seed)
    rig = Path(args.rig) if args.rig else capture.rig_folder()
    if Camera.read(rig / "camera.csv") != Camera.from_dict(plan["camera"]):
        raise DatasetError(f"{rig / 'camera.csv'} differs from the camera of the plan; plan again")
    conditions = capture.Conditions(assignment.values(), rig)
    poses = plan["poses"][:args.limit] if args.limit is not None else plan["poses"]
    describe(poses, assignment, conditions)
    raw_done = {p["sample_id"] for p in poses if layout.record(p["sample_id"]).is_file()
                and layout.degraded(p["sample_id"]).is_file()
                and layout.reference(p["sample_id"]).is_file()}
    for sample in sorted(raw_done):
        if capture.recorded_conditions(layout, sample) != tuple(assignment[sample]):
            raise DatasetError(f"{layout.root} contains a sample {sample} from another plan; "
                               "use a new dataset folder")
    todo = [p for p in poses if p["sample_id"] not in raw_done]
    print(f"  {len(raw_done)} already captured, {len(todo)} to do, dataset folder {layout.root}")
    if args.dry_run:
        if not args.scenario_file:
            compose_world(args, plan, Layout(paths.simulation_root() / "scenarios" / "generated"))
        print("dry run: nothing was rendered")
        return 0

    begin = time.time()
    if todo:
        capture.check_same_scene(layout, scene)
        tool = capture.find_tool(args.tool)
        command = [*capture.python_command(), str(tool)] if tool.suffix == ".py" else tool
        shader_path, shader = capture.prepare_overlay(layout, args.stock_shaders,
                                                      None if tool.suffix == ".py" else tool)
        scenario = compose_world(args, plan, layout)
        options = {"rgb-scale": args.rgb_scale, "label-scale": args.label_scale,
                   "quality": args.quality, "render-radius": args.render_radius,
                   "particle-count": capture.PARTICLE_COUNT, "particle-radius": capture.PARTICLE_RADIUS_M,
                   "particle-size-min": capture.PARTICLE_HALF_SIZE_M[0],
                   "particle-size-max": capture.PARTICLE_HALF_SIZE_M[1]}
        runner = capture.Runner(command, args.runner, shader_path, options, scene.data_root)
        render = {"rgb_scale": args.rgb_scale, "label_scale": args.label_scale,
                  "quality": args.quality, "render_radius_m": args.render_radius,
                  "particle_radius_m": capture.PARTICLE_RADIUS_M,
                  "particle_half_size_m": list(capture.PARTICLE_HALF_SIZE_M),
                  "downsampling": "mean of the sub-pixels in linear light"
                  if args.rgb_scale > 1 else "none", "shader": shader, **capture.tool_info(tool)}
        job = capture.Capture(layout, plan, runner, scenario, conditions, assignment, render,
                              args.jobs, args.keep_raw)
        job.start({"run_id": job.run_id, "samples_planned": len(todo), "render": render,
                   "scenario_sha256": sha256(scenario), "batch": args.batch})
        for k in range(0, len(todo), args.batch):
            done = job.batch(todo[k:k + args.batch])
            if not args.no_export:
                export_annotations.export(layout, done, scene, args.jobs,
                                          say=lambda text: print(f"  {text}"))
            spent = time.time() - begin
            print(f"captured {k + len(done)}/{len(todo)} samples in {spent:.0f} s", flush=True)
    if not args.no_export:
        missing = [p["sample_id"] for p in poses if p["sample_id"] in raw_done
                   and not layout.is_finished(p["sample_id"])]
        if missing:
            export_annotations.export(layout, missing, scene, args.jobs)
    print(f"finished: {len(poses)} samples in {layout.root}")
    return 0


if __name__ == "__main__":
    sys.exit(run_cli(main))
