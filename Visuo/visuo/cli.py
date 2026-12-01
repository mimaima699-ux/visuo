"""Command-line entry points for reproducible SDF creation and pose fusion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .paxini_gen3_contacts import DEFAULT_OFF_THRESHOLD_N, DEFAULT_ON_THRESHOLD_N
from .paxini_gen3_live import LIVE_OFF_THRESHOLD_N, LIVE_ON_THRESHOLD_N

def _matrix(value, name: str):
    import numpy as np

    result = np.asarray(value, dtype=float)
    if result.shape != (4, 4) or not np.isfinite(result).all():
        raise ValueError(f"{name} must be a finite (4, 4) matrix")
    if not np.allclose(result[3], [0, 0, 0, 1], atol=1e-8):
        raise ValueError(f"{name} must be a homogeneous transform")
    if not np.allclose(result[:3, :3].T @ result[:3, :3], np.eye(3), atol=1e-5):
        raise ValueError(f"{name} rotation is not orthonormal")
    if np.linalg.det(result[:3, :3]) < 0:
        raise ValueError(f"{name} rotation is a reflection")
    return result


def _load_json(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def _write_json(path: str | Path, value) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(value, file, indent=2)
        file.write("\n")


def build_sdf(args: argparse.Namespace) -> None:
    from .geometry import SDFGrid

    sdf = SDFGrid.from_mesh(args.mesh, resolution=args.resolution, padding=args.padding)
    sdf.save_npz(args.output)
    print(f"Saved SDF grid: {args.output}")


def _setup(args: argparse.Namespace):
    from .geometry import SDFGrid
    from .kinematics import SensorPad, URDFKinematics
    from .optimizer import OptimizerConfig, PoseOptimizer

    hand = _load_json(args.hand)
    pads = [SensorPad.from_dict(item) for item in hand["pads"]]
    if not pads:
        raise ValueError("hand.pads cannot be empty")
    urdf_path = Path(hand["urdf"])
    if not urdf_path.is_absolute() and not urdf_path.exists():
        urdf_path = Path(args.hand).resolve().parent / urdf_path
    kinematics = URDFKinematics(urdf_path, hand["base_link"])
    sdf = SDFGrid.load_npz(args.sdf)
    weights = {
        "weight_visual": args.weight_visual,
        "weight_tactile": args.weight_tactile,
        "weight_penetration": args.weight_penetration,
    }
    config = (
        OptimizerConfig.real_world(**weights)
        if args.setting == "real" else OptimizerConfig.simulation(**weights)
    )
    return pads, kinematics, PoseOptimizer(sdf, config)


def _optimize_frame(frame: dict, pads, kinematics, optimizer, prior_pose=None) -> dict:
    import numpy as np

    contacts = np.asarray(frame["contacts"])
    if contacts.shape != (len(pads),) or np.any((contacts != 0) & (contacts != 1)):
        raise ValueError("frame.contacts must contain one binary value for each pad")
    contacts = contacts.astype(int)
    link_poses = kinematics.forward(frame["joint_positions"])
    pad_points_base = [pad.points_base(link_poses) for pad in pads]

    # All inputs to the optimizer are expressed in the URDF base frame.
    visual_pose = _matrix(frame["visual_pose_base_object"], "visual_pose_base_object")
    initial = (
        _matrix(frame["initial_pose_base_object"], "initial_pose_base_object")
        if "initial_pose_base_object" in frame else prior_pose
    )
    result = optimizer.optimize(visual_pose, contacts, pad_points_base, initial_pose=initial)
    return {
        "pose_base_object": result.pose.tolist(),
        "initial_cost": float(result.initial_cost),
        "final_cost": float(result.final_cost),
        "iterations": int(result.iterations),
        "converged": bool(result.converged),
    }


def _emit(output, destination: str | None) -> None:
    if destination:
        _write_json(destination, output)
        print(f"Saved output: {destination}")
    else:
        print(json.dumps(output, indent=2))


def fuse(args: argparse.Namespace) -> None:
    pads, kinematics, optimizer = _setup(args)
    output = _optimize_frame(_load_json(args.frame), pads, kinematics, optimizer)
    _emit(output, args.output)


def track(args: argparse.Namespace) -> None:
    import numpy as np

    pads, kinematics, optimizer = _setup(args)
    frames = _load_json(args.frames)
    if not isinstance(frames, list) or not frames:
        raise ValueError("frames must be a nonempty JSON list")
    outputs = []
    previous_pose = None
    for index, frame in enumerate(frames):
        output = _optimize_frame(frame, pads, kinematics, optimizer, prior_pose=previous_pose)
        output["frame_index"] = index
        outputs.append(output)
        previous_pose = np.asarray(output["pose_base_object"])
    _emit(outputs, args.output)


def import_foundationpose(args: argparse.Namespace) -> None:
    """Wrap a FoundationPose 4x4 camera-frame output for the fusion CLI."""
    import numpy as np

    pose_camera_object = _matrix(np.loadtxt(args.pose), "FoundationPose pose")
    base_from_camera = _matrix(np.loadtxt(args.base_from_camera), "base_from_camera")
    data = _load_json(args.template)
    data["visual_pose_base_object"] = (base_from_camera @ pose_camera_object).tolist()
    _write_json(args.output, data)
    print(f"Saved fusion input: {args.output}")


def evaluate(args: argparse.Namespace) -> None:
    import numpy as np
    import trimesh
    from .evaluation import add_s

    mesh = trimesh.load_mesh(args.mesh)
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError("Evaluation needs one triangle mesh")
    estimated = _matrix(np.loadtxt(args.estimated), "estimated pose")
    ground_truth = _matrix(np.loadtxt(args.ground_truth), "ground-truth pose")
    error_m = add_s(mesh, estimated, ground_truth)
    print(json.dumps({"add_s_m": error_m, "add_s_cm": 100 * error_m}, indent=2))


def paxini_contacts(args: argparse.Namespace) -> None:
    """Convert decoded PX-6AX resultant normal forces to per-pad contact bits."""
    from .paxini import ContactCalibration, contact_bits

    data = _load_json(args.input)
    forces = data["normal_force_n"]
    cfg = ContactCalibration.from_dict(_load_json(args.calibration), len(forces))
    output = {"contacts": contact_bits(forces, cfg, data.get("previous_contacts"))}
    _emit(output, args.output)


def paxini_baseline(args: argparse.Namespace) -> None:
    from .paxini import calibrate_baseline

    data = _load_json(args.input)
    output = {"baseline_n": calibrate_baseline(data["unloaded_samples_n"])}
    _emit(output, args.output)


def paxini_gen4_read(args: argparse.Namespace) -> None:
    from .paxini_gen4_serial import read_resultant_force

    force, raw = read_resultant_force(args.port, device_address=args.address,
                                      timeout_s=args.timeout)
    output = {"protocol": "GEN4-single-sensor-serial", "port": args.port,
              "device_address": args.address, "resultant_force_n": list(force),
              "normal_force_n": [force[2]], "raw_response_hex": raw.hex(" ")}
    _emit(output, args.output)


def paxini_gen3_read(args: argparse.Namespace) -> None:
    from .paxini_gen3_high_speed import Gen3HighSpeedBoard

    output = Gen3HighSpeedBoard(
        args.port, baudrate=args.baudrate, timeout_s=args.timeout
    ).read_snapshot(distributed=args.distributed)
    _emit(output, args.output)


def paxini_gen3_monitor(args: argparse.Namespace) -> None:
    from .paxini_gen3_high_speed import Gen3HighSpeedBoard
    from .paxini_gen3_monitor import record_press_sequence

    board = Gen3HighSpeedBoard(args.port, baudrate=args.baudrate, timeout_s=args.timeout)
    count = record_press_sequence(board, args.output, phase_seconds=args.phase_seconds)
    print(f"Saved {count} GEN3 samples to {args.output}")


def paxini_gen3_record(args: argparse.Namespace) -> None:
    from .paxini_gen3_high_speed import Gen3HighSpeedBoard
    from .paxini_gen3_monitor import record_unattended

    board = Gen3HighSpeedBoard(args.port, baudrate=args.baudrate, timeout_s=args.timeout)
    count = record_unattended(board, args.output, duration_s=args.duration)
    print(f"Saved {count} GEN3 samples to {args.output}")


def paxini_gen3_live(args: argparse.Namespace) -> None:
    from .paxini_gen3_live import run_live_dashboard

    run_live_dashboard(
        port=args.port, http_port=args.http_port,
        module_indices=tuple(args.module_ids), interval_s=args.interval,
        open_browser=not args.no_browser,
        on_threshold_n=args.on_threshold, off_threshold_n=args.off_threshold,
    )


def paxini_gen3_contact_snapshot(args: argparse.Namespace) -> None:
    from .paxini_gen3_contacts import convert_snapshot

    if args.output and Path(args.input).resolve() == Path(args.output).resolve():
        raise ValueError("output must differ from input snapshot")
    output = convert_snapshot(_load_json(args.input), expected_module_indices=tuple(args.module_ids),
                              on_threshold_n=args.on_threshold, off_threshold_n=args.off_threshold)
    _emit(output, args.output)


def paxini_gen3_contact_recording(args: argparse.Namespace) -> None:
    from .paxini_gen3_contacts import convert_recording

    if args.output and Path(args.input).resolve() == Path(args.output).resolve():
        raise ValueError("output must differ from input recording")
    output = convert_recording(args.input, expected_module_indices=tuple(args.module_ids),
                               on_threshold_n=args.on_threshold, off_threshold_n=args.off_threshold,
                               on_frames=args.on_frames, off_frames=args.off_frames)
    _emit(output, args.output)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Mack et al. ICRA 2025 pose fusion reproduction")
    commands = parser.add_subparsers(dest="command", required=True)
    sdf_parser = commands.add_parser("build-sdf", help="Build a metric signed-distance grid from a watertight mesh")
    sdf_parser.add_argument("--mesh", required=True)
    sdf_parser.add_argument("--output", required=True)
    sdf_parser.add_argument("--resolution", type=int, default=128)
    sdf_parser.add_argument("--padding", type=float, default=0.1)
    sdf_parser.set_defaults(func=build_sdf)

    def add_fusion_arguments(command):
        command.add_argument("--sdf", required=True)
        command.add_argument("--hand", required=True)
        command.add_argument("--setting", choices=("simulation", "real"), default="simulation")
        command.add_argument("--weight-visual", type=float, default=1.0)
        command.add_argument("--weight-tactile", type=float, default=1.0)
        command.add_argument("--weight-penetration", type=float, default=1.0)
        command.add_argument("--output")

    fuse_parser = commands.add_parser("fuse", help="Optimize one frame from visual pose, contacts and joint angles")
    add_fusion_arguments(fuse_parser)
    fuse_parser.add_argument("--frame", required=True)
    fuse_parser.set_defaults(func=fuse)

    track_parser = commands.add_parser("track", help="Fuse a JSON list of frames in sequence")
    add_fusion_arguments(track_parser)
    track_parser.add_argument("--frames", required=True)
    track_parser.set_defaults(func=track)

    import_parser = commands.add_parser(
        "import-foundationpose", help="Convert FoundationPose's camera-frame 4x4 TXT pose to a fusion frame"
    )
    import_parser.add_argument("--pose", required=True, help="4x4 TXT pose written by FoundationPose")
    import_parser.add_argument("--base-from-camera", required=True, help="4x4 TXT camera-to-hand-base extrinsic")
    import_parser.add_argument("--template", required=True, help="Frame JSON containing contacts and joint positions")
    import_parser.add_argument("--output", required=True)
    import_parser.set_defaults(func=import_foundationpose)

    evaluation_parser = commands.add_parser("evaluate", help="Compute ADD-S using a ground-truth pose")
    evaluation_parser.add_argument("--mesh", required=True)
    evaluation_parser.add_argument("--estimated", required=True, help="Estimated 4x4 TXT pose")
    evaluation_parser.add_argument("--ground-truth", required=True, help="Ground-truth 4x4 TXT pose")
    evaluation_parser.set_defaults(func=evaluate)

    contact_parser = commands.add_parser(
        "paxini-contacts", help="Threshold PX-6AX normal forces into binary contacts"
    )
    contact_parser.add_argument("--input", required=True)
    contact_parser.add_argument("--calibration", required=True)
    contact_parser.add_argument("--output")
    contact_parser.set_defaults(func=paxini_contacts)

    baseline_parser = commands.add_parser("paxini-baseline", help="Average unloaded force samples")
    baseline_parser.add_argument("--input", required=True)
    baseline_parser.add_argument("--output")
    baseline_parser.set_defaults(func=paxini_baseline)

    serial_parser = commands.add_parser(
        "paxini-gen4-read", help="Read one GEN4 resultant-force frame from a serial converter board"
    )
    serial_parser.add_argument("--port", required=True)
    serial_parser.add_argument("--address", type=int, default=1)
    serial_parser.add_argument("--timeout", type=float, default=0.5)
    serial_parser.add_argument("--output")
    serial_parser.set_defaults(func=paxini_gen4_read)

    gen3_parser = commands.add_parser(
        "paxini-gen3-read",
        help="Read metadata and resultant forces from a GEN3 high-speed board",
    )
    gen3_parser.add_argument("--port", required=True)
    gen3_parser.add_argument("--baudrate", type=int, default=921600)
    gen3_parser.add_argument("--timeout", type=float, default=1.0)
    gen3_parser.add_argument("--distributed", action="store_true",
                             help="Also read per-point force arrays for active finger modules")
    gen3_parser.add_argument("--output")
    gen3_parser.set_defaults(func=paxini_gen3_read)

    monitor_parser = commands.add_parser(
        "paxini-gen3-monitor", help="Record a guided GEN3 press/release sequence"
    )
    monitor_parser.add_argument("--port", required=True)
    monitor_parser.add_argument("--baudrate", type=int, default=921600)
    monitor_parser.add_argument("--timeout", type=float, default=1.0)
    monitor_parser.add_argument("--phase-seconds", type=float, default=6.0)
    monitor_parser.add_argument("--output", required=True)
    monitor_parser.set_defaults(func=paxini_gen3_monitor)

    record_parser = commands.add_parser(
        "paxini-gen3-record", help="Record unattended GEN3 force data for a fixed duration"
    )
    record_parser.add_argument("--port", required=True)
    record_parser.add_argument("--baudrate", type=int, default=921600)
    record_parser.add_argument("--timeout", type=float, default=1.0)
    record_parser.add_argument("--duration", type=float, default=180.0)
    record_parser.add_argument("--output", required=True)
    record_parser.set_defaults(func=paxini_gen3_record)

    live_parser = commands.add_parser(
        "paxini-gen3-live", help="Show live GEN3 force data in a local browser"
    )
    live_parser.add_argument("--port", default="COM5")
    live_parser.add_argument("--http-port", type=int, default=8765)
    live_parser.add_argument("--module-ids", type=int, nargs="+", default=[13, 17])
    live_parser.add_argument("--interval", type=float, default=0.2)
    live_parser.add_argument("--on-threshold", type=float, default=LIVE_ON_THRESHOLD_N,
                             help="Minimum change from baseline to report contact in N (default: 0.1)")
    live_parser.add_argument("--off-threshold", type=float, default=LIVE_OFF_THRESHOLD_N,
                             help="Maximum change from baseline to release contact in N (default: 0)")
    live_parser.add_argument("--no-browser", action="store_true")
    live_parser.set_defaults(func=paxini_gen3_live)

    def add_gen3_contact_arguments(command):
        command.add_argument("--input", required=True)
        command.add_argument("--output")
        command.add_argument("--module-ids", type=int, nargs="+", default=[13, 17],
                             help="Expected ordered GEN3 module IDs (default: 13 17)")
        command.add_argument("--on-threshold", type=float, default=DEFAULT_ON_THRESHOLD_N,
                             help="Provisional taxel Fz sum threshold in N (default: 0.8)")
        command.add_argument("--off-threshold", type=float, default=DEFAULT_OFF_THRESHOLD_N,
                             help="Provisional release threshold in N (default: 0.5)")

    snapshot_parser = commands.add_parser(
        "paxini-gen3-contact-snapshot", help="Convert a saved distributed GEN3 snapshot to contacts"
    )
    add_gen3_contact_arguments(snapshot_parser)
    snapshot_parser.set_defaults(func=paxini_gen3_contact_snapshot)

    recording_parser = commands.add_parser(
        "paxini-gen3-contact-recording", help="Convert saved GEN3 JSONL into per-frame contacts"
    )
    add_gen3_contact_arguments(recording_parser)
    recording_parser.add_argument("--on-frames", type=int, default=2)
    recording_parser.add_argument("--off-frames", type=int, default=2)
    recording_parser.set_defaults(func=paxini_gen3_contact_recording)
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
