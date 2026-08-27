"""Show a live fused 3D point cloud without saving frame results."""

import argparse
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import torch

from fusion import integrate_cloud, numpy_to_cloud, register_current_to_previous
from reconstruction import depth_to_point_cloud, disparity_to_depth, load_calibration
from run_camera import capture_y8_pair, start_camera
from stereo_runtime import StereoRuntime


ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=ROOT / "calibration.json")
    parser.add_argument("--weights", type=Path, default=ROOT / "model/raftstereo_best_camera.pth")
    parser.add_argument("--model-info", type=Path, default=ROOT / "model/model_info.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--iterations", type=int, default=7)
    parser.add_argument("--frames", type=int, default=0, help="0 runs until the window closes")
    parser.add_argument("--min-depth", type=float, default=0.15)
    parser.add_argument("--max-depth", type=float, default=3.0)
    parser.add_argument("--point-stride", type=int, default=2)
    parser.add_argument(
        "--fusion-every",
        type=int,
        default=3,
        help="integrate every Nth successfully tracked frame",
    )
    parser.add_argument("--registration-voxel", type=float, default=0.025)
    parser.add_argument("--map-voxel", type=float, default=0.01)
    parser.add_argument("--max-correspondence", type=float, default=0.08)
    parser.add_argument("--min-fitness", type=float, default=0.25)
    parser.add_argument("--max-translation", type=float, default=0.10)
    parser.add_argument("--max-rotation", type=float, default=10.0)
    parser.add_argument("--max-map-points", type=int, default=1000000)
    parser.add_argument("--timeout-ms", type=int, default=1000)
    parser.add_argument("--warmup-frames", type=int, default=15)
    parser.add_argument("--emitter", choices=("on", "off", "unchanged"), default="off")
    parser.add_argument(
        "--no-window",
        action="store_true",
        help="run fusion without visualization for diagnostics; still saves nothing",
    )
    return parser.parse_args()


def validate_args(args) -> None:
    if args.frames < 0 or args.warmup_frames < 0:
        raise ValueError("frames and warmup-frames must be non-negative")
    if args.point_stride <= 0 or args.fusion_every <= 0 or args.max_map_points <= 0:
        raise ValueError("point-stride, fusion-every and max-map-points must be positive")
    if not 0.0 <= args.min_depth < args.max_depth:
        raise ValueError("depth limits must satisfy 0 <= min-depth < max-depth")


def update_display(visualizer, display_cloud, fused, geometry_added):
    display_cloud.points = o3d.utility.Vector3dVector(
        np.asarray(fused.points).copy()
    )
    display_cloud.colors = o3d.utility.Vector3dVector(
        np.asarray(fused.colors).copy()
    )
    if not geometry_added:
        visualizer.add_geometry(display_cloud, reset_bounding_box=True)
        view = visualizer.get_view_control()
        view.set_front([0.0, 0.0, -1.0])
        view.set_up([0.0, -1.0, 0.0])
        view.set_lookat([0.0, 0.0, 1.0])
        view.set_zoom(0.55)
        geometry_added = True
    else:
        visualizer.update_geometry(display_cloud)
    keep_running = visualizer.poll_events()
    visualizer.update_renderer()
    return geometry_added, keep_running


def main():
    args = parse_args()
    validate_args(args)
    calibration = load_calibration(args.calibration)
    profile = calibration["profile"]
    width, height = int(profile["width"]), int(profile["height"])
    runtime = StereoRuntime(
        weights=args.weights,
        model_info=args.model_info,
        device=args.device,
        iterations=args.iterations,
    )
    pipeline = start_camera(calibration, args.emitter)

    visualizer = None
    display_cloud = None
    geometry_added = False
    if not args.no_window:
        visualizer = o3d.visualization.Visualizer()
        if not visualizer.create_window(
            window_name="Gemini 335L - live fused RAFT-Stereo point cloud",
            width=1280,
            height=800,
        ):
            pipeline.stop()
            raise RuntimeError("Open3D could not create a visualization window")
        render = visualizer.get_render_option()
        render.background_color = np.asarray([0.03, 0.03, 0.03])
        render.point_size = 2.0
        display_cloud = o3d.geometry.PointCloud()
        print("Close the Open3D window to stop. No frame results are saved.")

    fused = o3d.geometry.PointCloud()
    previous_local = None
    camera_to_world = np.eye(4)
    processed = 0
    tracked = 0
    integrated = 0
    rejected = 0
    try:
        for _ in range(args.warmup_frames):
            pipeline.wait_for_frames(args.timeout_ms)
        while args.frames == 0 or processed < args.frames:
            captured = capture_y8_pair(pipeline, width, height, args.timeout_ms)
            if captured is None:
                print("warning: timed out waiting for a complete stereo pair")
                continue
            left, right, left_timestamp, right_timestamp = captured

            frame_started = time.perf_counter()
            if runtime.device.type == "cuda":
                torch.cuda.synchronize(runtime.device)
            started = time.perf_counter()
            disparity = runtime.predict(left, right)
            if runtime.device.type == "cuda":
                torch.cuda.synchronize(runtime.device)
            inference_ms = (time.perf_counter() - started) * 1000.0
            depth, valid = disparity_to_depth(
                disparity,
                calibration,
                min_depth_m=args.min_depth,
                max_depth_m=args.max_depth,
            )
            points, colors = depth_to_point_cloud(
                depth,
                left,
                calibration,
                valid=valid,
                stride=args.point_stride,
            )
            current_local = numpy_to_cloud(points, colors)

            registration = None
            first_frame = previous_local is None
            accepted = first_frame
            if not first_frame:
                registration = register_current_to_previous(
                    current_local,
                    previous_local,
                    initial=np.eye(4),
                    registration_voxel_m=args.registration_voxel,
                    max_correspondence_m=args.max_correspondence,
                    min_fitness=args.min_fitness,
                    max_translation_m=args.max_translation,
                    max_rotation_deg=args.max_rotation,
                )
                accepted = registration.accepted
                if accepted:
                    camera_to_world = camera_to_world @ registration.transformation
                    previous_local = current_local
                    tracked += 1
                else:
                    rejected += 1
            else:
                previous_local = current_local
                tracked += 1

            should_integrate = accepted and (
                integrated == 0 or tracked % args.fusion_every == 0
            )
            if should_integrate:
                fused = integrate_cloud(
                    fused,
                    current_local,
                    camera_to_world,
                    map_voxel_m=args.map_voxel,
                    max_map_points=args.max_map_points,
                )
                integrated += 1

            keep_running = True
            if visualizer is not None:
                geometry_added, keep_running = update_display(
                    visualizer, display_cloud, fused, geometry_added
                )
            total_ms = (time.perf_counter() - frame_started) * 1000.0

            registration_text = "first frame"
            if registration is not None:
                registration_text = (
                    f"icp={'ok' if accepted else 'REJECT'} "
                    f"fitness={registration.fitness:.3f} "
                    f"rmse={registration.inlier_rmse:.4f}m "
                    f"move={registration.translation_m:.3f}m/"
                    f"{registration.rotation_deg:.2f}deg"
                )
            print(
                f"frame={processed:06d} inference={inference_ms:.1f}ms "
                f"total={total_ms:.1f}ms "
                f"valid={100.0 * float(valid.mean()):.1f}% "
                f"map={len(fused.points)} {registration_text} "
                f"sync={abs(left_timestamp - right_timestamp)}us"
            )
            processed += 1
            if not keep_running:
                break
    finally:
        pipeline.stop()
        if visualizer is not None:
            visualizer.destroy_window()

    print(
        f"finished: processed={processed} tracked={tracked} integrated={integrated} "
        f"rejected={rejected} map_points={len(fused.points)} saved=0"
    )


if __name__ == "__main__":
    main()
