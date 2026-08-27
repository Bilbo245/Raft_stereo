"""Display the current Gemini stereo pair as a live 3D point cloud."""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import torch

from reconstruction import depth_to_point_cloud, disparity_to_depth, load_calibration
from run_camera import capture_y8_pair, start_camera
from stereo_runtime import StereoRuntime


ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=ROOT / "calibration.json")
    parser.add_argument(
        "--weights", type=Path, default=ROOT / "model/raftstereo_best_camera.pth"
    )
    parser.add_argument("--model-info", type=Path, default=ROOT / "model/model_info.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--iterations", type=int, default=7)
    parser.add_argument(
        "--frames", type=int, default=0, help="0 runs until a window closes"
    )
    parser.add_argument("--min-depth", type=float, default=0.15, help="meters")
    parser.add_argument("--max-depth", type=float, default=5.0, help="meters")
    parser.add_argument(
        "--point-stride",
        type=int,
        default=8,
        help="sample every Nth image row and column (the example script uses 8)",
    )
    parser.add_argument("--point-size", type=float, default=3.0)
    parser.add_argument("--timeout-ms", type=int, default=1000)
    parser.add_argument("--warmup-frames", type=int, default=15)
    parser.add_argument("--emitter", choices=("on", "off", "unchanged"), default="off")
    parser.add_argument(
        "--no-ir-preview",
        action="store_true",
        help="hide the side-by-side left/right IR preview",
    )
    return parser.parse_args()


def validate_args(args) -> None:
    if args.frames < 0 or args.warmup_frames < 0:
        raise ValueError("frames and warmup-frames must be non-negative")
    if args.point_stride <= 0 or args.point_size <= 0.0:
        raise ValueError("point-stride and point-size must be positive")
    if not 0.0 <= args.min_depth < args.max_depth:
        raise ValueError("depth limits must satisfy 0 <= min-depth < max-depth")


def make_view_box(max_depth_m: float) -> o3d.geometry.LineSet:
    """Create the same fixed viewing volume concept as the supplied vedo script."""
    extent_xy = max(1.0, max_depth_m)
    bounds = o3d.geometry.AxisAlignedBoundingBox(
        min_bound=(-extent_xy, -extent_xy, 0.0),
        max_bound=(extent_xy, extent_xy, max_depth_m),
    )
    box = o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(bounds)
    box.paint_uniform_color((0.35, 0.35, 0.35))
    return box


def update_cloud(display_cloud, points: np.ndarray, colors: np.ndarray) -> None:
    """Replace the previous frame instead of accumulating a scene map."""
    display_cloud.points = o3d.utility.Vector3dVector(
        points.astype(np.float64, copy=False)
    )
    display_cloud.colors = o3d.utility.Vector3dVector(
        colors.astype(np.float64, copy=False) / 255.0
    )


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

    visualizer = o3d.visualization.Visualizer()
    if not visualizer.create_window(
        window_name="Gemini 335L - current RAFT-Stereo point cloud",
        width=1280,
        height=800,
    ):
        pipeline.stop()
        raise RuntimeError("Open3D could not create a visualization window")

    render = visualizer.get_render_option()
    render.background_color = np.asarray((0.03, 0.03, 0.03))
    render.point_size = args.point_size
    display_cloud = o3d.geometry.PointCloud()
    geometry_added = False
    frame_index = 0

    print("Each stereo pair replaces the previous 3D frame; no results are saved.")
    print("Close the Open3D window, or press Q/Esc in the IR window, to stop.")

    try:
        for _ in range(args.warmup_frames):
            pipeline.wait_for_frames(args.timeout_ms)

        while args.frames == 0 or frame_index < args.frames:
            captured = capture_y8_pair(pipeline, width, height, args.timeout_ms)
            if captured is None:
                print("warning: timed out waiting for a complete stereo pair")
                continue
            left, right, left_timestamp, right_timestamp = captured

            if runtime.device.type == "cuda":
                torch.cuda.synchronize(runtime.device)
            started = time.perf_counter()
            disparity = runtime.predict(left, right)
            if runtime.device.type == "cuda":
                torch.cuda.synchronize(runtime.device)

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
            update_cloud(display_cloud, points, colors)

            if not geometry_added and len(points) > 0:
                visualizer.add_geometry(display_cloud, reset_bounding_box=False)
                visualizer.add_geometry(
                    make_view_box(args.max_depth), reset_bounding_box=True
                )
                view = visualizer.get_view_control()
                view.set_front((0.0, 0.0, -1.0))
                view.set_up((0.0, -1.0, 0.0))
                view.set_lookat((0.0, 0.0, args.max_depth / 2.0))
                view.set_zoom(0.55)
                geometry_added = True
            elif geometry_added:
                visualizer.update_geometry(display_cloud)

            keep_running = visualizer.poll_events()
            visualizer.update_renderer()

            key = -1
            if not args.no_ir_preview:
                preview = np.concatenate((left, right), axis=1)
                cv2.imshow("left IR | right IR", preview)
                key = cv2.waitKey(1) & 0xFF

            elapsed_ms = (time.perf_counter() - started) * 1000.0
            print(
                f"frame={frame_index:06d} total={elapsed_ms:.1f}ms "
                f"points={len(points)} valid={100.0 * float(valid.mean()):.1f}% "
                f"sync={abs(left_timestamp - right_timestamp)}us"
            )
            frame_index += 1
            if not keep_running or key in (ord("q"), ord("Q"), 27):
                break
    finally:
        pipeline.stop()
        visualizer.destroy_window()
        cv2.destroyAllWindows()

    print(f"finished: frames={frame_index} saved=0")


if __name__ == "__main__":
    main()
