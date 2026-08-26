"""Run the standalone E040 model on the included Gemini stereo pair."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from reconstruction import disparity_to_depth, load_calibration, save_reconstruction
from stereo_runtime import StereoRuntime


ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, default=ROOT / "sample/left_ir.png")
    parser.add_argument("--right", type=Path, default=ROOT / "sample/right_ir.png")
    parser.add_argument("--calibration", type=Path, default=ROOT / "calibration.json")
    parser.add_argument("--weights", type=Path, default=ROOT / "model/raftstereo_best_camera.pth")
    parser.add_argument("--model-info", type=Path, default=ROOT / "model/model_info.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/saved_pair")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--iterations", type=int, default=7)
    parser.add_argument("--min-depth", type=float, default=0.15)
    parser.add_argument("--max-depth", type=float, default=5.0)
    parser.add_argument("--point-stride", type=int, default=2)
    return parser.parse_args()


def read_y8(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not read grayscale image: {path}")
    return image


def main():
    args = parse_args()
    calibration = load_calibration(args.calibration)
    left = read_y8(args.left)
    right = read_y8(args.right)
    expected_shape = (
        int(calibration["profile"]["height"]),
        int(calibration["profile"]["width"]),
    )
    if left.shape != expected_shape or right.shape != expected_shape:
        raise ValueError(
            f"Expected stereo images with shape {expected_shape}, "
            f"got {left.shape} and {right.shape}"
        )

    runtime = StereoRuntime(
        weights=args.weights,
        model_info=args.model_info,
        device=args.device,
        iterations=args.iterations,
    )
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
    point_count = save_reconstruction(
        args.output,
        left,
        right,
        disparity,
        depth,
        valid,
        calibration,
        args.min_depth,
        args.max_depth,
        args.point_stride,
        metadata={
            "source": "included saved stereo pair",
            "inference_ms": inference_ms,
            "iterations": args.iterations,
            "device": str(runtime.device),
        },
    )
    summary = {
        "output": str(args.output.resolve()),
        "image_shape": list(disparity.shape),
        "inference_ms": inference_ms,
        "finite_disparity_fraction": float(np.isfinite(disparity).mean()),
        "positive_disparity_fraction": float((disparity > 0.1).mean()),
        "valid_depth_fraction": float(valid.mean()),
        "valid_depth_median_m": float(np.median(depth[valid])) if np.any(valid) else None,
        "point_count": point_count,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
