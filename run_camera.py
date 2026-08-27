"""Capture Gemini 335L stereo IR and reconstruct metric point clouds."""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pyorbbecsdk as ob
import torch

from reconstruction import (
    colorize_depth,
    colorize_disparity,
    disparity_to_depth,
    load_calibration,
    save_reconstruction,
)
from stereo_runtime import StereoRuntime


ROOT = Path(__file__).resolve().parent


def parse_args():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, default=ROOT / "calibration.json")
    parser.add_argument("--weights", type=Path, default=ROOT / "model/raftstereo_best_camera.pth")
    parser.add_argument("--model-info", type=Path, default=ROOT / "model/model_info.json")
    parser.add_argument("--output", type=Path, default=ROOT / f"outputs/camera_{timestamp}")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--iterations", type=int, default=7)
    parser.add_argument("--frames", type=int, default=0, help="0 runs until Q or Esc")
    parser.add_argument("--save-every", type=int, default=30, help="0 disables periodic saves")
    parser.add_argument("--point-stride", type=int, default=2)
    parser.add_argument("--min-depth", type=float, default=0.15)
    parser.add_argument("--max-depth", type=float, default=5.0)
    parser.add_argument("--timeout-ms", type=int, default=1000)
    parser.add_argument("--warmup-frames", type=int, default=5)
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--emitter", choices=("on", "off", "unchanged"), default="off")
    return parser.parse_args()


def select_device(serial_number: str):
    context = ob.Context()
    devices = context.query_devices()
    if len(devices) == 0:
        raise RuntimeError("No Orbbec camera was detected")
    available = []
    for index in range(len(devices)):
        device = devices.get_device_by_index(index)
        info = device.get_device_info()
        available.append(info.get_serial_number())
        if info.get_serial_number() == serial_number:
            return device, info
    raise RuntimeError(
        f"Configured camera {serial_number} was not found; available serials: {available}"
    )


def configure_emitter(device, mode: str) -> None:
    if mode == "unchanged":
        return
    property_id = ob.OBPropertyID.OB_PROP_LASER_CONTROL_INT
    permission = ob.OBPermissionType.PERMISSION_WRITE
    if device.is_property_supported(property_id, permission):
        device.set_int_property(property_id, 1 if mode == "on" else 0)
        print(f"IR emitter: {mode}")
    else:
        print("warning: this device does not expose writable laser control")


def start_camera(calibration: dict, emitter: str):
    profile = calibration["profile"]
    width = int(profile["width"])
    height = int(profile["height"])
    fps = int(profile["fps"])
    if profile["format"] != "Y8":
        raise ValueError("This runner only supports the calibrated Y8 profile")

    device, info = select_device(str(calibration["serial_number"]))
    connection = str(info.get_connection_type())
    print(
        f"camera: {info.get_name()} serial={info.get_serial_number()} "
        f"connection={connection} firmware={info.get_firmware_version()}"
    )
    if "USB3" not in connection.upper():
        print("warning: real-time reconstruction should use a USB3.x port and cable")
    configure_emitter(device, emitter)

    pipeline = ob.Pipeline(device)
    config = ob.Config()
    left_profiles = pipeline.get_stream_profile_list(ob.OBSensorType.LEFT_IR_SENSOR)
    right_profiles = pipeline.get_stream_profile_list(ob.OBSensorType.RIGHT_IR_SENSOR)
    left_profile = left_profiles.get_video_stream_profile(
        width, height, ob.OBFormat.Y8, fps
    )
    right_profile = right_profiles.get_video_stream_profile(
        width, height, ob.OBFormat.Y8, fps
    )
    config.enable_stream(left_profile)
    config.enable_stream(right_profile)
    pipeline.enable_frame_sync()
    pipeline.start(config)
    return pipeline


def capture_y8_pair(pipeline, width: int, height: int, timeout_ms: int):
    frames = pipeline.wait_for_frames(timeout_ms)
    if frames is None:
        return None
    left_frame = frames.get_frame(ob.OBFrameType.LEFT_IR_FRAME)
    right_frame = frames.get_frame(ob.OBFrameType.RIGHT_IR_FRAME)
    if left_frame is None or right_frame is None:
        return None
    if left_frame.get_format() != ob.OBFormat.Y8 or right_frame.get_format() != ob.OBFormat.Y8:
        raise RuntimeError("Camera returned a non-Y8 infrared frame")
    left_data = np.frombuffer(left_frame.get_data(), dtype=np.uint8)
    right_data = np.frombuffer(right_frame.get_data(), dtype=np.uint8)
    expected_pixels = width * height
    if left_data.size != expected_pixels or right_data.size != expected_pixels:
        raise RuntimeError(
            "Camera Y8 buffer size does not match the calibrated image dimensions"
        )
    left = left_data.reshape(height, width).copy()
    right = right_data.reshape(height, width).copy()
    return (
        left,
        right,
        int(left_frame.get_timestamp_us()),
        int(right_frame.get_timestamp_us()),
    )


def make_preview(left, disparity, depth, valid, min_depth, max_depth):
    return np.concatenate(
        [
            cv2.cvtColor(left, cv2.COLOR_GRAY2BGR),
            colorize_disparity(disparity),
            colorize_depth(depth, valid, min_depth, max_depth),
        ],
        axis=1,
    )


def main():
    args = parse_args()
    if args.frames < 0 or args.save_every < 0:
        raise ValueError("frames and save-every must be non-negative")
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
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"output: {args.output.resolve()}")
    if not args.no_display:
        print("keys: S saves the current 3D frame; Q or Esc exits")

    frame_index = 0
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
            inference_ms = (time.perf_counter() - started) * 1000.0
            depth, valid = disparity_to_depth(
                disparity,
                calibration,
                min_depth_m=args.min_depth,
                max_depth_m=args.max_depth,
            )

            periodic_save = args.save_every > 0 and frame_index % args.save_every == 0
            key = -1
            if not args.no_display:
                preview = make_preview(
                    left,
                    disparity,
                    depth,
                    valid,
                    args.min_depth,
                    args.max_depth,
                )
                preview = cv2.resize(
                    preview, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA
                )
                cv2.imshow("left IR | disparity | depth", preview)
                key = cv2.waitKey(1) & 0xFF
            manual_save = key in (ord("s"), ord("S"))
            if periodic_save or manual_save:
                frame_dir = args.output / f"frame_{frame_index:06d}"
                point_count = save_reconstruction(
                    frame_dir,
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
                        "source": "Orbbec Gemini 335L",
                        "frame_index": frame_index,
                        "left_timestamp_us": left_timestamp,
                        "right_timestamp_us": right_timestamp,
                        "timestamp_difference_us": abs(left_timestamp - right_timestamp),
                        "inference_ms": inference_ms,
                        "iterations": args.iterations,
                        "device": str(runtime.device),
                    },
                )
                print(f"saved {frame_dir} points={point_count}")
            print(
                f"frame={frame_index:06d} inference={inference_ms:.1f}ms "
                f"valid_depth={100.0 * float(valid.mean()):.1f}% "
                f"sync_delta={abs(left_timestamp - right_timestamp)}us"
            )
            frame_index += 1
            if key in (ord("q"), ord("Q"), 27):
                break
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

    run_info = {
        "frames_processed": frame_index,
        "output": str(args.output.resolve()),
        "calibration": str(args.calibration.resolve()),
        "model": runtime.model_info,
        "arguments": vars(args) | {
            "calibration": str(args.calibration),
            "weights": str(args.weights),
            "model_info": str(args.model_info),
            "output": str(args.output),
        },
    }
    (args.output / "run_info.json").write_text(
        json.dumps(run_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
