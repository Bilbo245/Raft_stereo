"""Verify that this standalone deployment package is ready to run."""

import argparse
import importlib
import importlib.metadata
import json
import platform
from pathlib import Path

import cv2
import numpy as np
import torch

from reconstruction import load_calibration
from stereo_runtime import DEFAULT_MODEL_INFO, DEFAULT_WEIGHTS, StereoRuntime, sha256_file


ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--camera", action="store_true", help="also enumerate Orbbec devices")
    return parser.parse_args()


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def main():
    args = parse_args()
    calibration = load_calibration(ROOT / "calibration.json")
    model_info = json.loads(DEFAULT_MODEL_INFO.read_text(encoding="utf-8"))
    required_files = [
        DEFAULT_WEIGHTS,
        DEFAULT_MODEL_INFO,
        ROOT / "calibration.json",
        ROOT / "sample/left_ir.png",
        ROOT / "sample/right_ir.png",
        ROOT / "core_raft_stereo/raft_stereo.py",
    ]
    missing = [str(path) for path in required_files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Deployment package is incomplete: {missing}")

    left = cv2.imread(str(ROOT / "sample/left_ir.png"), cv2.IMREAD_GRAYSCALE)
    right = cv2.imread(str(ROOT / "sample/right_ir.png"), cv2.IMREAD_GRAYSCALE)
    expected_shape = (
        int(calibration["profile"]["height"]),
        int(calibration["profile"]["width"]),
    )
    if left is None or right is None or left.shape != expected_shape or right.shape != expected_shape:
        raise ValueError("Included sample images do not match the calibrated profile")

    importlib.import_module("pyorbbecsdk")
    runtime = StereoRuntime(device=args.device)
    report = {
        "status": "OK",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "scipy": package_version("scipy"),
        "open3d": package_version("open3d"),
        "pyorbbecsdk2": package_version("pyorbbecsdk2"),
        "weights_sha256": sha256_file(DEFAULT_WEIGHTS),
        "weights_hash_matches": sha256_file(DEFAULT_WEIGHTS)
        == model_info["weights_sha256"],
        "parameter_count": runtime.parameter_count,
        "camera_serial_in_calibration": calibration["serial_number"],
        "camera_profile": calibration["profile"],
    }

    if args.camera:
        import pyorbbecsdk as ob

        # Keep Context alive while DeviceList is in use. The SDK's DeviceList
        # retains a native device-manager pointer owned by Context.
        context = ob.Context()
        devices = context.query_devices()
        report["orbbec_devices"] = []
        for index in range(len(devices)):
            info = devices.get_device_by_index(index).get_device_info()
            report["orbbec_devices"].append(
                {
                    "name": info.get_name(),
                    "serial": info.get_serial_number(),
                    "connection": info.get_connection_type(),
                    "firmware": info.get_firmware_version(),
                }
            )
        if not report["orbbec_devices"]:
            raise RuntimeError("Environment is ready, but no Orbbec camera was detected")

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
