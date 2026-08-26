"""Standalone RAFT-Stereo runtime for the distilled E040 weights."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as torch_functional

from core_raft_stereo.raft_stereo import RAFTStereo


ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / "model/raftstereo_best_camera.pth"
DEFAULT_MODEL_INFO = ROOT / "model/model_info.json"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_arguments(mixed_precision: bool) -> SimpleNamespace:
    return SimpleNamespace(
        hidden_dims=[128, 128, 128],
        corr_implementation="reg",
        shared_backbone=True,
        corr_levels=4,
        corr_radius=4,
        n_downsample=3,
        context_norm="batch",
        slow_fast_gru=True,
        n_gru_layers=2,
        mixed_precision=mixed_precision,
    )


class StereoRuntime:
    """Load the standalone student and predict positive pixel disparity."""

    def __init__(
        self,
        weights: str | Path = DEFAULT_WEIGHTS,
        model_info: str | Path = DEFAULT_MODEL_INFO,
        device: str = "cuda",
        iterations: int = 7,
    ):
        self.weights = Path(weights).resolve()
        self.model_info_path = Path(model_info).resolve()
        self.device = torch.device(device)
        self.iterations = int(iterations)
        if self.iterations <= 0:
            raise ValueError("iterations must be positive")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is false")

        self.model_info = json.loads(self.model_info_path.read_text(encoding="utf-8"))
        expected_hash = self.model_info["weights_sha256"]
        actual_hash = sha256_file(self.weights)
        if actual_hash != expected_hash:
            raise ValueError(
                f"Weights SHA256 mismatch: expected {expected_hash}, got {actual_hash}"
            )

        state = torch.load(self.weights, map_location="cpu", weights_only=True)
        if "model_state_dict" in state:
            raise ValueError("Expected weights-only state_dict, got a training checkpoint")
        state = {key.removeprefix("module."): value for key, value in state.items()}

        mixed_precision = self.device.type == "cuda"
        self.model = RAFTStereo(_model_arguments(mixed_precision))
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        self.parameter_count = sum(p.numel() for p in self.model.parameters())
        expected_count = int(self.model_info["parameter_count"])
        if self.parameter_count != expected_count:
            raise ValueError(
                f"Parameter count mismatch: expected {expected_count}, "
                f"got {self.parameter_count}"
            )

    @torch.inference_mode()
    def predict(self, left_y8: np.ndarray, right_y8: np.ndarray) -> np.ndarray:
        """Return an HxW float32 positive-disparity image in pixels."""
        if left_y8.ndim != 2 or right_y8.ndim != 2:
            raise ValueError("left_y8 and right_y8 must be two-dimensional grayscale images")
        if left_y8.shape != right_y8.shape:
            raise ValueError(
                f"Stereo image shape mismatch: {left_y8.shape} vs {right_y8.shape}"
            )
        if left_y8.dtype != np.uint8 or right_y8.dtype != np.uint8:
            raise ValueError("Stereo images must use uint8 Y8 pixels")

        left = torch.from_numpy(
            np.ascontiguousarray(np.stack([left_y8, left_y8, left_y8], axis=0))
        ).float().unsqueeze(0).to(self.device)
        right = torch.from_numpy(
            np.ascontiguousarray(np.stack([right_y8, right_y8, right_y8], axis=0))
        ).float().unsqueeze(0).to(self.device)

        height, width = left.shape[-2:]
        pad_height = (-height) % 32
        pad_width = (-width) % 32
        padding = (
            pad_width // 2,
            pad_width - pad_width // 2,
            pad_height // 2,
            pad_height - pad_height // 2,
        )
        left = torch_functional.pad(left, padding, mode="replicate")
        right = torch_functional.pad(right, padding, mode="replicate")

        _, flow_x = self.model(
            left, right, iters=self.iterations, test_mode=True
        )
        pad_left, pad_right, pad_top, pad_bottom = padding
        flow_x = flow_x[
            ...,
            pad_top : pad_top + height,
            pad_left : pad_left + width,
        ]
        disparity = -flow_x[0, 0].float()
        return disparity.cpu().numpy()
