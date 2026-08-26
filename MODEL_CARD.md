# E040 distilled RAFT-Stereo model card

## Model

- Architecture: RAFT-Stereo realtime
- Parameters: 9,865,568
- Inference iterations: 7
- Input: rectified 640x480 Y8 stereo; each grayscale image is repeated to 3 channels
- Output: positive horizontal disparity in pixels
- Weight SHA256:
  `38a0624e3ca12a6498e52da6ea0b589612e731f87b2da61f4007175530bbdc79`

## Training

The E040 student was initialized from the official RAFT-Stereo realtime weights and trained for
10,000 successful updates on 8,000 FSD stereo pairs. Its loss was:

```text
L = 1.0 * FSD ground-truth disparity
  + 0.5 * FoundationStereo final disparity
  + 10.0 * FoundationStereo-to-RAFT spatial attention transfer
```

Attention transfer was training-only and added no deployment parameters.

## Recorded accuracy

- FSD validation EPE: 2.3178 px
- One-time sealed FSD test EPE: 4.6222 px
- FSD validation median inference latency: 17.568 ms on RTX 5090

The validation-to-test gap is substantial. FSD is synthetic RGB while Gemini uses real Y8 IR, so
the model must not be described as metrically accurate on Gemini until it is checked against known
distances or a reliable real-world ground truth system.

## Geometry

The included Gemini 335L calibration uses:

```text
fx = fy = 374.2121887207031 px
cx = 323.6000061035156 px
cy = 241.5 px
baseline = 0.09544219970703124 m
depth_m = fx * baseline / disparity_px
```

These values are specific to serial number `CP2H163000Y1` at 640x480. Do not use them for another
camera serial or resolution without exporting that device's calibration.

## License and use

The bundled RAFT-Stereo source is under the included MIT license. FoundationStereo/FSD artifacts
used during training are subject to their upstream non-commercial research terms. Review the
upstream licenses before redistribution or commercial use.
