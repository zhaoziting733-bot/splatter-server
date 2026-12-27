# Sunroom · COLMAP preview fixture

This branch holds the sample media for [the preview implementation](https://github.com/zhaoziting733-bot/splatter-server/tree/feature/colmap-previews). The scene is an original procedural fixture with 32,217 anisotropic Gaussians. No scan data, user media or service credentials are required.

| Overhead | Corner |
| --- | --- |
| ![Room seen from above](preview_top.jpg) | ![Room at 45 degrees](preview_angle.jpg) |

[Download the six-second orbit](preview.mp4?raw=true) · 1280 × 720 · 30 fps · H.264

## Reproduce the sample

Use a separate working directory containing the four Python files below. Get `splat_preview.py` from the feature branch. The other three are in this branch. For the rendering step install NumPy, Numba, OpenCV, plyfile and FFmpeg with libx264. The second command exercises the full preview renderer on the synthetic scene.

```sh
python diorama.py
python -c "from pathlib import Path; from tempfile import TemporaryDirectory; from splat_preview import previews; d = TemporaryDirectory(dir='.'); previews(Path('diorama.ply'), Path(d.name)); d.cleanup()"
```

The checked-in media came from `pipeline_smoke.py` with the feature checkout on PYTHONPATH and its full Python requirements installed. It substitutes the training inputs and filtered PLY, then runs the actual transform, conversion to .splat, preview rendering and playback checks. A round trip through the rotation may change pixels slightly. The playback check read 180 consecutive frames and checked fast-start metadata and continuity at the loop boundary.

## Optional numerical comparison

With CuPy and its CUDA runtime available, run `python check_gpu.py` on the generated PLY. This compares the CPU projection with a separate double-precision quaternion implementation on CUDA. The check covered both stills and 180 orbit views on an RTX 4090. For 5,863,494 center projections the largest difference was 0.000059 pixels. The projected axes differed by less than 0.000004 pixels. The renderer itself runs on the CPU.

These samples and checks were produced with Codex. The live Auki services, full training and private SDK were outside the test environment.
