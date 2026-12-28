# Third-party material

The source code of this repository is licensed under MIT (see `LICENSE`). Material from others that it contains,
downloads or refers to keeps its own terms, listed here.

## Included in this repository

| File | Source | Terms |
|---|---|---|
| `demo/demo_input.mp4` | Concatenation of 4 GMDCSA-24 clips (Subject 3/Fall/13, Subject 3/Fall/16, Subject 4/ADL/16, Subject 4/ADL/13), scaled to 1280x720 at 30 fps. See [`demo/DEMO-INPUT-SOURCES.md`](demo/DEMO-INPUT-SOURCES.md) | CC BY 4.0. Alam E., Sufian A., Dutta P., Leo M., Hameed I.A., *Data in Brief* 57 (2024) 110892, doi:10.5281/zenodo.13354453 |
| `demo/run/` (annotated video, snapshots, `incident.json`) | Derived from `demo/demo_input.mp4` by this project; heads blurred | CC BY 4.0 (derived from GMDCSA-24) |
| `data/gmdcsa24/LICENSE-code-MIT.txt` | Copy of the MIT license of the GMDCSA-24 authors' code (Copyright (c) 2024 Ekram Alam) | MIT |

## Downloaded at run time (not included)

| Item | Source | Terms |
|---|---|---|
| `models/yolo26n-pose.onnx` | YOLO26n-pose by Ultralytics, exported to ONNX by `tools/get_model.sh` | AGPL-3.0 or Ultralytics Enterprise licence |
| GMDCSA-24 evaluation subset (~360 MB) | `data/gmdcsa24/fetch_subset.sh`, doi:10.5281/zenodo.13354453 | CC BY 4.0 |

## Software dependencies (installed separately)

| Project | License | Use |
|---|---|---|
| OpenCV 5.0.0 (`opencv-python-headless==5.0.0.93`) | Apache-2.0 | Decode, optical flow, DNN inference, NMS, drawing, blur, video writing |
| NumPy | BSD-3-Clause | Arrays |
| Flask and its dependencies | BSD-3-Clause | Local dashboard |
| boto3 | Apache-2.0 | AWS tests and Lambda (Lambda ships boto3) |
| Ultralytics 8.4.181, onnx, onnxslim | AGPL-3.0 (Ultralytics); others their own licenses | Model export only, not a runtime dependency |
