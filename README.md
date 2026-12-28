# FallLoop

**Agentic fall-alert review with OpenCV 5 on AWS Graviton. The system suggests; a human decides.**

Entry for the OpenCV AI Competition 2026.

---

## TL;DR

FallLoop watches a video feed, finds people, and estimates posture and motion with OpenCV 5. An agent decides what the
vision system should look at next when its evidence is weak, and puts **possible** falls into a review queue. A human
reviewer confirms, downgrades or dismisses every item. The agent cannot write a final decision.

FallLoop is a **research demonstration, not a medical device**. It does not establish that a fall happened, does not
assess injury, and was not validated in real homes or care facilities. The evaluation uses staged indoor clips with one
actor each (GMDCSA-24 subset, four actors). No face recognition is used; faces are blurred in every output. No real
patient footage is used.

---

## Measured results

Evaluation: [`results/EVAL-FALLLOOP-2026-10-24.md`](results/EVAL-FALLLOOP-2026-10-24.md). GMDCSA-24 (Alam et al., *Data in Brief* 2024,
CC BY 4.0), 57-clip subset (every 3rd clip; 28 falls, 29 activities of daily living, 5 of which include lying down to sleep).
DEV = subjects 1-2 (used only to choose the stillness threshold), TEST = subjects 3-4.

| Clip-level alert, TEST subjects | Precision | Recall | F1 |
|---|---|---|---|
| lying+still task (falls + sleeping are positives) | 0.786 | 0.733 | 0.759 |
| fall-only view (sleeping counts as a false alert) | 0.643 | 0.692 | 0.667 |

| Measurement | Value |
|---|---|
| Frame-level lying, TEST | precision 0.940 / recall 0.844 |
| Frame-level lying+still, TEST | precision 0.948 / recall 0.786 (labels derived from activity intervals) |
| Escalation delay | median 1.61 s after the labelled fall start (alerted falls, n=23) |
| CPU speed (6 clips, 1280x720, shared x86_64 box) | 87.9 ms per processed frame with 4 threads (11.3 fps); 103.9 ms with 2; 152.4 ms with 1 |
| Agent activity | action on 15.8% of frames; ROI re-detection improved keypoint visibility in 39 of 81 calls (48.1%) |
| Human in the loop | every escalation stayed `pending_human` (never decided by the system) |
| AWS Lambda arm64 (Graviton), one run of the 23-second demo video, 2048 MB, 2 OpenCV threads, 2026-10-24 | 227 processed frames, mean `cv2.dnn` forward 294.7 ms and Farneback flow 51.4 ms per frame, 2.64 processed fps end to end, billed duration 114.7 s, max memory 337 MB |

Known failure modes: missed falls when the detector loses a person lying on the floor (19.7% of processed fall-clip frames
had no detected person vs 3.1% of ADL-clip frames); false alerts on push-ups, bending and picking objects off the floor;
sleeping on a bed is flagged (no bed/floor context); threshold flapping when detection flickers. Details and per-clip
results are in the evaluation report and [`TECH-REPORT.md`](TECH-REPORT.md).

---

## How it works

1. **OpenCV 5 perception:** `cv2.VideoCapture` decode -> `cv2.calcOpticalFlowFarneback` motion -> `cv2.dnn` YOLO26n-pose
   (ONNX, letterbox + `cv2.dnn.NMSBoxes`) -> posture (torso angle, box aspect) + per-person motion in body-heights/s -> IoU tracking.
2. **Agent:** every processed frame the agent reads the vision output and picks the next vision action: re-threshold the
   detector, re-detect a weakly seen person on an upscaled ROI crop, require more frames when stillness is borderline, ask
   for a new view, or escalate a *possible* fall to the human review queue. Everything is traced (`incident.json -> trace`).
3. **Human in the loop:** a dashboard (local Flask or AWS Lambda Function URL) shows the annotated video, the agent timeline
   and the review queue; only a human can Confirm (needs help now) / Downgrade (check later) / Dismiss (false alert).
4. **AWS:** S3 -> Lambda (python3.12 zip, arm64/Graviton) -> S3 -> dashboard Lambda, USD 1 budget alert, teardown script (`aws/`, [`DEPLOY.md`](DEPLOY.md)).
   Deployed in us-east-2 on 2026-10-24. Dashboard URL from the judging period: https://shuwf5nbecmvl633bee4crfkie0nziur.lambda-url.us-east-2.on.aws/

![architecture](docs/architecture.png)

### Architecture

| Component | Implementation |
|---|---|
| Decode, motion, inference, NMS, drawing, blur | OpenCV 5.0.0 (`opencv-python-headless==5.0.0.93`), CPU |
| Pose model | YOLO26n-pose (Ultralytics), exported to ONNX; weights not redistributed |
| Posture and motion features | `fallloop/posture.py`: torso angle from shoulder/hip keypoints (fallback: box aspect), Farneback flow normalised to body-heights/s |
| Tracking | `fallloop/tracker.py`, IoU tracker |
| Agent | `fallloop/agent.py`: `set_conf`, `roi_redetect`, `request_new_view`, `observe_more`, `escalate_to_human`, `annotate_review_item` |
| Outputs | annotated video, `incident.json` (summary, timeline, full trace, review queue), head-blurred snapshots |
| Dashboard | `web/` local Flask app, or `aws/dashboard/` Lambda with a Function URL; same single HTML page |
| Cloud | AWS SAM (`aws/template.yaml`): private S3 buckets, arm64 Lambda, USD 1/month budget alert, `aws/teardown.sh` |

---

## Run locally

CPU, Linux/macOS, Python 3.11+.

```bash
git clone https://github.com/igoreduardoai/fallloop.git
cd fallloop
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# 0) get the pose model (not redistributed here, see licences)
./tools/get_model.sh            # exports YOLO26n-pose (Ultralytics, AGPL-3.0) to models/yolo26n-pose.onnx
# 1) run the pipeline on a video
.venv/bin/python run_pipeline.py --source demo/demo_input.mp4 --outdir demo/run \
   --attribution "GMDCSA-24 (Alam et al., 2024), CC BY 4.0"
# 2) open the review dashboard
.venv/bin/python web/app.py --run demo/run      # http://127.0.0.1:8050
# 3) reproduce the evaluation (downloads a small CC BY 4.0 subset, ~360 MB)
(cd data/gmdcsa24 && ./fetch_subset.sh) && .venv/bin/python evaluate.py --run --report
# 4) offline tests of the AWS code paths
LOCAL_TEST=1 .venv/bin/python aws/handler.py samples/smoke.mp4
.venv/bin/python tests/test_dashboard_lambda.py demo/run
```

**Verify:** step 1 writes `demo/run/annotated.mp4`, `demo/run/incident.json` and snapshots; the committed reference run is in
[`demo/run/`](demo/run/). Step 4 ends with `dashboard lambda offline test: OK`.

---

## Layout

| Path | What |
|---|---|
| `fallloop/detector.py` | OpenCV 5 `cv2.dnn` pose detector + ROI re-detect tool |
| `fallloop/posture.py` | posture, Farneback motion, head blur |
| `fallloop/tracker.py` | IoU tracker |
| `fallloop/agent.py` | perceive-decide-act agent, tools, human-review queue |
| `fallloop/pipeline.py` | per-frame loop, per-stage timing, tool execution |
| `run_pipeline.py` | CLI -> annotated video + `incident.json` + snapshots |
| `evaluate.py` | evaluation on the GMDCSA-24 subset |
| `web/` | local dashboard (Flask + one static HTML page) |
| `aws/` | SAM template, Lambda handler (arm64 zip; optional Dockerfile), dashboard Lambda, teardown |
| `docs/` | architecture and agent-workflow diagrams, dashboard screenshots |
| `results/` | evaluation report and raw outputs, AWS Graviton measurement |

---

## Roadmap

| | |
|---|---|
| **Threshold hysteresis** | Stop the agent alternating lower/restore when detection flickers (435 `set_conf` actions over 4301 frames) |
| **Scene context** | Tell bed from floor, so sleeping is not treated like a fall on the floor |
| **Lost person on the floor** | Recover people the pose detector stops finding once they are lying at an unusual angle |
| **Broader evaluation** | Rooms with several people, outdoor scenes, real homes or care facilities (none covered today) |

---

## Author

**Igor Eduardo** ([@igoreduardoai](https://github.com/igoreduardoai)), engineering. San Francisco, CA. A.S. Founder in Residence, Antler.

---

## Disclaimer

> FallLoop is a research demonstration of computer vision and agentic review. **It is not a medical device.** It is not
> cleared by the FDA or any regulatory authority and must not be used to monitor real people or to make care decisions.
> It only suggests that a person may need a check; a human reviewer makes every decision.

---

## License

Source code: [MIT](LICENSE). Copyright (c) 2026 Igor Eduardo.

Third-party model, data and libraries keep their own terms; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md):
- Pose model: YOLO26n-pose by Ultralytics (AGPL-3.0 or Enterprise licence). The weights are **not** included in this repository; `tools/get_model.sh` downloads/exports them on your machine under Ultralytics' terms.
- Evaluation data: GMDCSA-24, Alam E., Sufian A., Dutta P., Leo M., Hameed I.A., *Data in Brief* 57 (2024) 110892, CC BY 4.0, doi:10.5281/zenodo.13354453. Only a subset is downloaded; videos are not redistributed.
- OpenCV 5.0.0 (Apache-2.0) via `opencv-python-headless==5.0.0.93`.

Other datasets and benchmarks by the same author: [huggingface.co/igoreduardoai](https://huggingface.co/igoreduardoai).

## Citation

See [`CITATION.cff`](CITATION.cff). Security reports: see [`SECURITY.md`](SECURITY.md).
