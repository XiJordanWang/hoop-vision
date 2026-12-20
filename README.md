# hoop-vision

Computer vision for my basketball games: player detection and tracking, made/missed shot detection, shot heat maps and auto-cut personal highlights. Built with Python, OpenCV and Ultralytics YOLO.

The footage comes from a community game filmed on a phone on a tripod, from a corner/baseline angle. Players wear numbered pinnies in two colours.

## Status

| Step | What | Status |
|---|---|---|
| 1 | Detect people in a single frame | Done |
| 2 | Run detection on every frame and save an annotated video | Done |
| 3 | Track players across frames (stable IDs) | Works, but IDs switch when players are blocked |
| 5a | Mark both rims once (fixed camera) and detect the ball | Done |
| 5b | Measure how often the ball is detected across a clip | In progress |
| 5c | Shot logic: ball above rim, then through rim = make | Planned |
| 6 | Shot heat map on a top-down court | Planned |
| 4 | Identify players by pinnie colour and jersey number | Planned |
| 7 | Auto-cut personal highlight clips | Planned |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

If `requirements.txt` is missing: `python -m pip install ultralytics opencv-python lap scipy`.

Model weights (`yolo26n.pt`, `yolo26s.pt`) download automatically on first use.

Put game footage in `videos/` (ignored by git, as the files are large). To cut a one-minute test clip starting at 18:00:

```bash
ffmpeg -ss 00:18:00 -i videos/<game>.mp4 -t 60 -c copy videos/test_clip.mp4
```

## Scripts

| File | What it does | Output |
|---|---|---|
| `detect_frame.py` | Grabs one frame (`SECONDS_IN`) and detects people in it | `frame.jpg`, `frame_detected.jpg` |
| `detect_video.py` | Tracks people through the whole clip | `videos/test_clip_tracked.mp4` |
| `mark_rims.py` | Drag a box around the far and near rim; saves them | `rims.json`, `rims_check.jpg` |
| `ball_video.py` | Detects the ball in every frame, draws the rims, prints % of frames with a ball | `videos/test_clip_ball.mp4` |

Settings files:

- `rims.json`: rim boxes as `[x, y, width, height]` in full-resolution pixels. The camera is fixed, so these are marked once.
- `my_tracker.yaml`: BoT-SORT tracker settings (`track_buffer: 90`, `gmc_method: none` because the camera is on a tripod).

## What I've learned so far

- A video is a list of frames. Most of this project is a loop: read a frame, process it, write it.
- YOLO shrinks each frame to `imgsz` (default 640) before detecting. On 4K footage, far players become tiny, so `imgsz=1280` detects them more reliably, at roughly 4x the compute.
- A confidence score like `person 0.77` means the model is about 77% sure. Boxes below 0.25 are hidden by default.
- The tracker matches boxes by position and motion. When a player is hidden for too long, they come back with a new ID. The highest ID number overstates the problem: count unique IDs actually shown instead.
- With a fixed camera, the rims never move, so they can be marked by hand instead of detected.

## Notes

This is footage of real people. The raw video stays local and is not uploaded anywhere.
