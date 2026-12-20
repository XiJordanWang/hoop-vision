import cv2
import json
from ultralytics import YOLO

VIDEO_PATH = "videos/test_clip.mp4"
OUTPUT_PATH = "videos/test_clip_ball.mp4"

# Load the rim boxes you marked
rims = json.load(open("rims.json"))

model = YOLO("yolo26s.pt")
cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
writer = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

frame_count = 0
frames_with_ball = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # Look for the ball only (class 32 = sports ball)
    result = model(frame, classes=[32], imgsz=1280, verbose=False)[0]
    annotated = result.plot()

    # Count this frame if at least one ball was found
    if len(result.boxes) > 0:
        frames_with_ball += 1

    # Draw both rims in orange
    for x, y, w, h in rims.values():
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 165, 255), 4)

    writer.write(annotated)
    frame_count += 1
    if frame_count % 100 == 0:
        print("Processed", frame_count, "frames")

cap.release()
writer.release()

percent = 100 * frames_with_ball / frame_count
print(f"Ball found in {frames_with_ball} of {frame_count} frames ({percent:.0f}%)")