import cv2
from ultralytics import YOLO

VIDEO_PATH = "videos/test_clip.mp4"
OUTPUT_PATH = "videos/test_clip_tracked.mp4"

model = YOLO("yolo26s.pt")
cap = cv2.VideoCapture(VIDEO_PATH)

# Read the video's size and speed so the output video matches
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# VideoWriter is the opposite of VideoCapture: it saves frames into a new video
# "mp4v" is the compression format for .mp4 files
writer = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

frame_count = 0
while True:
    # Read the next picture. ok becomes False when the video runs out
    ok, frame = cap.read()
    if not ok:
        break
    
    # track() = detect people, then match each box to the boxes in the previous frame
    # persist=True tells it to remember the players from earlier frames between calls
    result = model.track(frame, classes=[0], persist=True, verbose=False, tracker="my_tracker.yaml",imgsz=1280)[0]
    annotated = result.plot()

    # Add this boxed picture to the output video
    writer.write(annotated)

    frame_count += 1
    if frame_count % 100 == 0:
        print("Processed", frame_count, "frames")

# Close both files properly, or the output video may be broken
cap.release()
writer.release()
print("Done:", frame_count, "frames saved to", OUTPUT_PATH)