# ---------- Imports ----------
# OpenCV: reads videos and images, saves pictures
import cv2
# Ultralytics: runs YOLO object-detection models
from ultralytics import YOLO

# ---------- Settings ----------
# Where the video file is, relative to the hoop-vision folder
VIDEO_PATH = "videos/test_clip.mp4"
# How many seconds into the video we want a picture from
SECONDS_IN = 20

# ---------- Part A: get one picture from the video ----------
# Open the video. "cap" (short for capture) works like a video player
cap = cv2.VideoCapture(VIDEO_PATH)
# Check the video opened. True = OK, False = wrong path or unreadable file
print("Opened:", cap.isOpened())

# Ask the video for its frame rate: how many pictures it shows per second (e.g. 30.0)
fps = cap.get(cv2.CAP_PROP_FPS)
print("FPS:", fps)

# Work out which picture number is SECONDS_IN seconds in (20 s x 30 fps = 600)
# int() makes it a whole number, because fps can be a decimal like 29.97
frame_number = int(SECONDS_IN * fps)
# Move the player's position to that picture number
cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

# Read the picture at the current position. Returns two things:
#   ok    -> True if a picture was read, False if not (e.g. past the end)
#   frame -> the picture itself, stored as a grid of pixel numbers
ok, frame = cap.read()
# Show whether it worked and the picture's size: (height, width, colour channels)
print(ok, frame.shape)

# Save the plain picture so we can open it and look at it
cv2.imwrite("frame.jpg", frame)

# ---------- Part B: find the people in the picture ----------
# Load a model already trained to recognise 80 everyday objects
# "n" = nano, the smallest and fastest version. Downloads about 5 MB the first time
model = YOLO("yolo26n.pt")

# Run the model on our picture
# classes=[0] means only look for class 0, which is "person"
results = model(frame, classes=[0])

# YOLO can take many pictures at once, so it returns a list of results
# We gave it one picture, so take the first one
result = results[0]

# result.boxes holds one box per person found. len() counts them
print("People found:", len(result.boxes))

# Draw the boxes and confidence scores onto a copy of the picture
annotated = result.plot()

# Save the picture with boxes so we can see what YOLO found
cv2.imwrite("frame_detected.jpg", annotated)