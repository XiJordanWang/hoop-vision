import cv2
import json

frame = cv2.imread("frame.jpg")

# Shrink the picture to 40% so it fits on screen
scale = 0.4
small = cv2.resize(frame, None, fx=scale, fy=scale)

def mark(window_name):
    # Drag a box around the rim ring, then press Enter
    x, y, w, h = cv2.selectROI(window_name, small)
    cv2.destroyAllWindows()
    # Scale the box back up to full-size picture coordinates
    return [int(x / scale), int(y / scale), int(w / scale), int(h / scale)]

print("Mark the FAR rim (left, small), then press Enter")
far_rim = mark("FAR rim")

print("Mark the NEAR rim (right, big), then press Enter")
near_rim = mark("NEAR rim")

rims = {"far": far_rim, "near": near_rim}
print("Rims:", rims)

# Save to a file so other scripts can load the rims without marking again
with open("rims.json", "w") as f:
    json.dump(rims, f)

# Draw both boxes in orange to check they're in the right place
for x, y, w, h in rims.values():
    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 165, 255), 4)
cv2.imwrite("rims_check.jpg", frame)