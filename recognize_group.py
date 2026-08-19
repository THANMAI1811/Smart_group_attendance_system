# Step 6: Run face recognition on a group photo
# Shows who is detected, who is missed, and confidence scores

import face_recognition
import cv2
import pickle
import numpy as np
from PIL import Image

# Paths
encodings_file = r"D:\dNi\scripts\encodings.pkl"
group_photo = r"D:\dNi\test1.jpeg"
output_photo   = r"D:\dNi\result_group.jpeg"

# Load encodings
print("Loading encodings...")
with open(encodings_file, "rb") as f:
    data = pickle.load(f)

print(f"Loaded {len(data['encodings'])} encodings for {len(set(data['names']))} students\n")

# Load group photo
print("Loading group photo...")
image     = face_recognition.load_image_file(group_photo)
image_bgr = cv2.imread(group_photo)  # for drawing results

# Resize to 50% for faster processing
small_image = cv2.resize(image, (0, 0), fx=0.5, fy=0.5)

# Detect all faces in group photo
print("Detecting faces...")
face_locations  = face_recognition.face_locations(small_image, model="hog")
face_encodings  = face_recognition.face_encodings(small_image, face_locations)

print(f"Found {len(face_locations)} faces in group photo\n")

recognized  = []
unknown     = 0

for i, (face_encoding, face_loc) in enumerate(zip(face_encodings, face_locations)):

    # Compare against all known encodings
    distances = face_recognition.face_distance(data["encodings"], face_encoding)
    best_idx  = np.argmin(distances)
    best_dist = distances[best_idx]

    # Tolerance — lower = stricter (0.45 is good for classroom)
    tolerance = 0.48

    if best_dist < tolerance:
        name       = data["names"][best_idx]
        confidence = round((1 - best_dist) * 100, 1)
        label      = f"{name} ({confidence}%)"
        color      = (0, 255, 0)  # green
        recognized.append(name)
    else:
        label      = f"Unknown ({round((1-best_dist)*100,1)}%)"
        color      = (0, 0, 255)  # red
        unknown   += 1

    # Scale face location back to original image size
    top, right, bottom, left = face_loc
    top    *= 2
    right  *= 2
    bottom *= 2
    left   *= 2

    # Draw box and label
    cv2.rectangle(image_bgr, (left, top), (right, bottom), color, 2)
    cv2.rectangle(image_bgr, (left, bottom - 30), (right, bottom), color, cv2.FILLED)
    cv2.putText(image_bgr, label, (left + 4, bottom - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

# Save result image
cv2.imwrite(output_photo, image_bgr)

# Print summary
recognized_unique = list(set(recognized))
all_students      = list(set(data["names"]))
missed            = [s for s in all_students if s not in recognized_unique]

print("=" * 45)
print(f"  Total faces detected : {len(face_locations)}")
print(f"  Recognized           : {len(recognized_unique)}")
print(f"  Unknown faces        : {unknown}")
print(f"  Missed students      : {len(missed)}")
print("=" * 45)

print("\n✅ Recognized:")
for name in sorted(recognized_unique):
    print(f"   → {name}")

print("\n❌ Missed:")
for name in sorted(missed):
    print(f"   → {name}")

print(f"\nResult image saved to: {output_photo}")
print("Open result_group.jpg to see bounding boxes on the photo")