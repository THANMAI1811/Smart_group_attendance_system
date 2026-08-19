# super_res_recognize.py
# Upscales small faces before encoding for better accuracy

from ultralytics import YOLO
import face_recognition
import cv2
import pickle
import numpy as np
import csv
from datetime import datetime

encodings_file = r"D:\dNi\scripts\encodings.pkl"
group_photo    = r"D:\dNi\test1.jpg" # update
output_photo   = r"D:\dNi\result_superres.jpg"
csv_output     = r"D:\dNi\attendance_superres.csv"

TOLERANCE      = 0.48
MIN_CONFIDENCE = 54.0

# Load encodings
print("Loading encodings...")
with open(encodings_file, "rb") as f:
    data = pickle.load(f)

all_students = sorted(set(data["names"]))

# Load YOLO
model     = YOLO(r"D:\dNi\scripts\yolov8-face.pt")
image_bgr = cv2.imread(group_photo)
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
h, w      = image_bgr.shape[:2]

# Detect faces
results        = model(group_photo, conf=0.20, iou=0.45, imgsz=1920)
face_locations = []
face_sizes     = []

for result in results:
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        top    = max(0, y1)
        right  = min(w, x2)
        bottom = min(h, y2)
        left   = max(0, x1)
        face_locations.append((top, right, bottom, left))
        face_sizes.append((bottom - top) * (right - left))

print(f"Detected {len(face_locations)} faces\n")

# Process each face individually with super resolution
name_confidence = {}
unknown         = 0

for idx, (loc, size) in enumerate(zip(face_locations, face_sizes)):
    top, right, bottom, left = loc
    face_height = bottom - top
    face_width  = right - left

    # Crop face with padding
    pad = 20
    y1c = max(0, top - pad);    y2c = min(h, bottom + pad)
    x1c = max(0, left - pad);   x2c = min(w, right + pad)
    face_crop = image_rgb[y1c:y2c, x1c:x2c]

    # Upscale small faces to minimum 128x128 before encoding
    if face_height < 80 or face_width < 80:
        scale_factor = max(128 / face_height, 128 / face_width)
        new_h = int(face_crop.shape[0] * scale_factor)
        new_w = int(face_crop.shape[1] * scale_factor)
        face_crop = cv2.resize(face_crop, (new_w, new_h),
                               interpolation=cv2.INTER_CUBIC)
        print(f"  Face {idx+1}: small ({face_height}px) → upscaled {scale_factor:.1f}x")

    # Encode upscaled face
    encodings = face_recognition.face_encodings(face_crop)

    if len(encodings) == 0:
        # Try one more time with larger crop
        face_crop2 = cv2.resize(face_crop, (256, 256),
                                interpolation=cv2.INTER_CUBIC)
        encodings  = face_recognition.face_encodings(face_crop2)

    if len(encodings) == 0:
        unknown += 1
        color = (0, 0, 255)
        label = "No encoding"
        cv2.rectangle(image_bgr, (left, top), (right, bottom), color, 2)
        cv2.rectangle(image_bgr, (left, bottom), (right, bottom+25), color, cv2.FILLED)
        cv2.putText(image_bgr, label, (left+2, bottom+18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)
        continue

    enc        = encodings[0]
    distances  = face_recognition.face_distance(data["encodings"], enc)
    best_idx   = np.argmin(distances)
    best_dist  = distances[best_idx]
    confidence = round((1 - best_dist) * 100, 1)

    if best_dist < TOLERANCE and confidence >= MIN_CONFIDENCE:
        name  = data["names"][best_idx]
        color = (0, 200, 0)
        if name not in name_confidence or confidence > name_confidence[name]:
            name_confidence[name] = confidence
    else:
        name  = "Unknown"
        color = (0, 0, 255)
        unknown += 1

    label = f"{name} ({confidence}%)"
    cv2.rectangle(image_bgr, (left, top), (right, bottom), color, 2)
    cv2.rectangle(image_bgr, (left, bottom), (right, bottom+25), color, cv2.FILLED)
    cv2.putText(image_bgr, label, (left+2, bottom+18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)

cv2.imwrite(output_photo, image_bgr)

# Save CSV
date_str = datetime.now().strftime("%Y-%m-%d")
time_str = datetime.now().strftime("%H:%M:%S")
with open(csv_output, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Name", "Status", "Confidence", "Date", "Time"])
    for name in all_students:
        if name in name_confidence:
            writer.writerow([name, "Present",
                             f"{name_confidence[name]}%", date_str, time_str])
        else:
            writer.writerow([name, "Absent", "-", date_str, time_str])

# Summary
absent = [s for s in all_students if s not in name_confidence]

print("\n" + "=" * 50)
print(f"  Total detected   : {len(face_locations)}")
print(f"  Recognized       : {len(name_confidence)}")
print(f"  Unknown          : {unknown}")
print(f"  Absent           : {len(absent)}")
print("=" * 50)

print("\n✅ Present:")
for name, conf in sorted(name_confidence.items()):
    flag = "⚠️ " if conf < 65 else "✅"
    print(f"   {flag} {name:<25} → {conf}%")

print("\n❌ Absent:")
for name in sorted(absent):
    print(f"   → {name}")

print(f"\nResult : {output_photo}")
print(f"CSV    : {csv_output}")